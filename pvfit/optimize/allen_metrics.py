"""Score Allen's final ROOT vertices directly, without writing HDF5.

Only event identity, track MC keys and truth/final-vertex membership are read.
Event-local key indexes preserve the converter's row membership semantics;
the shared event_counts function defines the matching rules. Histogram, peak,
track-state and covariance branches are not needed for these six rates.
"""

import argparse
import concurrent.futures
import json
import math
import multiprocessing
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

from ..allen import (
    configuration_attributes,
    load_configuration,
    parameters_from_configuration,
)
from ..analysis.events import make_batches
from ..convert_allen import DEFAULT_TREES, IDENTITY, _require_branches
from ..fit.truth_matching import TRUTH_MIN_TRACKS
from .constraints import rate_value
from .metrics import (
    check_claim_min_shared_tracks,
    count_names,
    event_counts,
    rates_from_counts,
    resolve_thresholds,
)

BRANCHES = {
    "tracks": [*IDENTITY, "mc_key"],
    "truth": [
        *IDENTITY,
        "effective_pv_key",
        "track_keys",
        "n_valid_tracks",
        "x",
        "y",
        "z",
        "time",
    ],
    "vertices": [*IDENTITY, "track_mc_keys"],
}


def _event_ranges(tree, step_size="32 MB"):
    """Index complete events by (run, event), retaining all disjoint row spans.

    Scan identity in bounded chunks. Event rows need not be sorted or contiguous;
    a repeated span for the same event is joined during the subsequent read.
    The index scales with event spans, not with the number of input tracks.
    """
    ranges, offset = {}, 0
    for arrays in tree.iterate(IDENTITY, step_size=step_size, library="np"):
        runs, events = (arrays[name] for name in IDENTITY)
        if runs.dtype.kind not in "iu" or events.dtype.kind not in "iu":
            raise ValueError("run_number and event_number must be integer branches")
        if not len(runs):
            continue
        boundaries = np.r_[
            0,
            np.flatnonzero((runs[1:] != runs[:-1]) | (events[1:] != events[:-1])) + 1,
            len(runs),
        ]
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            key = (int(runs[start]), int(events[start]))
            spans = ranges.setdefault(key, [])
            span = (offset + int(start), offset + int(stop))
            if spans and spans[-1][1] == span[0]:
                spans[-1] = (spans[-1][0], span[1])
            else:
                spans.append(span)
        offset += len(runs)
    return ranges


def _read_batch(tree, branches, spans):
    """Coalesce adjacent spans before I/O; preserve dump order within events."""
    merged = []
    for start, stop in sorted(spans):
        if merged and merged[-1][1] == start:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    if not merged:
        return pd.DataFrame(columns=branches)
    return pd.concat(
        [
            pd.DataFrame(
                tree.arrays(branches, entry_start=start, entry_stop=stop, library="np")
            )
            for start, stop in merged
        ],
        ignore_index=True,
    )


def _event_memberships(track_keys, truth_ids, truth_members, rec_members, min_tracks):
    """Map one event's MC keys to the same ordered rows as the full converter.

    Build the index once, instead of scanning all tracks for every vertex.
    Cloned tracks with the same key remain distinct rows. Repeated keys in a
    vertex list must not duplicate rows; negative/unmapped rec keys contribute
    no members. Sorting restores input-row order, independently of key order.
    Truth ownership is validated even for PVs below the minimum row count.
    Event identity and required branches are checked by the batched reader.
    """
    row_index = {}
    for row, key in enumerate(track_keys):
        if key >= 0:
            row_index.setdefault(int(key), []).append(row)

    def member_rows(members):
        return sorted(
            row for key in set(members) if key >= 0 for row in row_index.get(key, ())
        )

    true_rows = []
    # The old scorer skips truth construction for events without input tracks.
    if len(track_keys):
        if len(set(truth_ids)) != len(truth_ids):
            raise ValueError("Duplicate effective_pv_key within one event")
        owners = {}
        for vertex_id, members in zip(truth_ids, truth_members, strict=True):
            unique_keys = set(members)
            for key in unique_keys:
                if key < 0:
                    raise ValueError("Negative key in truth track_keys")
                previous = owners.setdefault(int(key), int(vertex_id))
                if previous != int(vertex_id):
                    raise ValueError(f"mc_key {key} belongs to multiple truth vertices")
            rows = member_rows(unique_keys)
            if len(rows) >= min_tracks:
                true_rows.append(rows)
    return true_rows, [
        member_rows(np.asarray(members, dtype=np.int64)) for members in rec_members
    ]


def _count_batch(
    path,
    task,
    recall_threshold,
    purity_threshold,
    min_truth_tracks,
    claim_min_shared_tracks=None,
):
    keys, spans = task
    with uproot.open(path, object_cache=None, array_cache=None) as root:
        frames = {
            name: _read_batch(root[DEFAULT_TREES[name]], branches, spans[name])
            for name, branches in BRANCHES.items()
        }
    groups = {
        name: frame.groupby(IDENTITY, sort=False) for name, frame in frames.items()
    }
    totals = dict.fromkeys(count_names(claim_min_shared_tracks is not None), 0)
    for key in keys:
        event = {
            name: group.get_group(key).reset_index(drop=True)
            if key in group.indices
            else frames[name].iloc[:0]
            for name, group in groups.items()
        }
        tracks, truth, vertices = (event[name] for name in BRANCHES)
        true_rows, rec_rows = _event_memberships(
            tracks["mc_key"].to_numpy(),
            truth["effective_pv_key"].to_numpy(),
            truth["track_keys"].to_numpy(),
            vertices["track_mc_keys"].to_numpy(),
            min_truth_tracks,
        )
        counts = event_counts(
            true_rows,
            rec_rows,
            recall_threshold,
            purity_threshold,
            claim_min_shared_tracks=claim_min_shared_tracks,
        )
        for name in totals:
            totals[name] += counts[name]
    totals["events"] = len(keys)
    return totals


def compute_allen_metrics(
    path,
    *,
    recall_threshold,
    purity_threshold,
    allen_config=None,
    workers=1,
    batch_events=1000,
    min_truth_tracks=TRUTH_MIN_TRACKS,
    claim_min_shared_tracks=None,
):
    """Exact integer reduction over complete events of one Allen ROOT dump.

    Workers hold at most batch_events events' selected branches at a time;
    the parent retains the run/event span index. No intermediate HDF5 is made.
    An adjacent or explicit Allen JSON is required to pin reconstruction provenance.
    """
    path = Path(path).resolve()
    for name, value in (
        ("workers", workers),
        ("batch_events", batch_events),
        ("min_truth_tracks", min_truth_tracks),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1")
    recall_threshold = rate_value(recall_threshold, "recall_threshold")
    purity_threshold = rate_value(purity_threshold, "purity_threshold")
    claim_min_shared_tracks = check_claim_min_shared_tracks(claim_min_shared_tracks)
    claim = claim_min_shared_tracks is not None
    configuration, config_paths = load_configuration([path], allen_config)
    if configuration is None:
        raise ValueError(
            "Allen scoring requires allen_configuration.json or --allen-config"
        )
    parameters = parameters_from_configuration(configuration)
    with uproot.open(path, object_cache=None, array_cache=None) as root:
        ranges = {}
        for name, branches in BRANCHES.items():
            tree = root[DEFAULT_TREES[name]]
            _require_branches(tree, branches, DEFAULT_TREES[name])
            ranges[name] = _event_ranges(tree)
    keys = sorted(ranges["tracks"].keys() | ranges["truth"].keys())
    unknown = ranges["vertices"].keys() - set(keys)
    if unknown:
        raise ValueError(
            f"Final vertex event {min(unknown)} is absent from track and truth trees"
        )
    batches = make_batches(keys, max(4 * workers, math.ceil(len(keys) / batch_events)))
    tasks = [
        (
            batch,
            {
                name: [span for key in batch for span in index.get(key, [])]
                for name, index in ranges.items()
            },
        )
        for batch in batches
    ]
    counts = dict.fromkeys((*count_names(claim), "events"), 0)
    if workers == 1 or len(tasks) <= 1:
        partials = (
            _count_batch(
                path,
                task,
                recall_threshold,
                purity_threshold,
                min_truth_tracks,
                claim_min_shared_tracks,
            )
            for task in tasks
        )
        for partial in partials:
            for name in counts:
                counts[name] += partial[name]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            for partial in pool.map(
                _count_batch,
                repeat(path),
                tasks,
                repeat(recall_threshold),
                repeat(purity_threshold),
                repeat(min_truth_tracks),
                repeat(claim_min_shared_tracks),
            ):
                for name in counts:
                    counts[name] += partial[name]
    return {
        "input": str(path),
        "source": "Allen ROOT",
        "truth_min_tracks": min_truth_tracks,
        "recall_threshold": recall_threshold,
        "purity_threshold": purity_threshold,
        "counts": counts,
        "rates": rates_from_counts(counts),
        **({"claim_min_shared_tracks": claim_min_shared_tracks} if claim else {}),
        "parameters": parameters,
        **configuration_attributes(config_paths[0]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", "-i", required=True, help="Allen monitoring ROOT file"
    )
    parser.add_argument("--output", "-o", required=True, help="Counts and rates JSON")
    parser.add_argument("--allen-config", help="Executable Allen sequence JSON")
    parser.add_argument("--analysis-config", "-c")
    parser.add_argument("--recall-threshold", type=float)
    parser.add_argument("--purity-threshold", type=float)
    parser.add_argument("--workers", "-w", type=int, default=1)
    parser.add_argument("--batch-events", type=int, default=1000)
    parser.add_argument(
        "--claim-min-shared-tracks",
        type=int,
        help="Also count one-to-one claims needing at least this many shared tracks",
    )
    args = parser.parse_args(argv)
    recall, purity = resolve_thresholds(
        args.analysis_config, args.recall_threshold, args.purity_threshold
    )
    result = compute_allen_metrics(
        args.input,
        recall_threshold=recall,
        purity_threshold=purity,
        allen_config=args.allen_config,
        workers=args.workers,
        batch_events=args.batch_events,
        claim_min_shared_tracks=args.claim_min_shared_tracks,
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Scored {result['counts']['events']} Allen events directly from ROOT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
