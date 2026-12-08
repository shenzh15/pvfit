"""Score independent spatial PV output with exact exclusive input-row memberships.

The truth denominator and claim matching are shared with the 4D evaluation.
Timing is absent from this PV chain. All assigned rows of a surviving vertex
are counted, including rows given zero Tukey weight during its spatial fit.
"""

import argparse
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import uproot

from ..allen import load_configuration
from ..analysis.events import make_batches
from ..convert_allen import IDENTITY, _require_branches
from ..fit.truth_matching import TRUTH_MIN_TRACKS
from ..reconstruction_parameters import configuration_file_attributes
from .allen_metrics import _event_memberships, _event_ranges, _read_batch
from .backends.allen_spatial import parameters_from_configuration
from .constraints import rate_value
from .metrics import (
    check_claim_min_shared_tracks,
    count_names,
    event_counts,
    rates_from_counts,
    resolve_thresholds,
)

TREES = {
    "events": "pv_spatial_merge_vertices/events",
    "tracks": "velo_kalman_filter/monitor_tree",
    "truth": "mc_pv_dumper/MCPV_effective_tree",
    "vertices": "pv_spatial_merge_vertices/vertices",
}
BRANCHES = {
    "events": [*IDENTITY, "n_input_tracks", "n_vertices", "capacity_overflow"],
    "tracks": [*IDENTITY, "mc_key"],
    "truth": [*IDENTITY, "effective_pv_key", "track_keys"],
    "vertices": [*IDENTITY, "vertex_index", "track_row_indices", "track_mc_keys"],
}
AUDITS = ("input_tracks", "assigned_input_tracks", "unassigned_input_tracks")


def rec_memberships(keys, vertices):
    """Use exact input rows; reject repeated rows and cross-vertex sharing."""
    keys = np.asarray(keys)
    rec, assigned = [], set()
    indices = vertices.vertex_index.to_numpy()
    if len(indices) and (
        indices.dtype.kind not in "iu"
        or not np.array_equal(np.sort(indices), np.arange(len(vertices)))
    ):
        raise ValueError("Invalid or duplicate spatial vertex_index")
    for row_values, mc_keys in zip(
        vertices.track_row_indices, vertices.track_mc_keys, strict=True
    ):
        rows = np.asarray(row_values)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or not len(rows)
            or len(rows) != len(set(rows))
            or np.any(rows < 0)
            or np.any(rows >= len(keys))
        ):
            raise ValueError("Invalid spatial track row indices")
        if not np.array_equal(keys[rows], mc_keys):
            raise ValueError("Invalid spatial row/MC mapping")
        row_set = set(rows.tolist())
        if assigned.intersection(row_set):
            raise ValueError("Spatial vertices share an input track row")
        assigned.update(row_set)
        rec.append(rows.tolist())
    return rec, {
        "input_tracks": len(keys),
        "assigned_input_tracks": len(assigned),
        "unassigned_input_tracks": len(keys) - len(assigned),
    }


def _count_batch(path, task, recall, purity, min_truth_tracks, claim_min_shared_tracks):
    keys, spans = task
    with uproot.open(path, object_cache=None, array_cache=None) as root:
        frames = {
            name: _read_batch(root[TREES[name]], branches, spans[name])
            for name, branches in BRANCHES.items()
        }
    groups = {
        name: frame.groupby(IDENTITY, sort=False) for name, frame in frames.items()
    }
    totals = dict.fromkeys(
        (*count_names(claim_min_shared_tracks is not None), "events"), 0
    )
    audits = dict.fromkeys(AUDITS, 0)
    for key in keys:
        event = {
            name: group.get_group(key).reset_index(drop=True)
            if key in group.indices
            else frames[name].iloc[:0]
            for name, group in groups.items()
        }
        inventory, tracks, truth, vertices = (event[name] for name in BRANCHES)
        if len(inventory) != 1:
            raise ValueError(
                f"Independent spatial event inventory must be unique: {key}"
            )
        info = inventory.iloc[0]
        if info.capacity_overflow:
            raise ValueError(f"Independent spatial capacity overflow: {key}")
        if len(tracks) != info.n_input_tracks or len(vertices) != info.n_vertices:
            raise ValueError(f"Independent spatial inventory counts differ: {key}")
        track_keys = tracks.mc_key.to_numpy()
        true_rows, _ = _event_memberships(
            track_keys,
            truth.effective_pv_key.to_numpy(),
            truth.track_keys.to_numpy(),
            [],
            min_truth_tracks,
        )
        rec_rows, audit = rec_memberships(track_keys, vertices)
        counts = event_counts(
            true_rows,
            rec_rows,
            recall,
            purity,
            claim_min_shared_tracks=claim_min_shared_tracks,
        )
        for name, value in counts.items():
            totals[name] += value
        for name, value in audit.items():
            audits[name] += value
        totals["events"] += 1
    return totals, audits


def compute_spatial_metrics(
    path,
    *,
    recall_threshold,
    purity_threshold,
    allen_config=None,
    workers=1,
    batch_events=250,
    min_truth_tracks=TRUTH_MIN_TRACKS,
    claim_min_shared_tracks=None,
):
    path = Path(path).resolve()
    for name, value in (
        ("workers", workers),
        ("batch_events", batch_events),
        ("min_truth_tracks", min_truth_tracks),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be an integer >= 1")
    recall = rate_value(recall_threshold, "recall_threshold")
    purity = rate_value(purity_threshold, "purity_threshold")
    claim_min_shared_tracks = check_claim_min_shared_tracks(claim_min_shared_tracks)
    configuration, config_paths = load_configuration([path], allen_config)
    if configuration is None:
        raise ValueError(
            "Independent spatial scoring requires an executable Allen configuration"
        )
    parameters = parameters_from_configuration(configuration)
    with uproot.open(path, object_cache=None, array_cache=None) as root:
        ranges = {}
        for name, branches in BRANCHES.items():
            tree = root[TREES[name]]
            _require_branches(tree, branches, TREES[name])
            ranges[name] = _event_ranges(tree)
    keys = sorted(ranges["events"])
    for name, index in ranges.items():
        if index.keys() - set(keys):
            raise ValueError(
                f"Independent spatial {name} contains events absent from inventory"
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
    counts = dict.fromkeys(
        (*count_names(claim_min_shared_tracks is not None), "events"), 0
    )
    audits = dict.fromkeys(AUDITS, 0)

    def accumulate(partials):
        for partial, audit in partials:
            for name, value in partial.items():
                counts[name] += value
            for name, value in audit.items():
                audits[name] += value

    if workers == 1 or len(tasks) <= 1:
        accumulate(
            _count_batch(
                path, task, recall, purity, min_truth_tracks, claim_min_shared_tracks
            )
            for task in tasks
        )
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            accumulate(
                pool.map(
                    _count_batch,
                    repeat(path),
                    tasks,
                    repeat(recall),
                    repeat(purity),
                    repeat(min_truth_tracks),
                    repeat(claim_min_shared_tracks),
                )
            )
    return {
        "input": str(path),
        "source": "Allen independent spatial ROOT",
        "truth_min_tracks": min_truth_tracks,
        "recall_threshold": recall,
        "purity_threshold": purity,
        "counts": counts,
        "rates": rates_from_counts(counts),
        "parameters": parameters,
        "pv_uses_time": False,
        "membership": "Exclusive all-assigned input rows of surviving spatial PVs; no Tukey membership cut",
        "membership_audit": audits,
        **(
            {"claim_min_shared_tracks": claim_min_shared_tracks}
            if claim_min_shared_tracks is not None
            else {}
        ),
        **configuration_file_attributes(config_paths[0], "allen_configuration"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allen-config")
    parser.add_argument("--analysis-config")
    parser.add_argument("--recall-threshold", type=float)
    parser.add_argument("--purity-threshold", type=float)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-events", type=int, default=250)
    parser.add_argument("--claim-min-shared-tracks", type=int)
    args = parser.parse_args(argv)
    recall, purity = resolve_thresholds(
        args.analysis_config, args.recall_threshold, args.purity_threshold
    )
    result = compute_spatial_metrics(
        args.input,
        recall_threshold=recall,
        purity_threshold=purity,
        allen_config=args.allen_config,
        workers=args.workers,
        batch_events=args.batch_events,
        claim_min_shared_tracks=args.claim_min_shared_tracks,
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Scored {result['counts']['events']} independent spatial events")


if __name__ == "__main__":
    main()
