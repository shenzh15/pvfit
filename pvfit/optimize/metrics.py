"""Overall track-based rates for the optimizer, from one pass over an HDF5 file.

A trial needs a handful of numbers, not binned tables and figures. This module
counts the matched, fake, merged and split vertices of every event with the
matching definitions of :mod:`pvfit.analysis.rate_accumulators` (recall and
purity of the shared tracks against two thresholds) and writes the counts and
their overall rates to a JSON file. As in the analysis overall rates, all
stored true vertices and nonempty reconstructed vertices count, independently
of the bin boundaries used for analysis tables and figures.

Each event is reduced through its overlap matrix (shared tracks of every
reconstructed and true vertex pair) with NumPy, and the events are summed over
worker processes in contiguous batches, as in :mod:`pvfit.analysis.driver`::

    python -m pvfit.optimize.metrics --input fit_results.h5 --workers 8
"""

import argparse
import concurrent.futures
import json
import multiprocessing
from itertools import repeat
from pathlib import Path

import h5py
import numpy as np

from pvfit.analysis.events import list_event_ids, make_batches
from pvfit.analysis.utils import claim_vertices_by_overlap
from pvfit.config_loader import AnalysisConfig, load_config

COUNTS = (
    "true_vertices",
    "matched_true",
    "merged_true",
    "split_true",
    "rec_vertices",
    "fake_rec",
    "merged_rec",
    "split_rec",
)
# rate -> (numerator, denominator); named like the overall analysis CSVs
RATES = {
    "efficiency_true_overall": ("matched_true", "true_vertices"),
    "fake_rate_rec_overall": ("fake_rec", "rec_vertices"),
    "merge_rate_true_overall": ("merged_true", "true_vertices"),
    "merge_rate_rec_overall": ("merged_rec", "rec_vertices"),
    "split_rate_true_overall": ("split_true", "true_vertices"),
    "split_rate_rec_overall": ("split_rec", "rec_vertices"),
}
# One-to-one claims by shared tracks (the claim_track analysis); counted only
# when a minimum shared-track count is requested.
CLAIM_COUNTS = ("claimed_true", "unclaimed_rec")
CLAIM_RATES = {
    "efficiency_claim_true_overall": ("claimed_true", "true_vertices"),
    "fake_rate_claim_rec_overall": ("unclaimed_rec", "rec_vertices"),
}


def _vertex_counts(true_members, rec_members, recall_threshold, purity_threshold):
    """Vertex counts of one event from its member track indices.

    A true vertex is matched when a reconstructed vertex passes both thresholds
    for it and it is that vertex's highest-recall candidate. A reconstructed
    vertex is fake when no true vertex it shares a track with reaches either
    threshold. A reconstructed vertex holding the recall share of two or more
    true vertices is merged, and so are those true vertices. A true vertex
    supplying the purity share of two or more reconstructed vertices is split,
    and so are those reconstructed vertices. Empty reconstructed vertices are
    not counted; true vertices without tracks count only in the denominators.
    """
    true_members = [np.asarray(m, dtype=np.int64) for m in true_members]
    rec_members = [np.asarray(m, dtype=np.int64) for m in rec_members if len(m)]
    true_sizes = np.array([len(m) for m in true_members], dtype=np.int64)
    rec_sizes = np.array([len(m) for m in rec_members], dtype=np.int64)
    n_true, n_rec = len(true_members), len(rec_members)
    counts = dict.fromkeys(COUNTS, 0)
    counts["true_vertices"] = n_true
    counts["rec_vertices"] = n_rec
    if n_true == 0 or n_rec == 0 or not true_sizes.any():
        counts["fake_rec"] = n_rec
        return counts

    true_index = np.concatenate(true_members)
    rec_index = np.concatenate(rec_members)
    if true_index.min() < 0 or rec_index.min() < 0:
        raise ValueError("member track indices must be non-negative")
    if len(np.unique(true_index)) != len(true_index):
        raise ValueError(
            "true vertices share tracks; the overlap matrix needs disjoint "
            "truth memberships"
        )
    owner = np.full(int(max(true_index.max(), rec_index.max())) + 1, -1, np.int64)
    owner[true_index] = np.repeat(np.arange(n_true), true_sizes)
    owned = owner[rec_index]
    kept = owned >= 0
    rec_label = np.repeat(np.arange(n_rec), rec_sizes)[kept]
    overlap = np.bincount(
        rec_label * n_true + owned[kept], minlength=n_rec * n_true
    ).reshape(n_rec, n_true)

    nonempty_true = true_sizes > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(nonempty_true, overlap / true_sizes, 0.0)
    purity = overlap / rec_sizes[:, None]
    shared = overlap > 0

    candidate = shared & (recall >= recall_threshold) & (purity >= purity_threshold)
    has_candidate = candidate.any(axis=1)
    best = np.argmax(np.where(candidate, recall, -1.0), axis=1)
    matched = np.zeros(n_true, dtype=bool)
    matched[best[has_candidate]] = True

    reaches_either = shared & (
        (purity >= purity_threshold) | (recall >= recall_threshold)
    )
    recall_share = nonempty_true & (recall >= recall_threshold)
    purity_share = nonempty_true & (purity >= purity_threshold)
    merged_rec = recall_share.sum(axis=1) > 1
    split_true = purity_share.sum(axis=0) > 1

    counts["matched_true"] = int(matched.sum())
    counts["fake_rec"] = int((~reaches_either.any(axis=1)).sum())
    counts["merged_rec"] = int(merged_rec.sum())
    counts["merged_true"] = int(recall_share[merged_rec].any(axis=0).sum())
    counts["split_true"] = int(split_true.sum())
    counts["split_rec"] = int(purity_share[:, split_true].any(axis=1).sum())
    return counts


def event_counts(
    true_members,
    rec_members,
    recall_threshold,
    purity_threshold,
    *,
    claim_min_shared_tracks=None,
):
    """Existing vertex counts, augmented with ``claim_min_shared_tracks`` by
    one-to-one claim counters."""
    counts = _vertex_counts(
        true_members, rec_members, recall_threshold, purity_threshold
    )
    if claim_min_shared_tracks is not None:
        counts.update(claim_counts(true_members, rec_members, claim_min_shared_tracks))
    return counts


def claim_counts(true_members, rec_members, min_shared_tracks):
    """Claimed true and unclaimed nonempty reconstructed vertices of one event,
    with the one-to-one claims of the ``claim_track`` analysis."""
    true_sets = [set(np.asarray(m).tolist()) for m in true_members]
    rec_sets = [set(np.asarray(m).tolist()) for m in rec_members]
    claims = claim_vertices_by_overlap(rec_sets, true_sets, min_shared_tracks)
    nonempty = sum(1 for tracks in rec_sets if tracks)
    return {"claimed_true": len(claims), "unclaimed_rec": nonempty - len(claims)}


def count_names(claim=False):
    return (*COUNTS, *CLAIM_COUNTS) if claim else COUNTS


def count_events(
    hdf5_path,
    event_ids,
    recall_threshold,
    purity_threshold,
    claim_min_shared_tracks=None,
):
    """Summed counts of the given events; the unit of work of one process."""
    totals = dict.fromkeys(count_names(claim_min_shared_tracks is not None), 0)
    with h5py.File(hdf5_path, "r") as f:
        for event_id in event_ids:
            group = f[str(event_id)]
            counts = event_counts(
                group["true_vertices/track_indices"][:],
                group["rec_vertices/track_indices"][:],
                recall_threshold,
                purity_threshold,
                claim_min_shared_tracks=claim_min_shared_tracks,
            )
            for name in totals:
                totals[name] += counts[name]
    totals["events"] = len(event_ids)
    return totals


def rates_from_counts(counts):
    definitions = dict(RATES)
    if "claimed_true" in counts:
        definitions.update(CLAIM_RATES)
    return {
        name: counts[numerator] / counts[denominator]
        if counts[denominator]
        else float("nan")
        for name, (numerator, denominator) in definitions.items()
    }


def compute_metrics(
    hdf5_path,
    *,
    recall_threshold,
    purity_threshold,
    workers=1,
    batches=None,
    claim_min_shared_tracks=None,
):
    """Counts and overall rates of a whole file, over ``workers`` processes."""
    claim_min_shared_tracks = check_claim_min_shared_tracks(claim_min_shared_tracks)
    hdf5_path = Path(hdf5_path)
    workers = max(1, int(workers))
    event_ids = list_event_ids(hdf5_path)
    tasks = make_batches(event_ids, 4 * workers if batches is None else batches)
    if workers == 1 or len(tasks) <= 1:
        partials = [
            count_events(
                hdf5_path,
                ids,
                recall_threshold,
                purity_threshold,
                claim_min_shared_tracks,
            )
            for ids in tasks
        ]
    else:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)), mp_context=context
        ) as pool:
            partials = list(
                pool.map(
                    count_events,
                    repeat(hdf5_path),
                    tasks,
                    repeat(recall_threshold),
                    repeat(purity_threshold),
                    repeat(claim_min_shared_tracks),
                )
            )
    claim = claim_min_shared_tracks is not None
    counts = {
        name: sum(partial[name] for partial in partials)
        for name in (*count_names(claim), "events")
    }
    return {
        "input": str(hdf5_path),
        "recall_threshold": recall_threshold,
        "purity_threshold": purity_threshold,
        "counts": counts,
        "rates": rates_from_counts(counts),
        **({"claim_min_shared_tracks": claim_min_shared_tracks} if claim else {}),
    }


def check_claim_min_shared_tracks(value):
    """None (no claim counters) or a positive integer shared-track count."""
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 1
    ):
        raise ValueError("claim_min_shared_tracks must be a positive integer")
    return value


def resolve_thresholds(analysis_config, recall_threshold, purity_threshold):
    """Thresholds of an analysis YAML, each overridden by an explicit value."""
    settings = (
        AnalysisConfig.from_mapping(load_config(analysis_config))
        if analysis_config
        else AnalysisConfig()
    )
    return (
        settings.recall_threshold if recall_threshold is None else recall_threshold,
        settings.purity_threshold if purity_threshold is None else purity_threshold,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m pvfit.optimize.metrics",
        description="Count matched, fake, merged and split vertices of a PVFit "
        "HDF5 file and print the overall track-based rates.",
    )
    parser.add_argument("--input", "-i", required=True, help="PVFit HDF5 file")
    parser.add_argument("--output", "-o", help="JSON file for the counts and rates")
    parser.add_argument(
        "--analysis-config",
        "-c",
        help="analysis YAML whose recall and purity thresholds to use",
    )
    parser.add_argument("--recall-threshold", type=float)
    parser.add_argument("--purity-threshold", type=float)
    parser.add_argument("--workers", "-w", type=int, default=1)
    parser.add_argument("--batches", type=int, help="event batches (4 per worker)")
    parser.add_argument(
        "--claim-min-shared-tracks",
        type=int,
        help="Also count one-to-one claims needing at least this many shared tracks",
    )
    args = parser.parse_args(argv)
    recall_threshold, purity_threshold = resolve_thresholds(
        args.analysis_config, args.recall_threshold, args.purity_threshold
    )
    metrics = compute_metrics(
        args.input,
        recall_threshold=recall_threshold,
        purity_threshold=purity_threshold,
        workers=args.workers,
        batches=args.batches,
        claim_min_shared_tracks=args.claim_min_shared_tracks,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2) + "\n")
    counts = metrics["counts"]
    print(
        f"{counts['events']} events, {counts['true_vertices']} true and "
        f"{counts['rec_vertices']} reconstructed vertices "
        f"(recall >= {recall_threshold}, purity >= {purity_threshold})"
    )
    for name, value in metrics["rates"].items():
        numerator, denominator = {**RATES, **CLAIM_RATES}[name]
        print(f"{name:<26} {value:.6f}  ({counts[numerator]}/{counts[denominator]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
