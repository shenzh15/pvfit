"""The optimizer's one-pass vertex counts agree with the rate accumulators."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import yaml

from pvfit.analysis.binned_rate import make_bins
from pvfit.analysis.events import Event
from pvfit.analysis.rate_accumulators import (
    EfficiencyTrack,
    FakeTrack,
    MergeTrack,
    SplitTrack,
)
from pvfit.optimize import metrics
from pvfit.optimize.metrics import (
    COUNTS,
    RATES,
    compute_metrics,
    count_events,
    event_counts,
)


def random_event(rng):
    """Disjoint true memberships; reconstructed vertices that copy, split,
    merge and mix them, plus noise tracks, empty vertices and an empty truth."""
    n_true = int(rng.integers(1, 7))
    sizes = rng.integers(0, 25, size=n_true)
    sizes[rng.integers(n_true)] = 0  # a true vertex without tracks
    tracks = rng.permutation(int(sizes.sum()) + 40)  # 40 tracks in no true vertex
    true_members, start = [], 0
    for size in sizes:
        true_members.append(tracks[start : start + size])
        start += size
    noise = tracks[start:]
    rec_members = [np.empty(0, dtype=np.int64)]
    for members in true_members:
        if len(members) == 0:
            continue
        kind = rng.integers(4)
        if kind == 0:  # one piece, some tracks lost, some noise added
            keep = rng.random(len(members)) < 0.8
            rec_members.append(
                np.concatenate([members[keep], noise[: rng.integers(3)]])
            )
        elif kind == 1:  # split in two
            cut = rng.integers(len(members) + 1)
            rec_members += [members[:cut], members[cut:]]
        elif kind == 2:  # merged with the next true vertex
            other = true_members[rng.integers(n_true)]
            rec_members.append(np.concatenate([members, other]))
        else:  # half of it plus noise
            rec_members.append(np.concatenate([members[::2], noise[:5]]))
    rec_members.append(noise[5:12])  # pure fake
    rec_members = [np.unique(m) for m in rec_members]  # merge case may repeat tracks
    return true_members, rec_members


def accumulator_counts(events, recall_threshold, purity_threshold):
    settings = SimpleNamespace(
        recall_threshold=recall_threshold, purity_threshold=purity_threshold
    )
    bins = make_bins(0, 400, 1)
    accumulators = [
        cls(settings, bins)
        for cls in (EfficiencyTrack, FakeTrack, MergeTrack, SplitTrack)
    ]
    for event_id, (true_members, rec_members) in enumerate(events):
        event = Event(
            event_id=event_id,
            true_tracks=[set(m.tolist()) for m in true_members],
            true_x=None,
            true_y=None,
            true_z=np.zeros(len(true_members)),
            true_t=np.zeros(len(true_members)),
            rec_tracks=[set(m.tolist()) for m in rec_members],
            rec_x=None,
            rec_y=None,
            rec_z=np.zeros(len(rec_members)),
            rec_t=np.zeros(len(rec_members)),
            rec_x_err=None,
            rec_y_err=None,
            rec_z_err=None,
            rec_t_err=None,
        )
        for accumulator in accumulators:
            accumulator.update(event, None)
    efficiency, fake, merge, split = accumulators

    def numerator_denominator(counter):
        *_, numerator, denominator = counter.overall()
        return numerator, denominator

    matched, n_true = numerator_denominator(efficiency.counts)
    fakes, n_rec = numerator_denominator(fake.counts)
    merged_true, _ = numerator_denominator(merge.by_true)
    merged_rec, _ = numerator_denominator(merge.by_rec)
    split_true, _ = numerator_denominator(split.by_true)
    split_rec, _ = numerator_denominator(split.by_rec)
    return {
        "true_vertices": n_true,
        "matched_true": matched,
        "merged_true": merged_true,
        "split_true": split_true,
        "rec_vertices": n_rec,
        "fake_rec": fakes,
        "merged_rec": merged_rec,
        "split_rec": split_rec,
    }


def summed_counts(events, recall_threshold, purity_threshold):
    totals = dict.fromkeys(COUNTS, 0)
    for true_members, rec_members in events:
        counts = event_counts(
            true_members, rec_members, recall_threshold, purity_threshold
        )
        for name in COUNTS:
            totals[name] += counts[name]
    return totals


class EventCountsTests(unittest.TestCase):
    def test_counts_match_the_rate_accumulators(self):
        rng = np.random.default_rng(20261014)
        events = [random_event(rng) for _ in range(300)]
        for thresholds in ((0.7, 0.7), (0.5, 0.5), (0.3, 0.4), (0.0, 0.0), (1.0, 1.0)):
            with self.subTest(thresholds=thresholds):
                expected = accumulator_counts(events, *thresholds)
                self.assertGreater(expected["fake_rec"], 0)
                self.assertGreater(expected["split_true"] + expected["merged_true"], 0)
                self.assertEqual(summed_counts(events, *thresholds), expected)

    def test_empty_inputs_and_shared_truth_tracks(self):
        self.assertEqual(
            event_counts([], [[1, 2]], 0.7, 0.7),
            {**dict.fromkeys(COUNTS, 0), "rec_vertices": 1, "fake_rec": 1},
        )
        self.assertEqual(
            event_counts([[1, 2, 3, 4]], [[]], 0.7, 0.7),
            {**dict.fromkeys(COUNTS, 0), "true_vertices": 1},
        )
        self.assertEqual(
            event_counts([[], []], [[7, 8]], 0.7, 0.7),
            {
                **dict.fromkeys(COUNTS, 0),
                "true_vertices": 2,
                "rec_vertices": 1,
                "fake_rec": 1,
            },
        )
        with self.assertRaisesRegex(ValueError, "share tracks"):
            event_counts([[1, 2], [2, 3]], [[1, 2]], 0.7, 0.7)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            event_counts([[1, 2]], [[-1, 2]], 0.7, 0.7)


class FileMetricsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        rng = np.random.default_rng(7)
        self.events = [random_event(rng) for _ in range(12)]
        self.hdf5 = self.root / "fit_results.h5"
        vlen = h5py.vlen_dtype(np.int32)
        with h5py.File(self.hdf5, "w") as f:
            for event_id, (true_members, rec_members) in enumerate(self.events):
                group = f.create_group(str(event_id))
                for name, members in (
                    ("true_vertices", true_members),
                    ("rec_vertices", rec_members),
                ):
                    data = np.empty(len(members), dtype=object)
                    for i, m in enumerate(members):
                        data[i] = np.asarray(m, dtype=np.int32)
                    group.create_group(name).create_dataset(
                        "track_indices", data=data, dtype=vlen
                    )

    def test_serial_and_parallel_runs_agree_with_the_event_sums(self):
        expected = summed_counts(self.events, 0.7, 0.7)
        serial = compute_metrics(self.hdf5, recall_threshold=0.7, purity_threshold=0.7)
        parallel = compute_metrics(
            self.hdf5, recall_threshold=0.7, purity_threshold=0.7, workers=3, batches=5
        )
        self.assertEqual(serial["counts"], {**expected, "events": 12})
        self.assertEqual(parallel["counts"], serial["counts"])
        self.assertEqual(set(serial["rates"]), set(RATES))
        self.assertAlmostEqual(
            serial["rates"]["efficiency_true_overall"],
            expected["matched_true"] / expected["true_vertices"],
        )
        self.assertEqual(count_events(self.hdf5, [3, 4], 0.7, 0.7)["events"], 2)

    def test_main_takes_thresholds_from_an_analysis_yaml_and_writes_json(self):
        config = self.root / "analysis.yaml"
        config.write_text(
            yaml.safe_dump(
                {"analysis": {"recall_threshold": 0.6, "purity_threshold": 0.5}}
            )
        )
        output = self.root / "objectives.json"
        with patch("sys.stdout"):
            metrics.main(
                ["--input", str(self.hdf5), "--output", str(output), "-c", str(config)]
            )
        written = json.loads(output.read_text())
        self.assertEqual(
            (written["recall_threshold"], written["purity_threshold"]), (0.6, 0.5)
        )
        self.assertEqual(
            written["counts"], {**summed_counts(self.events, 0.6, 0.5), "events": 12}
        )
        with patch("sys.stdout"):
            metrics.main(
                [
                    "--input",
                    str(self.hdf5),
                    "--output",
                    str(output),
                    "-c",
                    str(config),
                    "--purity-threshold",
                    "0.9",
                ]
            )
        self.assertEqual(json.loads(output.read_text())["purity_threshold"], 0.9)


if __name__ == "__main__":
    unittest.main()
