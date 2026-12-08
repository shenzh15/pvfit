"""Direct ROOT scoring equals converter + HDF5 scoring, including row mapping."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import pandas as pd
import uproot

from pvfit.convert_allen import DEFAULT_TREES, _member_rows, convert_allen_root
from pvfit.fit.truth_matching import build_true_vertex_info
from pvfit.optimize.allen_metrics import (
    BRANCHES,
    _count_batch,
    _event_memberships,
    _event_ranges,
    compute_allen_metrics,
)
from pvfit.optimize.metrics import compute_metrics, event_counts
from tests.test_convert_allen import CONFIG, write_allen_file


class AllenMetricsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "histograms.root"
        write_allen_file(self.path, [101, 102], 3)
        (self.root / "allen_configuration.json").write_text(json.dumps(CONFIG))

    def rewrite(self, name, transform):
        with uproot.open(self.path) as root:
            rows = root[DEFAULT_TREES[name]].arrays(library="ak")
        with uproot.update(self.path) as root:
            rows = transform(rows)
            root[DEFAULT_TREES[name]] = {
                field: rows[field]
                for field in rows.fields
                if field not in {"ntrack_keys", "ntrack_mc_keys"}
            }

    def compare(self):
        hdf = self.root / "reference.h5"
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            convert_allen_root([self.path], hdf)
        for recall, purity in ((0.7, 0.7), (0.5, 0.8)):
            reference = compute_metrics(
                hdf, recall_threshold=recall, purity_threshold=purity
            )
            direct = compute_allen_metrics(
                self.path,
                recall_threshold=recall,
                purity_threshold=purity,
                batch_events=1,
            )
            parallel = compute_allen_metrics(
                self.path,
                recall_threshold=recall,
                purity_threshold=purity,
                workers=2,
                batch_events=2,
            )
            self.assertEqual(direct["counts"], reference["counts"])
            self.assertEqual(parallel["counts"], reference["counts"])
            self.assertEqual(direct["rates"], reference["rates"])
        # Check every event independently, not just totals that could cancel.
        with uproot.open(self.path) as root:
            ranges = {
                name: _event_ranges(root[DEFAULT_TREES[name]], step_size=5)
                for name in BRANCHES
            }
        with h5py.File(hdf) as f:
            for group in f.values():
                key = (
                    int(group.attrs["run_number"]),
                    int(group.attrs["source_event_number"]),
                )
                task = (
                    [key],
                    {name: index.get(key, []) for name, index in ranges.items()},
                )
                direct = _count_batch(self.path, task, 0.7, 0.7, 4)
                reference = event_counts(
                    group["true_vertices/track_indices"][:],
                    group["rec_vertices/track_indices"][:],
                    0.7,
                    0.7,
                )
                self.assertEqual(direct, {**reference, "events": 1})

    def test_indexed_memberships_match_converter_rows_for_random_events(self):
        rng = np.random.default_rng(20261015)
        for event in range(100):
            # Empty events, cloned keys, noise, negative keys, shuffled members,
            # repeated truth/rec keys and PVs with fewer than four rows.
            track_keys = rng.integers(-3, 90, size=int(rng.integers(0, 150)))
            truth_keys = rng.permutation(80)
            truth_members = [a.tolist() for a in np.array_split(truth_keys, 10)]
            truth_members[0] += truth_members[0][:2]
            rec_members = [
                rng.integers(-3, 100, size=int(rng.integers(0, 40)))
                for _ in range(int(rng.integers(0, 15)))
            ]
            tracks = pd.DataFrame({"mc_key": track_keys, "event_number": event})
            truth = pd.DataFrame(
                {
                    "effective_pv_key": np.arange(10),
                    "track_keys": truth_members,
                    "event_number": event,
                    "n_valid_tracks": 8,
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "time": 0.0,
                }
            )
            for minimum in (1, 4, 7):
                expected_true = (
                    [
                        v["track_indices"]
                        for v in build_true_vertex_info(
                            tracks, truth, min_tracks=minimum
                        )
                    ]
                    if len(tracks)
                    else []
                )
                expected_rec = [_member_rows(track_keys, m) for m in rec_members]
                actual = _event_memberships(
                    track_keys,
                    truth.effective_pv_key,
                    truth_members,
                    rec_members,
                    minimum,
                )
                self.assertEqual(actual, (expected_true, expected_rec))
                for recall, purity in ((0.0, 0.0), (0.5, 0.8), (0.7, 0.7), (1.0, 1.0)):
                    self.assertEqual(
                        event_counts(*actual, recall, purity),
                        event_counts(expected_true, expected_rec, recall, purity),
                    )

    def test_indexed_memberships_keep_truth_validation_below_acceptance(self):
        for ids, members, message in (
            ([1, 1], [[10], [11]], "Duplicate effective_pv_key"),
            ([1], [[-1]], "Negative key"),
            ([1, 2], [[10], [10]], "multiple truth vertices"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                _event_memberships(np.array([99]), ids, members, [], 4)

    def test_split_merge_duplicates_noise_repeated_event_numbers_and_row_order(self):
        # Duplicate MC keys remain separate input rows, including a late row
        # belonging to an earlier event. Track coordinates do not select rows.
        self.rewrite("tracks", lambda rows: ak.concatenate([rows[::-1], rows[:1]]))

        def alter_vertices(rows):
            records = ak.to_list(rows)
            # A split 4/1 remains two nonempty recs; a merged rec holds two truths.
            first = records[0]
            records.append({**first, "track_mc_keys": first["track_mc_keys"][4:]})
            records[0] = {**first, "track_mc_keys": first["track_mc_keys"][:4]}
            records[2]["track_mc_keys"] += records[3]["track_mc_keys"]
            records[3]["track_mc_keys"] = [-1, 99999]  # maps to an empty rec
            records[4]["track_mc_keys"] = records[4]["track_mc_keys"][:2]
            return ak.Array(records[::-1])

        self.rewrite("vertices", alter_vertices)
        self.compare()

    def test_only_three_minimal_trees_are_needed(self):
        self.compare()
        with uproot.open(self.path) as root:
            arrays = {
                name: root[DEFAULT_TREES[name]].arrays(branches, library="ak")
                for name, branches in BRANCHES.items()
            }
        with uproot.recreate(self.path) as root:
            for name, values in arrays.items():
                root[DEFAULT_TREES[name]] = {
                    field: values[field] for field in values.fields
                }
        result = compute_allen_metrics(
            self.path, recall_threshold=0.7, purity_threshold=0.7
        )
        self.assertEqual(result["counts"]["events"], 6)
        self.assertEqual(result["rates"]["efficiency_true_overall"], 1.0)

    def test_unknown_vertex_event_missing_identity_or_provenance_are_errors(self):
        def unknown(rows):
            return ak.with_field(rows, np.full(len(rows), 999), "event_number")

        self.rewrite("vertices", unknown)
        with self.assertRaisesRegex(ValueError, "absent from track and truth"):
            compute_allen_metrics(self.path, recall_threshold=0.7, purity_threshold=0.7)
        self.rewrite("tracks", lambda rows: ak.without_field(rows, "run_number"))
        with self.assertRaisesRegex(ValueError, "lacks branches.*run_number"):
            compute_allen_metrics(self.path, recall_threshold=0.7, purity_threshold=0.7)
        (self.root / "allen_configuration.json").unlink()
        with self.assertRaisesRegex(ValueError, "requires allen_configuration"):
            compute_allen_metrics(self.path, recall_threshold=0.7, purity_threshold=0.7)

    def test_events_without_tracks_truth_or_rec_are_retained(self):
        self.rewrite("tracks", lambda rows: rows[rows.event_number != 0])
        self.rewrite("truth", lambda rows: rows[rows.event_number != 1])
        self.rewrite("vertices", lambda rows: rows[rows.event_number != 2])
        self.compare()


if __name__ == "__main__":
    unittest.main()
