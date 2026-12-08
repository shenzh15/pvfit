"""Independent spatial sequence mapping, exclusive rows, and optimizer adapter."""

import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import awkward as ak
import numpy as np
import pandas as pd
import uproot
import yaml

from pvfit.optimize.backends import get_backend
from pvfit.optimize.backends.allen_spatial import (
    ALGORITHMS,
    parameters_from_configuration,
    trial_sequence,
)
from pvfit.optimize.condor import prepare_submission
from pvfit.optimize.metrics import event_counts
from pvfit.optimize.spatial_metrics import (
    TREES,
    compute_spatial_metrics,
    rec_memberships,
)
from tests import test_allen_optimization as fixtures

CONFIG = {
    "sequence": {
        "configured_algorithms": [
            [name + "_t", name, "DeviceAlgorithm"] for name in ALGORITHMS
        ]
    },
    "velo_kalman_filter": {"hit_time_resolution_ns": 0.05},
    "pv_spatial_prepare_tracks": {},
    "pv_spatial_histo": {
        "Nbins_z": 800,
        "dz": 0.5,
        "zmin": -200.0,
        "zmax": 200.0,
        "smear_window_nbins": 2,
        "SMOG2_pp_separation": -341.0,
        "pp_maxTrackZ0Err": 1.5,
        "maxTrackBLChi2XY": 10.0,
    },
    "pv_spatial_peak": {
        "Nbins_z": 800,
        "dz": 0.5,
        "zmin": -200.0,
        "SMOG2_pp_separation": -341.0,
        "pp_minTracks": 2.5,
    },
    "pv_spatial_assign_tracks": {},
    "pv_spatial_fitter": {
        "maxChi2Tukey": 12.0,
        "maxFitIter": 10,
        "maxDeltaZConverged": 0.0005,
    },
    "pv_spatial_merge_vertices": {
        "maxChi2Tukey": 12.0,
        "minChi2Dist": 25.0,
        "maxFitIter": 10,
        "maxDeltaZConverged": 0.0005,
        "enable_monitor": True,
    },
}


def write_fixture(path, overflow=False):
    # Distinct clones retain row identity; no cross-vertex shared rows.
    with uproot.recreate(path) as root:
        root[TREES["events"]] = {
            "run_number": np.array([1, 1]),
            "event_number": np.array([1, 2]),
            "n_input_tracks": np.array([6, 0]),
            "n_vertices": np.array([2, 0]),
            "capacity_overflow": np.array([overflow, False]),
        }
        root[TREES["tracks"]] = {
            "run_number": np.ones(6, dtype="i8"),
            "event_number": np.ones(6, dtype="i8"),
            "mc_key": np.array([10, 10, 11, 12, 13, -1]),
        }
        root[TREES["truth"]] = {
            "run_number": np.array([1]),
            "event_number": np.array([1]),
            "effective_pv_key": np.array([3]),
            "track_keys": ak.Array([[10, 11, 12, 13]]),
        }
        root[TREES["vertices"]] = {
            "run_number": np.array([1, 1]),
            "event_number": np.array([1, 1]),
            "vertex_index": np.array([0, 1]),
            "track_row_indices": ak.Array([[0, 2, 3], [1, 4, 5]]),
            "track_mc_keys": ak.Array([[10, 11, 12], [10, 13, -1]]),
        }


class SpatialMetricsTests(unittest.TestCase):
    def test_claim_counts_distinct_clones_unlabelled_row_and_empty_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "histograms.root"
            write_fixture(path)
            (path.parent / "allen_configuration.json").write_text(json.dumps(CONFIG))
            expected = event_counts(
                [[0, 1, 2, 3, 4]],
                [[0, 2, 3], [1, 4, 5]],
                0.7,
                0.7,
                claim_min_shared_tracks=3,
            )
            for workers in (1, 2):
                result = compute_spatial_metrics(
                    path,
                    recall_threshold=0.7,
                    purity_threshold=0.7,
                    workers=workers,
                    batch_events=1,
                    claim_min_shared_tracks=3,
                )
                self.assertEqual(result["counts"], {**expected, "events": 2})
                self.assertEqual(result["counts"]["claimed_true"], 1)
                self.assertEqual(result["counts"]["unclaimed_rec"], 1)
                self.assertEqual(
                    result["membership_audit"],
                    {
                        "input_tracks": 6,
                        "assigned_input_tracks": 6,
                        "unassigned_input_tracks": 0,
                    },
                )
                self.assertFalse(result["pv_uses_time"])
            write_fixture(path, overflow=True)
            with self.assertRaisesRegex(ValueError, "overflow"):
                compute_spatial_metrics(
                    path, recall_threshold=0.7, purity_threshold=0.7
                )
            write_fixture(path)
            with uproot.open(path) as root:
                tracks = root[TREES["tracks"]].arrays(library="np")
            with uproot.update(path) as root:
                root[TREES["tracks"]] = {
                    name: np.concatenate([values, values])
                    for name, values in tracks.items()
                }
            with self.assertRaisesRegex(ValueError, "inventory counts differ"):
                compute_spatial_metrics(
                    path, recall_threshold=0.7, purity_threshold=0.7
                )

    def test_reject_duplicate_shared_rows_and_key_mapping(self):
        good = {
            "vertex_index": 0,
            "track_row_indices": np.array([0, 2]),
            "track_mc_keys": np.array([10, 12]),
        }
        for field, value in [
            ("track_row_indices", np.array([0, 0])),
            ("track_row_indices", np.array([0, 3])),
            ("track_mc_keys", np.array([10, 13])),
            ("vertex_index", 2),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                rec_memberships(
                    np.array([10, 11, 12]), pd.DataFrame([{**good, field: value}])
                )
        with self.assertRaisesRegex(ValueError, "share an input track row"):
            rec_memberships(
                np.array([10, 11, 12]),
                pd.DataFrame([good, {**good, "vertex_index": 1}]),
            )


class SpatialBackendTests(unittest.TestCase):
    def setUp(self):
        fixtures.AllenOptimizationTests.setUp(self)
        self.sequence.write_text(json.dumps(CONFIG))
        self.backend = get_backend("allen_spatial")

    def test_private_binning_threshold_mapping_and_no_time_parameters(self):
        self.backend.validate_config(self.cfg)
        cfg = trial_sequence(
            self.cfg,
            {"n_bins_z": 400, "max_chi2_tukey": 15.0, "min_tracks_in_seed": 2.0},
        )
        self.assertEqual(cfg["pv_spatial_histo"]["dz"], 1.0)
        self.assertEqual(cfg["pv_spatial_peak"]["dz"], 1.0)
        self.assertEqual(cfg["pv_spatial_peak"]["pp_minTracks"], 2.0)
        self.assertEqual(cfg["pv_spatial_fitter"]["maxChi2Tukey"], 15.0)
        self.assertEqual(cfg["pv_spatial_merge_vertices"]["maxChi2Tukey"], 15.0)
        self.assertEqual(
            self.backend.derived(
                {"n_bins_z": 400, "min_tracks_in_seed": 2.0}, self.cfg
            )["derived_scaled_min_tracks_in_seed"],
            4.0,
        )
        self.assertEqual(json.loads(self.sequence.read_text()), CONFIG)
        for sampled in (
            {"n_bins_t": 32},
            {"hit_time_resolution_ns": 0.1},
            {"max_chi2_tukey": 0},
            {"n_bins_z": 2},
            {"n_bins_z": 3.5},
            {"smear_window_nbins": True},
        ):
            with self.assertRaises(ValueError):
                trial_sequence(self.cfg, sampled)
        parameters = parameters_from_configuration(cfg)
        cfg["velo_kalman_filter"]["hit_time_resolution_ns"] = 1000.0
        self.assertEqual(parameters_from_configuration(cfg), parameters)

    def test_reject_mixed_or_inconsistent_sequences(self):
        for algorithm, prop, value in [
            ("pv_spatial_histo", "dt", 0.05),
            ("pv_spatial_peak", "Nbins_z", 400),
            ("pv_spatial_histo", "dz", 1.0),
            ("pv_spatial_merge_vertices", "maxChi2Tukey", 14.0),
        ]:
            cfg = copy.deepcopy(CONFIG)
            cfg[algorithm][prop] = value
            with self.assertRaises(ValueError):
                parameters_from_configuration(cfg)
        for name in ("pv_beamline_histo", "run3_pv_beamline_histo"):
            cfg = copy.deepcopy(CONFIG)
            cfg[name] = {}
            with self.assertRaises(ValueError):
                parameters_from_configuration(cfg)
        cfg = copy.deepcopy(CONFIG)
        cfg["sequence"]["configured_algorithms"].pop()
        with self.assertRaises(ValueError):
            parameters_from_configuration(cfg)
        cfg = copy.deepcopy(CONFIG)
        cfg["sequence"]["configured_algorithms"][1][0] = (
            "pv_beamline_histo::pv_beamline_histo_t"
        )
        with self.assertRaises(ValueError):
            parameters_from_configuration(cfg)

    def test_condor_preserves_independent_spatial_backend(self):
        self.cfg["runtime"]["n_events"] = 2
        reco = self.root / "allen_spatial.yaml"
        reco.write_text(yaml.safe_dump(self.cfg))
        analysis = self.root / "analysis.yaml"
        analysis.write_text("analysis: {recall_threshold: 0.7, purity_threshold: 0.7}")
        cfg = {
            "study": {
                "name": "spatial_test",
                "output_dir": str(self.root / "output"),
                "n_trials": 2,
                "n_jobs": 1,
                "population_size": 2,
                "sampler_seed": 42,
                "objective": "claim_efficiency_fake",
            },
            "execution": {
                "backend": "allen_spatial",
                "reconstruction_config": str(reco),
                "analysis_config": str(analysis),
                "all_input_files": True,
                "metric_workers": 1,
            },
            "search_space": {
                "max_chi2_tukey": {"type": "float", "low": 12.0, "high": 12.0}
            },
        }
        path = self.root / "optimization.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with patch(
            "pvfit.optimize.condor.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, "", ""),
        ):
            folder = prepare_submission(path, {}, submit=False)
        self.assertEqual(
            yaml.safe_load((folder / "optimization.yaml").read_text())["execution"][
                "backend"
            ],
            "allen_spatial",
        )
        from pvfit.optimize.backends.allen_spatial import AllenSpatialBackend
        from pvfit.optimize.condor_worker import run_worker

        def reconstruct(backend, config_path, trial_dir, root):
            output = trial_dir / "histograms.root"
            write_fixture(output)
            return output

        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "test-device"}),
            patch.object(AllenSpatialBackend, "reconstruct", reconstruct),
        ):
            run_worker(folder / "manifest.json")
        self.assertEqual(
            json.loads((folder / "status.json").read_text())["state"], "complete"
        )
        study = folder.parents[1]
        self.assertFalse((study / "trial_0/histograms.root").exists())
        result = json.loads((study / "trial_0/objectives.json").read_text())
        self.assertEqual(result["counts"]["events"], 2)
        self.assertEqual(result["counts"]["claimed_true"], 1)
        self.assertEqual(result["counts"]["unclaimed_rec"], 1)


if __name__ == "__main__":
    unittest.main()
