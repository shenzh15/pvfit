"""Default assignment has no gate and retains zero-weight members."""

import math
import tempfile
import unittest
from pathlib import Path

import h5py

from pvfit.config_loader import ReconstructionConfig, load_config
from pvfit.fit.save_results_to_hdf5 import save_all_events_to_hdf5
from tests.reco_params import CONFIGS, default_params, shipped_config
from tests.test_chi2_thresholds import SIGMA_XY, chi2_at_fit, make_tracks, process


class AssignAllTracksTests(unittest.TestCase):
    def test_default_needs_no_switch_and_rejects_obsolete_option(self):
        self.assertFalse(hasattr(shipped_config(), "assign_all_tracks"))
        self.assertNotIn("assign_all_tracks", default_params())
        self.assertTrue(math.isinf(default_params()["max_track_seed_chi2"]))
        for value in (False, True):
            mapping = load_config(CONFIGS / "reconstruction.yaml")
            mapping["algorithm"]["assign_all_tracks"] = value
            with self.assertRaises(ValueError):
                ReconstructionConfig.from_mapping(mapping)

    def test_far_track_is_kept_without_moving_fit(self):
        tracks = make_tracks([0.0], outlier_chi2=1000.0)
        params = default_params(max_chi2_tukey=10.0)
        reference = process(tracks.iloc[:-1].copy(), [(0.0, 0.0)], params)[
            "vertex_rec_info"
        ][0]
        actual = process(tracks, [(0.0, 0.0)], params)["vertex_rec_info"][0]
        self.assertEqual(actual["track_index"], list(range(5)))
        self.assertEqual(actual["assigned_index"], list(range(5)))
        for key in (
            "Params_rec_x",
            "Params_rec_z",
            "Params_rec_t",
            "cov_00",
            "n_tracks_weighted",
        ):
            self.assertAlmostEqual(actual[key], reference[key])

    def test_zero_weight_at_final_position_does_not_remove_member(self):
        tracks = make_tracks([0.05], outlier_chi2=9.9, outlier_time=0.0)
        params = default_params(max_fit_iterations=1)
        vertex = process(tracks, [(0.0, 0.0)], params)["vertex_rec_info"][0]
        self.assertGreater(chi2_at_fit(tracks, vertex, 4), params["max_chi2_tukey"])
        self.assertEqual(vertex["track_index"], list(range(5)))

    def test_every_finite_track_chooses_its_closest_seed(self):
        tracks = make_tracks([0.0, 0.5], outlier_chi2=1000.0, outlier_time=0.4)
        vertices = process(tracks, [(0.0, 0.0), (0.0, 0.5)], default_params())[
            "vertex_rec_info"
        ]
        members = sorted(vertices, key=lambda v: v["Params_rec_t"])
        self.assertEqual(members[0]["track_index"], [0, 1, 2, 3])
        self.assertEqual(members[1]["track_index"], [4, 5, 6, 7, 8])
        self.assertLess(abs(members[1]["Params_rec_x"]), SIGMA_XY)

    def test_hdf5_records_unbounded_assignment_without_a_config_switch(self):
        tracks = make_tracks([0.0], outlier_chi2=1000.0)
        for col in ("ovtx_x", "ovtx_y", "ovtx_z", "ovtx_t", "p", "pt", "chi2"):
            tracks[col] = 0.0
        tracks["fromPV"] = True
        params = default_params()
        result = process(tracks, [(0.0, 0.0)], params)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.h5"
            save_all_events_to_hdf5([result], str(path), params)
            with h5py.File(path) as f:
                self.assertTrue(f.attrs["assign_all_tracks"])
                self.assertTrue(math.isinf(f.attrs["reco_max_track_seed_chi2"]))
                self.assertEqual(
                    len(next(iter(f.values()))["rec_vertices/track_indices"][0]), 5
                )

    def test_assignment_does_not_turn_an_all_zero_weight_fit_into_a_vertex(self):
        tracks = make_tracks([0.0], outlier_chi2=1000.0)
        result = process(tracks, [(0.0, 100.0)], default_params())
        self.assertEqual(result["vertex_rec_info"], [])
