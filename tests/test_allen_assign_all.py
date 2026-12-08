"""Default Allen sequences have no assignment gate or mode switch."""

import copy
import json
import math
import unittest

from pvfit.allen import (
    assignment_mode_from_configuration,
    configuration_attributes,
    parameters_from_configuration,
)
from pvfit.optimize.backends.allen import trial_sequence
from tests import test_allen_optimization as fixtures


class AllenAssignAllTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.AllenOptimizationTests("runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_legacy_import_keeps_actual_finite_threshold(self):
        self.assertFalse(assignment_mode_from_configuration(self.fixture.configuration))
        self.assertEqual(
            parameters_from_configuration(self.fixture.configuration)[
                "max_track_seed_chi2"
            ],
            10,
        )

    def test_new_sequence_always_removes_gate_and_switch(self):
        config = self.fixture.configuration
        for name in ("pv_beamline_assign_tracks", "pv_beamline_merge_vertices"):
            config[name]["assign_all_tracks"] = False
        self.fixture.sequence.write_text(json.dumps(config))
        before = self.fixture.sequence.read_bytes()
        result = trial_sequence(self.fixture.cfg, {"max_chi2_tukey": 15.5})
        self.assertTrue(assignment_mode_from_configuration(result))
        for name in ("pv_beamline_assign_tracks", "pv_beamline_merge_vertices"):
            self.assertNotIn("assign_all_tracks", result[name])
        self.assertNotIn("maxTrackSeedChi2XYT", result["pv_beamline_assign_tracks"])
        values = parameters_from_configuration(result)
        self.assertTrue(math.isinf(values["max_track_seed_chi2"]))
        self.assertEqual(values["max_chi2_tukey"], 15.5)
        self.assertEqual(self.fixture.sequence.read_bytes(), before)

    def test_obsolete_runtime_switch_is_rejected(self):
        for value in (False, True):
            config = copy.deepcopy(self.fixture.cfg)
            config["runtime"]["assign_all_tracks"] = value
            with self.assertRaises(ValueError):
                trial_sequence(config, {})

    def test_historical_transition_flags_are_read_but_not_reintroduced(self):
        config = copy.deepcopy(self.fixture.configuration)
        for name in ("pv_beamline_assign_tracks", "pv_beamline_merge_vertices"):
            config[name]["assign_all_tracks"] = True
        self.assertTrue(assignment_mode_from_configuration(config))
        self.assertTrue(
            math.isinf(parameters_from_configuration(config)["max_track_seed_chi2"])
        )
        config["pv_beamline_merge_vertices"]["assign_all_tracks"] = False
        with self.assertRaisesRegex(ValueError, "must agree"):
            parameters_from_configuration(config)

    def test_metadata_records_fixed_convention(self):
        result = trial_sequence(self.fixture.cfg, {})
        p = self.fixture.root / "new.json"
        p.write_text(json.dumps(result))
        self.assertTrue(configuration_attributes(p)["assign_all_tracks"])

    def test_suffixed_instances_get_same_default(self):
        config = {
            name + "_test" if name != "sequence" else name: props
            for name, props in self.fixture.configuration.items()
        }
        self.fixture.sequence.write_text(json.dumps(config))
        result = trial_sequence(self.fixture.cfg, {})
        self.assertTrue(assignment_mode_from_configuration(result))
        self.assertNotIn(
            "maxTrackSeedChi2XYT", result["pv_beamline_assign_tracks_test"]
        )
