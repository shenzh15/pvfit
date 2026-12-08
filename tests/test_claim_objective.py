"""The one-to-one claim objective: scorer counters, configuration, trials and export."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import optuna
import yaml

from pvfit.analysis.binned_rate import make_bins
from pvfit.analysis.events import list_event_ids, read_events
from pvfit.analysis.rate_accumulators import ClaimTrack
from pvfit.config_loader import AnalysisConfig
from pvfit.optimize.analysis import load_study_data
from pvfit.optimize.backends import get_backend
from pvfit.optimize.config import load_optimization_settings
from pvfit.optimize.constants import (
    AUDIT_COLUMNS,
    CLAIM_OBJECTIVE_COLUMNS,
    CLAIM_OBJECTIVE_MODE,
    DIRECTIONS,
    OBJECTIVE_COLUMNS,
)
from pvfit.optimize.constraints import trial_constraints
from pvfit.optimize.export import export_results
from pvfit.optimize.metrics import compute_metrics, event_counts, main
from pvfit.optimize.trial import make_objective
from tests.test_rate_analyses import write_events

# Event 0: the halves of true0 tie (the first claims, the second is fake), and
# a rec merging true1 and true2 claims only true1. Event 1: a rec sharing two
# tracks is below the floor, a rec with no truth is fake. Event 2: no truth.
EVENTS = [
    (
        [{"tracks": range(10)}, {"tracks": range(10, 20)}, {"tracks": range(20, 26)}],
        [
            {"tracks": range(5)},
            {"tracks": range(5, 10)},
            {"tracks": [*range(10, 20), *range(20, 26)]},
        ],
    ),
    (
        [{"tracks": range(10)}],
        [{"tracks": [0, 1, 40, 41, 42]}, {"tracks": range(50, 56)}],
    ),
    ([], [{"tracks": range(4)}]),
]


class ClaimCounterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.hdf5 = self.root / "events.h5"
        write_events(self.hdf5, EVENTS)

    def test_event_counters_are_optional(self):
        true, rec = EVENTS[0]
        members = ([list(v["tracks"]) for v in true], [list(v["tracks"]) for v in rec])
        self.assertNotIn("claimed_true", event_counts(*members, 0.7, 0.7))
        counts = event_counts(*members, 0.7, 0.7, claim_min_shared_tracks=3)
        self.assertEqual((counts["claimed_true"], counts["unclaimed_rec"]), (2, 1))
        # A shared-track floor of 1 does not rescue the merged true2.
        counts = event_counts(*members, 0.7, 0.7, claim_min_shared_tracks=1)
        self.assertEqual((counts["claimed_true"], counts["unclaimed_rec"]), (2, 1))

    def test_hdf5_scorer_equals_the_claim_track_analysis(self):
        for minimum in (1, 2, 3):
            with self.subTest(minimum=minimum):
                result = compute_metrics(
                    self.hdf5,
                    recall_threshold=0.7,
                    purity_threshold=0.7,
                    claim_min_shared_tracks=minimum,
                )
                settings = AnalysisConfig(
                    analyses=("claim_track",), claim_min_shared_tracks=minimum
                )
                accumulator = ClaimTrack(settings, make_bins(1, 100, 100))
                for event in read_events(self.hdf5, list_event_ids(self.hdf5)):
                    accumulator.update(event, None)
                efficiency, fake = accumulator.finalize(accumulator.partial(), None)
                counts = result["counts"]
                self.assertEqual(
                    (counts["claimed_true"], counts["true_vertices"]),
                    efficiency.counts.overall()[3:],
                )
                self.assertEqual(
                    (counts["unclaimed_rec"], counts["rec_vertices"]),
                    fake.counts.overall()[3:],
                )
                self.assertEqual(result["claim_min_shared_tracks"], minimum)
                for name in CLAIM_OBJECTIVE_COLUMNS:
                    self.assertIn(name, result["rates"])
        # Floor 3: event 0 claims true0 and true1, event 1 claims nothing.
        self.assertEqual((counts["claimed_true"], counts["unclaimed_rec"]), (2, 4))
        plain = compute_metrics(self.hdf5, recall_threshold=0.7, purity_threshold=0.7)
        self.assertNotIn("claimed_true", plain["counts"])
        self.assertNotIn(CLAIM_OBJECTIVE_COLUMNS[0], plain["rates"])
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                compute_metrics(
                    self.hdf5,
                    recall_threshold=0.7,
                    purity_threshold=0.7,
                    claim_min_shared_tracks=bad,
                )

    def test_command_line_option(self):
        output = self.root / "objectives.json"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            main(
                [
                    "--input",
                    str(self.hdf5),
                    "--output",
                    str(output),
                    "--claim-min-shared-tracks",
                    "3",
                ]
            )
        rates = json.loads(output.read_text())["rates"]
        self.assertEqual(rates["efficiency_claim_true_overall"], 2 / 4)
        self.assertEqual(rates["fake_rate_claim_rec_overall"], 4 / 6)
        self.assertIn("fake_rate_claim_rec_overall", printed.getvalue())


class Backend:
    """Records the scorer arguments and returns fixed old and claim rates."""

    analysis_method_name = None

    def __init__(self, root, split=0.01):
        self.root, self.split, self.runs, self.arguments = root, split, 0, None

    def write_config(self, *args):
        return self.root / "config"

    def derived(self, *args):
        return {}

    def reconstruct(self, *args):
        self.runs += 1
        return self.root / "unused.root"

    def score(self, data, config, trial_dir, *args, extra_arguments=()):
        self.arguments = tuple(extra_arguments)
        rates = dict.fromkeys(AUDIT_COLUMNS, 0.01)
        rates.update(
            efficiency_true_overall=0.85,
            fake_rate_rec_overall=0.008,
            efficiency_claim_true_overall=0.9,
            fake_rate_claim_rec_overall=0.004,
            split_rate_true_overall=self.split,
        )
        path = trial_dir / "objectives.json"
        path.write_text(json.dumps({"rates": rates}))
        return path


class ClaimOptimizationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def objective(self, backend, **caps):
        return make_objective(
            backend,
            {},
            1,
            "input",
            self.root,
            self.root,
            analysis_cfg={"analysis": {"claim_min_shared_tracks": 4}},
            search_space={"constant": {"type": "int", "low": 1, "high": 1}},
            objective_mode=CLAIM_OBJECTIVE_MODE,
            **caps,
        )

    def study(self, constrained):
        study = optuna.create_study(
            directions=DIRECTIONS,
            storage=f"sqlite:///{self.root / 'study.db'}",
            sampler=optuna.samplers.NSGAIISampler(
                population_size=2,
                seed=1,
                constraints_func=trial_constraints if constrained else None,
            ),
        )
        objectives = dict(zip(CLAIM_OBJECTIVE_COLUMNS, DIRECTIONS, strict=True))
        study.set_user_attr("task_configuration", {"objectives": objectives})
        return study

    def test_configuration_makes_caps_opt_in(self):
        template = Path(__file__).parents[1] / "configs/optimization_allen.yaml"
        config = yaml.safe_load(template.read_text())
        path = self.root / "optimization.yaml"
        config["study"]["objective"] = CLAIM_OBJECTIVE_MODE
        for caps in ({}, {"max_split_rate_true": 0.005}, {"max_merge_rate_true": 0.03}):
            config["constraints"] = caps
            path.write_text(yaml.safe_dump(config))
            with self.subTest(caps=caps):
                self.assertEqual(load_optimization_settings(path)["constraints"], caps)
        config["study"]["objective"] = "efficiency_fake"
        config["constraints"] = {}
        path.write_text(yaml.safe_dump(config))
        self.assertEqual(
            load_optimization_settings(path)["constraints"],
            {"max_split_rate_true": 0.005},
        )
        config["study"]["objective"] = "claim"
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, "claim_efficiency_fake"):
            load_optimization_settings(path)

    def test_trials_optimize_claim_rates_without_caps_and_export(self):
        backend = Backend(self.root)
        study = self.study(constrained=False)
        with contextlib.redirect_stdout(io.StringIO()):
            study.optimize(self.objective(backend), n_trials=2)
        self.assertEqual(backend.runs, 1)
        self.assertEqual(backend.arguments, ("--claim-min-shared-tracks", 4))
        first, reused = study.trials
        self.assertEqual(first.values, [0.9, 0.004])
        self.assertEqual(reused.values, [0.9, 0.004])
        self.assertEqual(reused.user_attrs["duplicate_of_trial_number"], 0)
        for trial in (first, reused):
            self.assertEqual(trial.user_attrs["objective_mode"], CLAIM_OBJECTIVE_MODE)
            self.assertNotIn("max_split_rate_true", trial.user_attrs)
            self.assertTrue(trial.user_attrs["is_feasible"])
            self.assertEqual(trial.user_attrs["efficiency_true_overall"], 0.85)
        saved = json.loads((self.root / "trial_0/metrics.json").read_text())
        self.assertEqual(list(saved["objectives"]), list(CLAIM_OBJECTIVE_COLUMNS))
        self.assertEqual(
            set(saved["audit_metrics"]), {*OBJECTIVE_COLUMNS, *AUDIT_COLUMNS}
        )
        self.assertNotIn("max_split_rate_true", saved)
        with contextlib.redirect_stdout(io.StringIO()):
            export_results(study, self.root)
        trials, unique, front = load_study_data(self.root)
        self.assertEqual(list(trials[CLAIM_OBJECTIVE_COLUMNS[0]]), [0.9, 0.9])
        self.assertEqual(list(trials["efficiency_true_overall"]), [0.85, 0.85])
        self.assertTrue(trials["is_feasible"].all())
        self.assertEqual(list(front.trial_number), [0])

    def test_an_explicit_split_cap_still_constrains(self):
        backend = Backend(self.root, split=0.006)
        study = self.study(constrained=True)
        with contextlib.redirect_stdout(io.StringIO()):
            study.optimize(
                self.objective(backend, max_split_rate_true=0.005), n_trials=1
            )
        (trial,) = study.trials
        self.assertEqual(trial.user_attrs["max_split_rate_true"], 0.005)
        self.assertFalse(trial.user_attrs["is_feasible"])
        self.assertAlmostEqual(trial.system_attrs["constraints"][0], 0.001)
        self.assertEqual(study.best_trials, [])

    def test_efficiency_fake_still_requires_a_split_cap(self):
        with self.assertRaisesRegex(ValueError, "requires max_split_rate_true"):
            make_objective(
                Backend(self.root),
                {},
                1,
                "input",
                self.root,
                self.root,
                analysis_cfg={"analysis": {}},
                search_space={},
                max_split_rate_true=None,
            )

    def test_allen_cleanup_checks_claim_counters(self):
        trial_dir = self.root / "trial_0"
        trial_dir.mkdir()
        (trial_dir / "histograms.root").write_bytes(b"reconstruction")
        study = optuna.create_study(directions=DIRECTIONS)
        trial = study.ask()
        trial.set_user_attr("objective_mode", CLAIM_OBJECTIVE_MODE)
        study.tell(trial, [9 / 10, 1 / 9])
        frozen = study.trials[0]
        counts = {
            "true_vertices": 10,
            "claimed_true": 9,
            "rec_vertices": 9,
            "unclaimed_rec": 1,
        }
        rates = dict.fromkeys((*OBJECTIVE_COLUMNS, *AUDIT_COLUMNS), 0.01)
        rates.update(
            efficiency_claim_true_overall=9 / 10, fake_rate_claim_rec_overall=1 / 9
        )
        metrics = {
            "trial_number": 0,
            "objectives": {k: rates[k] for k in CLAIM_OBJECTIVE_COLUMNS},
            "audit_metrics": {
                k: rates[k] for k in (*OBJECTIVE_COLUMNS, *AUDIT_COLUMNS)
            },
        }
        (trial_dir / "metrics.json").write_text(json.dumps(metrics))
        backend = get_backend("allen")
        (trial_dir / "objectives.json").write_text(
            json.dumps({"counts": {**counts, "claimed_true": 8}, "rates": rates})
        )
        with self.assertRaisesRegex(ValueError, "claim rates disagree"):
            backend.cleanup_completed(trial_dir, frozen)
        self.assertTrue((trial_dir / "histograms.root").exists())
        (trial_dir / "objectives.json").write_text(
            json.dumps({"counts": counts, "rates": rates})
        )
        backend.cleanup_completed(trial_dir, frozen)
        self.assertFalse((trial_dir / "histograms.root").exists())


if __name__ == "__main__":
    unittest.main()
