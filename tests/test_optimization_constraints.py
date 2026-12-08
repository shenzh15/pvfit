"""Feasibility affects sampling, duplicate reuse, exports and notebook fronts."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import optuna
import yaml

from pvfit.optimize.analysis import load_study_data
from pvfit.optimize.config import check_study_configuration, load_optimization_settings
from pvfit.optimize.constants import AUDIT_COLUMNS, DIRECTIONS
from pvfit.optimize.constraints import trial_constraints
from pvfit.optimize.export import export_results
from pvfit.optimize.trial import make_objective


class ConstraintsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def study(self):
        return optuna.create_study(
            study_name="constraints",
            directions=DIRECTIONS,
            storage=f"sqlite:///{self.root / 'study.db'}",
            sampler=optuna.samplers.NSGAIISampler(
                population_size=2, seed=42, constraints_func=trial_constraints
            ),
        )

    def add(self, study, eff, fake, split):
        trial = study.ask()
        trial.set_user_attr("max_split_rate_true", 0.005)
        trial.set_user_attr("param_signature", str(trial.number))
        for name in AUDIT_COLUMNS:
            trial.set_user_attr(
                name, split if name == "split_rate_true_overall" else 0.9
            )
        study.tell(trial, [eff, fake])
        return trial

    def test_boundary_uses_true_split_and_missing_or_nonfinite_is_an_error(self):
        for split, feasible in ((0.004999, True), (0.005, True), (0.005001, False)):
            attrs = {
                "split_rate_true_overall": split,
                "split_rate_rec_overall": 0.9,
                "max_split_rate_true": 0.005,
            }
            self.assertEqual(
                trial_constraints(SimpleNamespace(user_attrs=attrs))[0] <= 0, feasible
            )
        for bad in (None, float("nan"), float("inf"), -0.1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trial_constraints(
                    SimpleNamespace(
                        user_attrs={
                            "split_rate_true_overall": bad,
                            "max_split_rate_true": 0.005,
                        }
                    )
                )

    def test_feasible_front_survives_infeasible_dominator_and_database_reload(self):
        study = self.study()
        self.add(study, 0.99, 0.001, 0.006)  # dominates everyone, but violates the cap
        self.add(study, 0.80, 0.02, 0.005)  # boundary passes
        self.add(study, 0.85, 0.03, 0.002)  # genuine efficiency/fake tradeoff
        self.add(study, 0.70, 0.04, 0.001)  # feasible but dominated
        reloaded = optuna.load_study(
            study_name="constraints", storage=f"sqlite:///{self.root / 'study.db'}"
        )
        self.assertEqual({t.number for t in reloaded.best_trials}, {1, 2})
        with contextlib.redirect_stdout(io.StringIO()):
            export_results(reloaded, self.root)
        with (self.root / "pareto_front.csv").open() as stream:
            self.assertEqual(
                {int(row["trial_number"]) for row in csv.DictReader(stream)}, {1, 2}
            )
        all_rows, unique, front = load_study_data(self.root)
        self.assertEqual(set(front.trial_number), {1, 2})
        self.assertEqual(list(all_rows.is_feasible), [False, True, True, True])
        self.assertEqual(len(unique), 4)
        # Same export code must also work after --export-only reloads a study.
        self.assertAlmostEqual(reloaded.trials[0].system_attrs["constraints"][0], 0.001)

    def test_empty_or_entirely_infeasible_study_has_no_acceptable_front(self):
        study = self.study()
        for add_trial in (False, True):
            if add_trial:
                self.add(study, 0.99, 0.0, 0.006)
            with contextlib.redirect_stdout(io.StringIO()):
                export_results(study, self.root)
            self.assertTrue(load_study_data(self.root)[2].empty)

    def test_cap_is_configurable_validated_and_pinned_for_resume(self):
        template = Path(__file__).parents[1] / "configs/optimization_allen.yaml"
        config = yaml.safe_load(template.read_text())
        path = self.root / "optimization.yaml"
        for value in (0, 0.005, 1):
            config["constraints"] = {"max_split_rate_true": value}
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(
                load_optimization_settings(path)["constraints"]["max_split_rate_true"],
                value,
            )
        for value in (True, "0.005", -1, 1.1, float("inf"), float("nan"), None):
            config["constraints"] = {"max_split_rate_true": value}
            path.write_text(yaml.safe_dump(config))
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_optimization_settings(path)
        config["constraints"] = {"split_typo": 0.005}
        path.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, "max_split_rate_true"):
            load_optimization_settings(path)
        study = self.study()
        task = {
            "backend": "allen",
            "inputs": [],
            "implementation": {},
            "constraints": {"max_split_rate_true": 0.005},
        }
        check_study_configuration(study, task)
        with self.assertRaisesRegex(ValueError, "constraints.*new study"):
            check_study_configuration(
                study, {**task, "constraints": {"max_split_rate_true": 0.006}}
            )

    def test_infeasible_duplicate_keeps_rates_and_constraint_without_rerunning(self):
        class Backend:
            analysis_method_name = None
            runs = 0

            def write_config(self, *args):
                return self.root / "config"

            def derived(self, *args):
                return {}

            def reconstruct(self, *args):
                self.runs += 1
                return self.root / "unused.root"

            def score(self, data, config, trial_dir, *args):
                path = trial_dir / "objectives.json"
                rates = dict.fromkeys(AUDIT_COLUMNS, 0.01)
                rates.update(
                    efficiency_true_overall=0.9,
                    fake_rate_rec_overall=0.01,
                    split_rate_true_overall=0.006,
                )
                path.write_text(json.dumps({"rates": rates}))
                return path

        backend = Backend()
        backend.root = self.root
        study = self.study()
        objective = make_objective(
            backend,
            {},
            1,
            "input",
            self.root,
            self.root,
            analysis_cfg={"analysis": {}},
            search_space={"constant": {"type": "int", "low": 1, "high": 1}},
        )
        study.optimize(objective, n_trials=2)
        self.assertEqual(backend.runs, 1)
        self.assertEqual(study.trials[0].values, [0.9, 0.01])
        self.assertEqual(study.trials[1].user_attrs["duplicate_of_trial_number"], 0)
        self.assertEqual(
            study.trials[0].system_attrs["constraints"],
            study.trials[1].system_attrs["constraints"],
        )
        self.assertFalse(study.trials[1].user_attrs["is_feasible"])
        self.assertEqual(study.best_trials, [])
        saved = json.loads((self.root / "trial_1/metrics.json").read_text())
        self.assertFalse(saved["is_feasible"])
        self.assertEqual(saved["max_split_rate_true"], 0.005)

    def test_merge_boundary_export_reload_and_missing_cap_are_checked(self):
        study = self.study()
        for eff, fake, split, merge in [
            (0.99, 0.001, 0.001, 0.025001),
            (0.85, 0.01, 0.005, 0.025),
            (0.84, 0.02, 0.001, 0.02),
            (0.98, 0.002, 0.006, 0.01),
        ]:
            trial = study.ask()
            for key, value in dict(
                max_split_rate_true=0.005,
                max_merge_rate_true=0.025,
                split_rate_true_overall=split,
                merge_rate_true_overall=merge,
                param_signature=str(trial.number),
            ).items():
                trial.set_user_attr(key, value)
            study.tell(trial, [eff, fake])
        reloaded = optuna.load_study(
            study_name="constraints", storage=f"sqlite:///{self.root / 'study.db'}"
        )
        self.assertEqual({t.number for t in reloaded.best_trials}, {1})
        self.assertEqual(len(reloaded.trials[0].system_attrs["constraints"]), 2)
        with contextlib.redirect_stdout(io.StringIO()):
            export_results(reloaded, self.root)
        rows, _, front = load_study_data(self.root)
        self.assertEqual(list(rows.is_feasible), [False, True, True, False])
        self.assertEqual(set(front.trial_number), {1})
        for bad in (None, float("nan"), float("inf"), -0.1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trial_constraints(
                    SimpleNamespace(
                        user_attrs={
                            **reloaded.trials[0].user_attrs,
                            "merge_rate_true_overall": bad,
                        }
                    )
                )
        # Corrupt CSV must not silently drop the merge constraint.
        path = self.root / "all_trials.csv"
        with path.open() as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        for row in rows:
            row["max_merge_rate_true"] = ""
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "merge constraint caps"):
            load_study_data(self.root)

    def test_merge_cap_configuration_and_resume_guard(self):
        template = Path(__file__).parents[1] / "configs/optimization_allen.yaml"
        config = yaml.safe_load(template.read_text())
        path = self.root / "optimization.yaml"
        for value in (0, 0.025, 1):
            config["constraints"]["max_merge_rate_true"] = value
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(
                load_optimization_settings(path)["constraints"]["max_merge_rate_true"],
                value,
            )
        for value in (True, "0.025", None, -0.01, 1.1, float("nan")):
            config["constraints"]["max_merge_rate_true"] = value
            path.write_text(yaml.safe_dump(config))
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_optimization_settings(path)
        study = self.study()
        task = {
            "backend": "allen",
            "inputs": [],
            "implementation": {},
            "constraints": {"max_split_rate_true": 0.005},
        }
        check_study_configuration(study, task)
        with self.assertRaisesRegex(ValueError, "constraints.*new study"):
            check_study_configuration(
                study,
                {
                    **task,
                    "constraints": {
                        **task["constraints"],
                        "max_merge_rate_true": 0.025,
                    },
                },
            )

    def test_merge_infeasible_duplicate_is_not_reconstructed_or_promoted(self):
        class Backend:
            analysis_method_name = None
            runs = 0

            def write_config(self, *args):
                return self.root / "config"

            def derived(self, *args):
                return {}

            def reconstruct(self, *args):
                self.runs += 1
                return self.root / "unused.root"

            def score(self, data, config, trial_dir, *args):
                path = trial_dir / "objectives.json"
                rates = dict.fromkeys(AUDIT_COLUMNS, 0.001)
                rates.update(
                    efficiency_true_overall=0.9,
                    fake_rate_rec_overall=0.001,
                    merge_rate_true_overall=0.03,
                )
                path.write_text(json.dumps({"rates": rates}))
                return path

        backend = Backend()
        backend.root = self.root
        study = self.study()

        def factory(cap):
            return make_objective(
                backend,
                {},
                1,
                "input",
                self.root,
                self.root,
                analysis_cfg={"analysis": {}},
                search_space={"constant": {"type": "int", "low": 1, "high": 1}},
                max_merge_rate_true=cap,
            )

        study.optimize(factory(0.025), n_trials=2)
        self.assertEqual(backend.runs, 1)
        self.assertEqual(study.best_trials, [])
        self.assertEqual(
            study.trials[0].system_attrs["constraints"],
            study.trials[1].system_attrs["constraints"],
        )
        saved = json.loads((self.root / "trial_1/metrics.json").read_text())
        self.assertFalse(saved["is_feasible"])
        self.assertEqual(saved["max_merge_rate_true"], 0.025)
        self.assertAlmostEqual(saved["merge_constraint"], 0.005)
        with self.assertRaisesRegex(ValueError, "different rate caps"):
            study.optimize(factory(0.035), n_trials=1)

    def test_old_four_objective_export_is_not_silently_relabelled(self):
        study = optuna.create_study(
            directions=["maximize", "minimize", "minimize", "minimize"]
        )
        with self.assertRaisesRegex(ValueError, "new study name"):
            export_results(study, self.root)


if __name__ == "__main__":
    unittest.main()
