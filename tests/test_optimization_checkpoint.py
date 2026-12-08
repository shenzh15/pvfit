"""Crash windows, NSGA-II RNG continuity and successful-trial budgets."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import optuna

from pvfit.optimize.checkpoint import CheckpointRunner
from pvfit.optimize.constraints import trial_constraints
from pvfit.optimize.trial import get_live_trial_generation, sample_params

SPACE = {
    "x": {"type": "float", "low": 0.01, "high": 1.0},
    "y": {"type": "int", "low": 1, "high": 50},
    "fixed": {"type": "float", "low": 25.0, "high": 25.0},
}


def open_study(folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    return optuna.create_study(
        study_name="resume_test",
        storage=f"sqlite:///{Path(folder) / 'optuna_study.db'}",
        directions=["maximize", "minimize"],
        load_if_exists=True,
        sampler=optuna.samplers.NSGAIISampler(
            seed=19,
            population_size=4,
            constraints_func=trial_constraints,
        ),
    )


def objective(trial):
    params = sample_params(trial, SPACE)
    trial.set_user_attr("max_split_rate_true", 0.005)
    trial.set_user_attr("max_merge_rate_true", 0.025)
    trial.set_user_attr("merge_rate_true_overall", params["y"] / 1000)
    trial.set_user_attr("split_rate_true_overall", params["x"] * 0.01)
    trial.set_user_attr("generation", get_live_trial_generation(trial))
    return params["x"], params["y"] / 50


def trace(study):
    return [
        (
            t.number,
            t.params,
            t.values,
            t.state.name,
            t.user_attrs.get("generation"),
            t.system_attrs.get("constraints"),
        )
        for t in study.trials
    ]


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="pvfit_resume_test_")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        optuna.logging.set_verbosity(optuna.logging.ERROR)

    def run_batch(self, folder, func=objective, count=24, **kwargs):
        study = open_study(folder)
        CheckpointRunner(study, folder).run(
            func,
            SPACE,
            count,
            folder / "trial_budget.json",
            **kwargs,
        )
        return study

    def test_uninterrupted_agrees_with_original_optuna_optimize(self):
        reference = open_study(self.root / "reference")
        reference.optimize(objective, n_trials=24)
        actual = self.run_batch(self.root / "actual")
        self.assertEqual(trace(reference), trace(actual))
        self.assertEqual(
            {t.user_attrs["generation"] for t in actual.trials}, set(range(6))
        )

    def test_all_crash_windows_preserve_parameters_results_and_generations(self):
        expected = trace(self.run_batch(self.root / "reference"))
        for window in (
            "ask",
            "partial_sampling",
            "running",
            "result",
            "commit",
            "database_commit",
            "ready",
        ):
            with self.subTest(window=window):
                self._check_crash_window(window, expected)

    def _check_crash_window(self, window, expected):
        folder = self.root / window
        study = open_study(folder)
        runner = CheckpointRunner(study, folder)
        original_save = CheckpointRunner.save
        original_ask = optuna.Study.ask
        original_sample = optuna.Trial.suggest_float
        original_commit = study._storage.set_trial_state_values
        calls = []

        def save(instance):
            original_save(instance)
            if (
                window in {"result", "commit"}
                and instance.record["phase"] == window
                and instance.record.get("trial_number") == 8
            ) or (
                window == "ready"
                and instance.record["phase"] == "ready"
                and instance.record["next_trial"] == 9
            ):
                raise KeyboardInterrupt("checkpoint crash")

        def ask(instance, *args, **kwargs):
            trial = original_ask(instance, *args, **kwargs)
            if window == "ask" and trial.number == 8:
                raise KeyboardInterrupt("after ask")
            return trial

        def suggest(instance, name, *args, **kwargs):
            value = original_sample(instance, name, *args, **kwargs)
            if window == "partial_sampling" and instance.number == 8 and name == "x":
                raise KeyboardInterrupt("after first parameter")
            return value

        def commit(trial_id, state, values=None):
            result = original_commit(trial_id, state, values)
            if (
                window == "database_commit"
                and study._storage.get_trial(trial_id).number == 8
            ):
                raise KeyboardInterrupt("after database commit")
            return result

        def evaluate(trial):
            calls.append(trial.number)
            if window == "running" and trial.number == 8:
                partial = folder / "trial_8"
                partial.mkdir()
                (partial / "histograms.root").write_text("partial output")
                raise KeyboardInterrupt("in reconstruction")
            return objective(trial)

        with (
            patch.object(CheckpointRunner, "save", save),
            patch.object(optuna.Study, "ask", ask),
            patch.object(optuna.Trial, "suggest_float", suggest),
            patch.object(study._storage, "set_trial_state_values", commit),
            self.assertRaises(KeyboardInterrupt),
        ):
            runner.run(evaluate, SPACE, 24, folder / "trial_budget.json")
        resumed_calls = []

        def resumed_objective(trial):
            resumed_calls.append(trial.number)
            self.assertFalse(
                (folder / f"trial_{trial.number}" / "histograms.root").exists()
            )
            return objective(trial)

        actual = self.run_batch(folder, resumed_objective)
        self.assertEqual(trace(actual), expected)
        if window in ("result", "commit", "database_commit", "ready"):
            self.assertNotIn(8, resumed_calls)
        if window == "running":
            archives = list(
                (folder / "interrupted_trials").glob("trial_8_*/histograms.root")
            )
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0].read_text(), "partial output")

    def test_post_commit_cleanup_retries_without_reconstruction(self):
        folder = self.root / "cleanup"
        study = open_study(folder)
        evaluated = []
        cleaned = []

        def evaluate(trial):
            evaluated.append(trial.number)
            if trial.number == 0:
                raise RuntimeError("failed reconstruction must be retained")
            return objective(trial)

        def interrupted_cleanup(trial):
            self.assertEqual(trial.state, optuna.trial.TrialState.COMPLETE)
            raise KeyboardInterrupt("cleanup interrupted after database commit")

        with self.assertRaises(KeyboardInterrupt):
            CheckpointRunner(study, folder, on_complete=interrupted_cleanup).run(
                evaluate, SPACE, 3, folder / "trial_budget.json"
            )
        self.assertEqual(evaluated, [0, 1])
        self.assertEqual(study.trials[1].state, optuna.trial.TrialState.COMPLETE)
        resumed = open_study(folder)
        CheckpointRunner(
            resumed, folder, on_complete=lambda trial: cleaned.append(trial.number)
        ).run(evaluate, SPACE, 3, folder / "trial_budget.json")
        self.assertEqual(evaluated, [0, 1, 2, 3])
        self.assertEqual(cleaned, [1, 2, 3])
        budget = json.loads((folder / "trial_budget.json").read_text())
        self.assertEqual(budget["n_complete"], 3)
        self.assertEqual(budget["remaining"], 0)

    def test_real_process_exit_resumes_pending_trial(self):
        folder = self.root / "killed"
        code = """
import os, sys
from pathlib import Path
from tests.test_optimization_checkpoint import open_study, objective, SPACE
from pvfit.optimize.checkpoint import CheckpointRunner
folder = Path(sys.argv[1])
study = open_study(folder)
def interrupted(trial):
    if trial.number == 8:
        os._exit(86)
    return objective(trial)
CheckpointRunner(study, folder).run(interrupted, SPACE, 24, folder/'trial_budget.json')
"""
        result = subprocess.run(
            [sys.executable, "-c", code, str(folder)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 86)
        self.assertEqual(
            open_study(folder).trials[-1].state, optuna.trial.TrialState.RUNNING
        )
        actual = self.run_batch(folder)
        expected = self.run_batch(self.root / "reference")
        self.assertEqual(trace(actual), trace(expected))

    def test_failures_do_not_spend_success_budget_and_stop_persistent_errors(self):
        folder = self.root / "failures"

        def occasional_failure(trial):
            if trial.number in (0, 2):
                raise RuntimeError("temporary stage failure")
            return objective(trial)

        study = self.run_batch(folder, occasional_failure, count=8)
        self.assertEqual(len(study.trials), 10)
        budget = json.loads((folder / "trial_budget.json").read_text())
        self.assertEqual(budget["n_complete"], 8)
        self.assertEqual(budget["n_failed_total"], 2)
        self.assertEqual(budget["remaining"], 0)
        self.assertTrue(budget["finished"])

        blocked = self.root / "blocked"
        with self.assertRaisesRegex(RuntimeError, "3 consecutive"):
            self.run_batch(
                blocked,
                lambda trial: (_ for _ in ()).throw(RuntimeError("bad executable")),
                count=8,
            )
        self.assertEqual(len(open_study(blocked).trials), 3)
        resumed = self.run_batch(blocked, count=8)
        self.assertEqual(len(resumed.trials), 11)
        self.assertEqual(
            sum(t.state == optuna.trial.TrialState.COMPLETE for t in resumed.trials), 8
        )

    def test_same_submission_does_not_add_budget_but_finished_local_batch_can(self):
        folder = self.root / "budgets"
        self.run_batch(folder, count=8)
        self.assertEqual(len(self.run_batch(folder, count=200).trials), 8)
        self.assertEqual(
            len(self.run_batch(folder, count=4, renew_finished=True).trials), 12
        )

    def test_local_restart_keeps_unfinished_success_target(self):
        folder = self.root / "local"

        def interrupted(trial):
            if trial.number == 5:
                raise KeyboardInterrupt("local interruption")
            return objective(trial)

        with self.assertRaises(KeyboardInterrupt):
            self.run_batch(folder, interrupted, count=12, renew_finished=True)
        # A different requested count must not silently change a pending batch.
        resumed = self.run_batch(folder, count=200, renew_finished=True)
        self.assertEqual(len(resumed.trials), 12)
        self.assertEqual(
            trace(resumed), trace(self.run_batch(self.root / "reference", count=12))
        )
        extended = self.run_batch(folder, count=4, renew_finished=True)
        self.assertEqual(len(extended.trials), 16)

    def test_missing_or_incompatible_checkpoint_is_rejected(self):
        folder = self.root / "missing"
        self.run_batch(folder, count=4)
        (folder / "optimizer_checkpoint.pkl").unlink()
        with self.assertRaisesRegex(ValueError, "no sampler checkpoint"):
            self.run_batch(folder, count=4)
        folder = self.root / "version"
        self.run_batch(folder, count=4)
        with patch("pvfit.optimize.checkpoint.optuna.__version__", "different"):
            with self.assertRaisesRegex(ValueError, "Optuna version"):
                self.run_batch(folder, count=4)


if __name__ == "__main__":
    unittest.main()
