"""Crash-recoverable, single-trial NSGA-II execution for the Allen backend.

The journal stores the sampler and the active trial before sampling, before
reconstruction, and on either side of the Optuna result commit. A restart uses
that same trial ID. Incomplete output directories are archived before rerunning.
The caller must hold the study lock. Checkpoints are trusted local pickle files.
"""

import copy
import json
import os
import pickle
import tempfile
import uuid
from pathlib import Path

import optuna
from optuna.trial import TrialState

from .constraints import rate_value
from .trial import sample_params

EXPECTED_FAILURES = (
    RuntimeError,
    FileNotFoundError,
    KeyError,
    ValueError,
    StopIteration,
)


def atomic_write(path, content):
    """Replace one file durably; a killed writer leaves the previous version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, indent=2) + "\n").encode())


def completed_count(study):
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))


class CheckpointRunner:
    """One journal per study; success budgets are separate for each submission."""

    def __init__(self, study, study_dir, *, on_complete=None):
        self.on_complete = on_complete
        self.study = study
        self.folder = Path(study_dir)
        self.path = self.folder / "optimizer_checkpoint.pkl"
        if self.path.exists():
            try:
                self.record = pickle.loads(self.path.read_bytes())
            except Exception as exc:
                raise ValueError(
                    f"Cannot read optimizer checkpoint: {self.path}"
                ) from exc
            if (
                self.record.get("format_version") != 1
                or self.record.get("optuna_version") != optuna.__version__
                or self.record.get("study_name") != study.study_name
            ):
                raise ValueError(
                    "Checkpoint format, Optuna version or study name changed"
                )
            study.sampler = self.record["sampler"]
        else:
            if study.trials:
                raise ValueError(
                    "Study has trials but no sampler checkpoint; use a new study name"
                )
            self.record = {
                "format_version": 1,
                "optuna_version": optuna.__version__,
                "study_name": study.study_name,
                "phase": "ready",
                "next_trial": 0,
            }
            self.save()

    def save(self):
        self.record["sampler"] = self.study.sampler
        atomic_write(
            self.path, pickle.dumps(self.record, protocol=pickle.HIGHEST_PROTOCOL)
        )

    def _active_trial(self):
        trials = self.study.get_trials(deepcopy=False)
        number = self.record["trial_number"]
        if len(trials) != number + 1:
            raise ValueError("Study trials changed outside the checkpoint runner")
        return trials[number]

    def _start_trial(self):
        """Recover even a kill between Study.ask() and its journal write."""
        trials = self.study.get_trials(deepcopy=False)
        expected = self.record["next_trial"]
        if len(trials) == expected:
            trial = self.study.ask()
        elif (
            len(trials) == expected + 1
            and trials[-1].state == TrialState.RUNNING
            and not trials[-1].params
        ):
            # NSGA-II before_trial does not consume random numbers. No suggest
            # call is made until the 'sampling' checkpoint below is durable.
            trial = optuna.Trial(self.study, trials[-1]._trial_id)
        else:
            raise ValueError("Study trials disagree with its sampler checkpoint")
        self.record.update(phase="sampling", trial_number=trial.number)
        self.save()

    def _sample(self, search_space):
        frozen = self._active_trial()
        if frozen.state != TrialState.RUNNING:
            raise ValueError("Sampling checkpoint requires a RUNNING trial")
        trial = optuna.Trial(self.study, frozen._trial_id)
        previous = dict(frozen.params)
        # On a kill halfway through suggest(), Optuna has stored a prefix of the
        # parameters. Replay ALL suggestions from the saved pre-sampling RNG,
        # not just the missing suffix (which would consume the wrong draws).
        # These Optuna internals are covered by partial-sampling restart tests;
        # a checkpoint also requires the exact same Optuna version on resume.
        trial._cached_frozen_trial = copy.deepcopy(trial._cached_frozen_trial)
        trial._cached_frozen_trial.params.clear()
        trial._cached_frozen_trial.distributions.clear()
        sampled = sample_params(trial, search_space)
        if any(sampled.get(key) != value for key, value in previous.items()):
            raise ValueError("Replayed parameters disagree with the saved trial")
        self.record["phase"] = "running"
        self.save()

    def _finish_result(self):
        """Commit sampler post-processing and the result exactly once.

        Optuna's Study.tell normally calls sampler.after_trial BEFORE committing
        the trial state. We preserve that order, inserting a durable 'commit'
        checkpoint between them to close the kill-after-tell/before-save gap.
        """
        frozen = self._active_trial()
        state = TrialState[self.record["result_state"]]
        values = self.record["values"]
        if self.record["phase"] == "result":
            if frozen.state != TrialState.RUNNING:
                raise ValueError("Uncommitted result requires a RUNNING trial")
            self.study.sampler.after_trial(self.study, frozen, state, values)
            self.record["phase"] = "commit"
            self.save()
        if frozen.state == TrialState.RUNNING:
            self.study._storage.set_trial_state_values(frozen._trial_id, state, values)
        elif frozen.state != state or frozen.values != values:
            raise ValueError("Stored trial result disagrees with checkpoint")
        self.study._thread_local.cached_all_trials = None
        # Keep the durable 'commit' phase until post-commit cleanup succeeds.
        # An interruption retries this idempotent hook without reconstruction.
        if state == TrialState.COMPLETE and self.on_complete is not None:
            self.on_complete(self.study._storage.get_trial(frozen._trial_id))
        self.record.update(phase="ready", next_trial=frozen.number + 1)
        for key in ("trial_number", "result_state", "values"):
            self.record.pop(key, None)
        self.save()

    def _archive_output(self, number):
        path = self.folder / f"trial_{number}"
        if path.exists():
            archive = self.folder / "interrupted_trials"
            archive.mkdir(exist_ok=True)
            destination = archive / f"trial_{number}_{uuid.uuid4().hex[:12]}"
            path.rename(destination)
            print(f"Archived previous attempt → {destination}")

    def run(
        self,
        objective,
        search_space,
        requested,
        budget_path,
        *,
        renew_finished=False,
        max_consecutive_failures=3,
    ):
        """Reach a COMPLETE-trial target; failures do not spend that budget.

        A pending local batch is resumed automatically. Once it finishes, a new
        local invocation requests another batch. A Condor submission keeps its
        original target even if its worker is restarted after successful exit.
        """
        # A result already calculated before interruption needs no reconstruction.
        if self.record["phase"] in {"result", "commit"}:
            self._finish_result()
        budget_path = Path(budget_path)
        budget = json.loads(budget_path.read_text()) if budget_path.exists() else None
        if budget is not None and budget.get("basis") != "complete":
            raise ValueError(
                "Legacy attempt budget cannot be resumed as a success budget"
            )
        if budget is None or (renew_finished and budget["finished"]):
            initial = completed_count(self.study)
            budget = {
                "basis": "complete",
                "initial_complete": initial,
                "target_complete": initial + requested,
                "finished": False,
            }
            write_json(budget_path, budget)
        if completed_count(self.study) < budget["initial_complete"]:
            raise ValueError("Study lost completed trials recorded by this batch")
        failures = 0
        try:
            while completed_count(self.study) < budget["target_complete"]:
                if self.record["phase"] == "ready":
                    self._start_trial()
                if self.record["phase"] == "sampling":
                    self._sample(search_space)
                if self.record["phase"] != "running":
                    raise ValueError("Invalid optimizer checkpoint phase")
                frozen = self._active_trial()
                if frozen.state != TrialState.RUNNING:
                    raise ValueError("Active checkpoint trial is not RUNNING")
                self._archive_output(frozen.number)
                trial = optuna.Trial(self.study, frozen._trial_id)
                try:
                    values = [
                        rate_value(value, "objective") for value in objective(trial)
                    ]
                    if len(values) != len(self.study.directions):
                        raise ValueError("Wrong number of objective values")
                except EXPECTED_FAILURES as exc:
                    print(
                        f"[Trial {trial.number}] failed without spending success budget: {exc}"
                    )
                    self.record.update(phase="result", result_state="FAIL", values=None)
                    failures += 1
                else:
                    self.record.update(
                        phase="result", result_state="COMPLETE", values=values
                    )
                    failures = 0
                # KeyboardInterrupt/SystemExit (including worker SIGTERM) leave
                # 'running' durable: resume the same ID and params from scratch.
                self.save()
                self._finish_result()
                if failures >= max_consecutive_failures:
                    raise RuntimeError(
                        f"Stopped after {failures} consecutive failed trials; "
                        "inspect trial logs before restarting the remaining budget"
                    )
            budget["finished"] = True
        finally:
            budget["n_complete"] = completed_count(self.study)
            budget["remaining"] = max(
                0, budget["target_complete"] - budget["n_complete"]
            )
            budget["n_failed_total"] = len(
                self.study.get_trials(deepcopy=False, states=(TrialState.FAIL,))
            )
            write_json(budget_path, budget)
