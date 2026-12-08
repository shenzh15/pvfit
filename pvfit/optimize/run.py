"""Run or export an NSGA-II study; the ``pvfit optimize`` command."""

import fcntl
from contextlib import contextmanager
from pathlib import Path

import optuna

from ..config_loader import AnalysisConfig, load_config
from .backends import get_backend
from .checkpoint import CheckpointRunner
from .config import (
    check_study_configuration,
    implementation_fingerprint,
    input_fingerprint,
    load_optimization_settings,
)
from .constants import DIRECTIONS, TWO_OBJECTIVE_MODES
from .constraints import require_two_objectives, trial_constraints
from .export import export_results
from .trial import (
    backend_analysis_config,
    get_study_dir,
    make_objective,
    resolve_trial_input_root,
)


def run_optimization(config_path, overrides):
    """Load settings, then run ``n_trials`` more trials or just export the study."""
    settings = load_optimization_settings(config_path, overrides)
    study_dir = get_study_dir(settings["study_name"], settings["output_dir"])
    if overrides.get("export_only"):
        return _run_study(settings, overrides)
    with study_lock(study_dir):
        return _run_study(settings, overrides)


@contextmanager
def study_lock(study_dir):
    """One writer per study, including local processes and Condor restarts."""
    study_dir.mkdir(parents=True, exist_ok=True)
    with (study_dir / "optimization.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another optimizer is running for {study_dir}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _run_study(settings, overrides):
    study_name = settings["study_name"]
    study_dir = get_study_dir(study_name, settings["output_dir"])
    db_path = study_dir / "optuna_study.db"
    storage = f"sqlite:///{db_path}"
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if overrides.get("export_only"):
        if not db_path.is_file():
            raise FileNotFoundError(f"Study database does not exist: {db_path}")
        export_results(
            optuna.load_study(study_name=study_name, storage=storage), study_dir
        )
        return

    backend = get_backend(settings["backend"])
    base_cfg = load_config(settings["reconstruction_config"])
    analysis_cfg = backend_analysis_config(
        load_config(settings["analysis_config"]), backend
    )
    if "analysis" not in analysis_cfg:
        raise ValueError("Analysis configuration requires an 'analysis' mapping")
    backend.validate_config(base_cfg)
    AnalysisConfig.from_mapping(analysis_cfg)
    root = Path.cwd()
    trial_input_root = resolve_trial_input_root(
        backend.input_pattern(base_cfg),
        use_first_input_file=not settings["all_input_files"],
        root=root,
    )
    study_dir.mkdir(parents=True, exist_ok=True)
    columns = TWO_OBJECTIVE_MODES[settings["objective"]][0]
    sampler = optuna.samplers.NSGAIISampler(
        seed=settings["sampler_seed"],
        population_size=settings["population_size"],
        # A claim study may have no cap; then every trial is feasible.
        constraints_func=trial_constraints if settings["constraints"] else None,
    )
    study = optuna.create_study(
        study_name=study_name,
        sampler=sampler,
        directions=DIRECTIONS,
        storage=storage,
        load_if_exists=True,
    )
    require_two_objectives(study)
    for key in ("population_size", "sampler_seed"):
        existing = study.user_attrs.get(key)
        if existing is not None and existing != settings[key]:
            raise ValueError(
                f"Study '{study_name}' uses {key}={existing}, but requested {settings[key]}"
            )
        study.set_user_attr(key, settings[key])
    runtime_identity = backend.fingerprint(base_cfg, root)
    check_study_configuration(
        study,
        {
            "backend": backend.name,
            "objectives": dict(zip(columns, DIRECTIONS, strict=True)),
            "constraints": settings["constraints"],
            **(
                {"backend_implementation": runtime_identity} if runtime_identity else {}
            ),
            "reconstruction": base_cfg,
            "analysis": analysis_cfg,
            "input_root": trial_input_root,
            "inputs": input_fingerprint(trial_input_root, root),
            "implementation": implementation_fingerprint(),
            "working_directory": str(root),
            "search_space": settings["search_space"],
        },
    )

    objective = make_objective(
        backend,
        base_cfg,
        settings["trial_workers"],
        trial_input_root,
        study_dir,
        root,
        analysis_cfg=analysis_cfg,
        search_space=settings["search_space"],
        metric_workers=settings["metric_workers"],
        objective_mode=settings["objective"],
        **settings["constraints"],
    )
    if backend.name in {"allen", "allen_spatial"}:
        # Allen already requires n_jobs=1. Persist its sampler and in-flight
        # trial, and budget successful evaluations rather than failed attempts.
        runner = CheckpointRunner(
            study,
            study_dir,
            on_complete=lambda trial: backend.cleanup_completed(
                study_dir / f"trial_{trial.number}", trial
            ),
        )
        submission = overrides.get("_submission_dir")
        budget_dir = Path(submission) if submission else study_dir
        print(
            f"Study '{study_name}': {study_dir}; success budget {settings['n_trials']}"
        )
        try:
            runner.run(
                objective,
                settings["search_space"],
                settings["n_trials"],
                budget_dir / "trial_budget.json",
                renew_finished=not submission,
                max_consecutive_failures=settings["max_consecutive_failures"],
            )
        finally:
            # Completed results remain reviewable even after a graceful stop.
            export_results(study, study_dir)
    else:
        # Concurrent PVFit trials keep their existing scheduling semantics.
        study.optimize(
            objective,
            n_trials=settings["n_trials"],
            n_jobs=settings["n_jobs"],
            catch=(
                RuntimeError,
                FileNotFoundError,
                KeyError,
                ValueError,
                StopIteration,
            ),
        )
        export_results(study, study_dir)
