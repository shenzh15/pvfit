"""Trial sampling, execution, metric parsing, and metadata.

A trial hands the sampled parameters to a backend (see :mod:`.backends`),
which writes the reconstruction configuration and scores its final vertices.
PVFit reads HDF5; Allen reads ROOT directly. Both use the same track-overlap
counts and return ``objectives.json`` for the two objectives and configured rate constraints.
"""

import copy
import glob
import json
import re
import traceback
from pathlib import Path

import optuna

from ..config_loader import AnalysisConfig
from .constants import (
    CLAIM_OBJECTIVE_MODE,
    DEFAULT_MAX_SPLIT_RATE_TRUE,
    TWO_OBJECTIVE_MODES,
)
from .constraints import constraint_metadata, rate_value


def resolve_trial_input_root(
    input_pattern: str, use_first_input_file: bool, root: Path
) -> str:
    """Resolve the backend input pattern (PVFit ROOT or Allen MDF) for trials.

    By default we use the first matching input file for faster exploratory scans.
    Pass --all-input-files to keep the full baseline pattern.
    """
    if not use_first_input_file:
        return input_pattern

    matches = sorted(glob.glob(str(root / input_pattern)))
    if not matches:
        raise FileNotFoundError(f"No input files matched pattern: {input_pattern}")

    first_match = Path(matches[0]).resolve()
    try:
        return str(first_match.relative_to(root))
    except ValueError:
        return str(first_match)


def sanitize_study_name(study_name: str) -> str:
    """Convert study_name into a filesystem-safe directory name."""
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", study_name).strip("._")
    return sanitized or "study"


def get_study_dir(study_name: str, optuna_root: Path) -> Path:
    return optuna_root / sanitize_study_name(study_name)


def write_failure_metadata(
    trial_dir: Path,
    trial_number: int,
    stage: str,
    exc: Exception,
    sampled: dict,
    derived: dict,
):
    """Persist structured failure details for a failed trial."""
    failure = {
        "trial_number": trial_number,
        "stage": stage,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "sampled_params": sampled,
        **derived,
        "trial_output_dir": str(trial_dir),
        "traceback": traceback.format_exc(),
    }
    (trial_dir / "failure.json").write_text(json.dumps(failure, indent=2))


def param_signature(params: dict) -> str:
    """Create a stable signature for exact-parameter duplicate detection."""
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def generation_attr_key(study: optuna.Study) -> str:
    return f"{study.sampler.__class__.__name__}:generation"


def get_live_trial_generation(trial: optuna.Trial) -> int | None:
    frozen = trial.study._storage.get_trial(trial._trial_id)
    return frozen.system_attrs.get(generation_attr_key(trial.study))


def find_duplicate_completed_trial(
    study: optuna.Study,
    sampled: dict,
) -> optuna.trial.FrozenTrial | None:
    """Return a completed trial with identical params, if any."""
    target_sig = param_signature(sampled)
    for frozen in study.get_trials(
        deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
    ):
        if param_signature(frozen.params) == target_sig:
            return frozen
    return None


def persist_metrics(
    trial_dir: Path,
    *,
    trial_number: int,
    sampled: dict,
    derived: dict,
    obj_values: dict[str, float],
    audit_values: dict[str, float],
    input_root: str,
    generation: int | None,
    param_sig: str,
    reused_from_trial: int | None,
    max_split_rate_true: float | None,
    max_merge_rate_true: float | None = None,
):
    caps = {}
    if max_split_rate_true is not None:
        caps["max_split_rate_true"] = max_split_rate_true
    if max_merge_rate_true is not None:
        caps["max_merge_rate_true"] = max_merge_rate_true
    metrics = {
        "trial_number": trial_number,
        "sampled_params": sampled,
        **derived,
        "objectives": obj_values,
        "audit_metrics": audit_values,
        **caps,
        **constraint_metadata(
            {**audit_values, **caps}, require_split="max_split_rate_true" in caps
        ),
        "trial_output_dir": str(trial_dir),
        "trial_input_root": input_root,
        "generation": generation,
        "param_signature": param_sig,
        "reused_from_trial": reused_from_trial,
    }
    (trial_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


def write_reuse_artifacts(
    trial_dir: Path, duplicate_trial: optuna.trial.FrozenTrial
) -> None:
    """Leave breadcrumbs when a trial reuses an already-computed result."""
    (trial_dir / "stdout.log").write_text(
        f"Reused results from completed trial {duplicate_trial.number}.\n"
    )
    (trial_dir / "stderr.log").write_text("")
    (trial_dir / "exit_code.txt").write_text("reused")


# ── Parameter sampling ───────────────────────────────────────────────────────
def sample_params(trial: optuna.Trial, search_space: dict) -> dict:
    sampled = {}
    for name, spec in search_space.items():
        suggest = trial.suggest_int if spec["type"] == "int" else trial.suggest_float
        kwargs = {key: value for key, value in spec.items() if key != "type"}
        sampled[name] = suggest(name, **kwargs)
    return sampled


def backend_analysis_config(analysis_cfg, backend):
    """Share evaluation cuts while letting the backend name its own outputs."""
    result = copy.deepcopy(analysis_cfg)
    if backend.analysis_method_name is not None:
        result.setdefault("analysis", {})["method_name"] = backend.analysis_method_name
    return result


def read_rates(metrics_path: Path) -> dict:
    """The overall rates ``pvfit.optimize.metrics`` wrote for a finished trial."""
    if not metrics_path.exists():
        raise RuntimeError(f"missing objective output {metrics_path}")
    return json.loads(metrics_path.read_text())["rates"]


# Distinguishes an omitted split cap (mode default) from an explicit None.
_UNSET = object()


# ── Objective function factory ───────────────────────────────────────────────
def make_objective(
    backend,
    base_cfg: dict,
    trial_workers: int,
    input_root: str,
    study_dir: Path,
    root: Path,
    *,
    analysis_cfg: dict,
    search_space: dict,
    metric_workers: int = 1,
    max_split_rate_true: float | None | object = _UNSET,
    max_merge_rate_true: float | None = None,
    objective_mode: str = "efficiency_fake",
):
    if objective_mode not in TWO_OBJECTIVE_MODES:
        raise ValueError(f"Unknown objective mode: {objective_mode}")
    objective_columns, audit_columns = TWO_OBJECTIVE_MODES[objective_mode]
    claim = objective_mode == CLAIM_OBJECTIVE_MODE
    analysis_cfg = backend_analysis_config(analysis_cfg, backend)
    thresholds = AnalysisConfig.from_mapping(analysis_cfg)
    # The claim objective asks the scorer for its extra counters; its caps are
    # all optional, while efficiency_fake always keeps a split cap.
    score_arguments = (
        ("--claim-min-shared-tracks", thresholds.claim_min_shared_tracks)
        if claim
        else ()
    )
    if max_split_rate_true is _UNSET:
        max_split_rate_true = None if claim else DEFAULT_MAX_SPLIT_RATE_TRUE
    if max_split_rate_true is None and not claim:
        raise ValueError("efficiency_fake requires max_split_rate_true")
    if max_split_rate_true is not None:
        max_split_rate_true = rate_value(max_split_rate_true, "max_split_rate_true")
    require_split = max_split_rate_true is not None
    if max_merge_rate_true is not None:
        max_merge_rate_true = rate_value(max_merge_rate_true, "max_merge_rate_true")

    def objective(trial: optuna.Trial) -> tuple[float, float]:
        sampled = sample_params(trial, search_space)
        trial_dir = study_dir / f"trial_{trial.number}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        for name in ("stdout.log", "stderr.log"):
            (trial_dir / name).write_text("")
        derived = {}
        try:
            config_path = backend.write_config(
                base_cfg, sampled, trial_dir, trial_workers, input_root
            )
            derived = backend.derived(sampled, base_cfg)
        except (RuntimeError, OSError, KeyError, ValueError) as exc:
            write_failure_metadata(
                trial_dir, trial.number, "configuration", exc, sampled, derived
            )
            raise
        generation = get_live_trial_generation(trial)
        param_sig = param_signature(sampled)
        for key, value in derived.items():
            trial.set_user_attr(key, value)
        trial.set_user_attr("trial_output_dir", str(trial_dir))
        trial.set_user_attr("trial_input_root", input_root)
        trial.set_user_attr("generation", generation)
        trial.set_user_attr("param_signature", param_sig)
        if claim:
            trial.set_user_attr("objective_mode", objective_mode)
        if max_split_rate_true is not None:
            trial.set_user_attr("max_split_rate_true", max_split_rate_true)
        if max_merge_rate_true is not None:
            trial.set_user_attr("max_merge_rate_true", max_merge_rate_true)

        try:
            duplicate_trial = find_duplicate_completed_trial(trial.study, sampled)
            if duplicate_trial is not None:
                trial.set_user_attr("duplicate_of_trial_number", duplicate_trial.number)

                if duplicate_trial.user_attrs.get("objective_mode") != (
                    objective_mode if claim else None
                ):
                    raise ValueError("Cannot reuse a trial with a different objective")
                obj_values = dict(
                    zip(objective_columns, duplicate_trial.values, strict=True)
                )
                audit_values = {
                    name: rate_value(duplicate_trial.user_attrs.get(name), name)
                    for name in audit_columns
                }
                if (
                    duplicate_trial.user_attrs.get("max_split_rate_true")
                    != max_split_rate_true
                    or duplicate_trial.user_attrs.get("max_merge_rate_true")
                    != max_merge_rate_true
                ):
                    raise ValueError(
                        "Reused trial has different rate caps; use a new study name"
                    )
                obj_values = {
                    name: rate_value(value, name) for name, value in obj_values.items()
                }
                for key, value in audit_values.items():
                    trial.set_user_attr(key, value)
                for key, value in constraint_metadata(
                    trial.user_attrs, require_split=require_split
                ).items():
                    trial.set_user_attr(key, value)

                write_reuse_artifacts(trial_dir, duplicate_trial)
                persist_metrics(
                    trial_dir,
                    trial_number=trial.number,
                    sampled=sampled,
                    derived=derived,
                    obj_values=obj_values,
                    audit_values=audit_values,
                    input_root=input_root,
                    generation=generation,
                    param_sig=param_sig,
                    reused_from_trial=duplicate_trial.number,
                    max_split_rate_true=max_split_rate_true,
                    max_merge_rate_true=max_merge_rate_true,
                )

                print(
                    f"[Trial {trial.number}] reused Trial {duplicate_trial.number} "
                    f"(generation={generation})"
                )
                return tuple(duplicate_trial.values)

            # Allen reads its final ROOT vertices directly; PVFit reads HDF5.
            data_path = backend.reconstruct(config_path, trial_dir, root)
            metrics_path = backend.score(
                data_path,
                config_path,
                trial_dir,
                root,
                thresholds,
                metric_workers,
                # efficiency_fake keeps the original call; claim adds its counters
                **({"extra_arguments": score_arguments} if score_arguments else {}),
            )

            raw_rates = read_rates(metrics_path)
            rates = {
                name: rate_value(raw_rates[name], name)
                for name in (*objective_columns, *audit_columns)
            }
            obj_values = {name: rates[name] for name in objective_columns}
            audit_values = {name: rates[name] for name in audit_columns}

            # Store audit metrics as user attrs so they survive to export
            for k, v in audit_values.items():
                trial.set_user_attr(k, v)
            for key, value in constraint_metadata(
                trial.user_attrs, require_split=require_split
            ).items():
                trial.set_user_attr(key, value)

            persist_metrics(
                trial_dir,
                trial_number=trial.number,
                sampled=sampled,
                derived=derived,
                obj_values=obj_values,
                audit_values=audit_values,
                input_root=input_root,
                generation=generation,
                param_sig=param_sig,
                reused_from_trial=None,
                max_split_rate_true=max_split_rate_true,
                max_merge_rate_true=max_merge_rate_true,
            )

            eff, fake = (obj_values[name] for name in objective_columns)
            split = audit_values["split_rate_true_overall"]

            derived_text = "".join(
                f"  {key.removeprefix('derived_')}={value:.4f}"
                for key, value in derived.items()
            )
            print(
                f"[Trial {trial.number}] "
                f"eff={eff:.4f}  fake={fake:.4f}  "
                f"split_true={split:.4f} (cap={max_split_rate_true}, "
                f"merge_true={audit_values['merge_rate_true_overall']:.4f}, "
                f"merge_cap={max_merge_rate_true}, "
                f"feasible={trial.user_attrs['is_feasible']}){derived_text}"
            )
            return eff, fake
        except (
            RuntimeError,
            FileNotFoundError,
            KeyError,
            ValueError,
            StopIteration,
        ) as exc:
            write_failure_metadata(
                trial_dir=trial_dir,
                trial_number=trial.number,
                stage="objective",
                exc=exc,
                sampled=sampled,
                derived=derived,
            )
            print(f"[Trial {trial.number}] FAILED: {exc}")
            raise

    return objective
