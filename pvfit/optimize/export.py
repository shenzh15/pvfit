"""Export optimization results to CSV files."""

import csv
from pathlib import Path

import optuna
import pandas as pd

from .analysis import compute_pareto_mask
from .constants import (
    CLAIM_OBJECTIVE_MODE,
    TWO_OBJECTIVE_MODES,
    objective_mode_of_columns,
)
from .constraints import constraint_metadata, rate_value, require_two_objectives


def trial_columns(trials) -> tuple[list[str], list[str]]:
    """Sampled parameter and backend-derived columns, in first-seen order."""
    params = {key: None for t in trials for key in t.params}
    derived = {
        key: None for t in trials for key in t.user_attrs if key.startswith("derived_")
    }
    return list(params), list(derived)


def _trial_to_row(
    t: optuna.trial.FrozenTrial,
    param_cols: list[str],
    derived_cols: list[str],
    objective_mode: str = "efficiency_fake",
) -> dict:
    """Flatten a trial into the export row dict."""
    objective_columns, audit_columns = TWO_OBJECTIVE_MODES[objective_mode]
    row: dict = {
        "trial_number": t.number,
        "state": t.state.name,
    }
    # Objectives (only present for COMPLETE trials)
    if t.values is not None:
        for export_col, val in zip(objective_columns, t.values, strict=True):
            row[export_col] = rate_value(val, export_col)
    else:
        for export_col in objective_columns:
            row[export_col] = ""

    # Audit metrics from user attrs (may be absent for failed trials)
    for export_col in audit_columns:
        row[export_col] = t.user_attrs.get(export_col, "")

    row["max_split_rate_true"] = t.user_attrs.get("max_split_rate_true", "")
    row["max_merge_rate_true"] = t.user_attrs.get("max_merge_rate_true", "")
    row["merge_constraint"] = ""
    row["split_constraint"] = ""
    row["is_feasible"] = ""
    if t.state == optuna.trial.TrialState.COMPLETE:
        row.update(
            constraint_metadata(
                t.user_attrs, require_split=objective_mode != CLAIM_OBJECTIVE_MODE
            )
        )

    # Sampled params
    for col in param_cols:
        row[col] = t.params.get(col, "")
    for col in derived_cols:
        row[col] = t.user_attrs.get(col, "")
    row["trial_output_dir"] = t.user_attrs.get("trial_output_dir", "")
    row["trial_input_root"] = t.user_attrs.get("trial_input_root", "")
    row["generation"] = t.user_attrs.get("generation", "")
    row["param_signature"] = t.user_attrs.get("param_signature", "")
    row["duplicate_of_trial_number"] = t.user_attrs.get("duplicate_of_trial_number", "")
    return row


def export_generation_summary(
    study: optuna.Study, header_rows: list[dict], study_dir: Path
) -> None:
    """Write per-generation completeness/uniqueness diagnostics."""
    population_size = study.user_attrs.get("population_size", "")
    generation_rows = [row for row in header_rows if row["state"] == "COMPLETE"]

    grouped: dict[int, list[dict]] = {}
    for row in generation_rows:
        generation = row["generation"]
        if generation in ("", None):
            continue
        grouped.setdefault(int(generation), []).append(row)

    summary_path = study_dir / "generation_summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "generation",
                "population_size",
                "n_complete_trials",
                "n_unique_param_signatures",
                "is_full_population",
                "is_unique_population",
                "duplicate_trial_numbers",
            ],
        )
        writer.writeheader()

        for generation in sorted(grouped):
            rows = grouped[generation]
            trial_numbers = [int(r["trial_number"]) for r in rows]
            signatures = [r["param_signature"] for r in rows]
            unique_count = len(set(signatures))
            duplicate_numbers = [
                str(trial_num)
                for trial_num, sig in zip(trial_numbers, signatures, strict=True)
                if signatures.count(sig) > 1
            ]
            writer.writerow(
                {
                    "generation": generation,
                    "population_size": population_size,
                    "n_complete_trials": len(rows),
                    "n_unique_param_signatures": unique_count,
                    "is_full_population": (
                        len(rows) == population_size if population_size != "" else ""
                    ),
                    "is_unique_population": len(rows) == unique_count,
                    "duplicate_trial_numbers": ",".join(duplicate_numbers),
                }
            )
    print(f"Generation summary → {summary_path}")


def export_results(study: optuna.Study, study_dir: Path):
    """Export all trials and Pareto front to CSV files."""
    study_dir.mkdir(parents=True, exist_ok=True)
    require_two_objectives(study)
    objectives = study.user_attrs.get("task_configuration", {}).get("objectives")
    objective_mode = (
        "efficiency_fake"
        if objectives is None
        else objective_mode_of_columns(objectives)
    )
    if objective_mode is None:
        raise ValueError(f"Unknown study objectives: {list(objectives)}")
    objective_columns, audit_columns = TWO_OBJECTIVE_MODES[objective_mode]

    all_trials = study.trials
    completed = [t for t in all_trials if t.state == optuna.trial.TrialState.COMPLETE]
    param_cols, derived_cols = trial_columns(all_trials)

    header = (
        ["trial_number", "state"]
        + list(objective_columns)
        + list(audit_columns)
        + [
            "max_split_rate_true",
            "max_merge_rate_true",
            "split_constraint",
            "merge_constraint",
            "is_feasible",
        ]
        + param_cols
        + derived_cols
        + [
            "trial_output_dir",
            "trial_input_root",
            "generation",
            "param_signature",
            "duplicate_of_trial_number",
        ]
    )
    all_rows = [
        _trial_to_row(t, param_cols, derived_cols, objective_mode) for t in all_trials
    ]
    complete_rows = pd.DataFrame(
        [row for row in all_rows if row["state"] == "COMPLETE"], columns=header
    )
    front_ids = set(
        complete_rows.loc[
            compute_pareto_mask(complete_rows, obj_cols=list(objective_columns)),
            "trial_number",
        ]
    )
    pareto = [t for t in completed if t.number in front_ids]

    # all_trials.csv — every trial (all states)
    all_path = study_dir / "all_trials.csv"
    with open(all_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"All trials ({len(all_trials)}, {len(completed)} complete) → {all_path}")

    # Apply feasibility BEFORE dominance, even when re-exporting a loaded study.
    # An infeasible point cannot hide a feasible point it otherwise dominates.
    pareto_path = study_dir / "pareto_front.csv"
    with open(pareto_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for t in pareto:
            writer.writerow(_trial_to_row(t, param_cols, derived_cols, objective_mode))
    print(f"Pareto front ({len(pareto)} trials) → {pareto_path}")

    # Console summary
    print("\n── Pareto Front ──")
    print(f"{'trial':>6}  {'eff':>7}  {'fake':>7}  {'split_true':>10}")
    for t in sorted(pareto, key=lambda t: -(t.values[0] if t.values else 0)):
        e, f_ = t.values
        s = t.user_attrs["split_rate_true_overall"]
        print(f"{t.number:>6}  {e:>7.4f}  {f_:>7.4f}  {s:>10.5f}")

    export_generation_summary(study, all_rows, study_dir)
