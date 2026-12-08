"""Per-true split and optional merge caps, shared by sampling, reuse and export."""

import math

from .constants import CLAIM_OBJECTIVE_MODE, DIRECTIONS


def rate_value(value, name):
    """Reject undefined or corrupt rates rather than treating them as feasible."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite rate between 0 and 1")
    return float(value)


def constraint_metadata(attrs, *, require_split=True):
    """Signed rate excesses and joint feasibility for the saved study caps.

    The split cap is required unless ``require_split`` is false, as for the
    claim objective, whose caps are all optional. Omitting the merge cap keeps
    split-only studies readable; an explicitly present cap must be a valid
    finite rate. Without any cap a trial is feasible.
    """
    result = {}
    if require_split or attrs.get("max_split_rate_true") is not None:
        split = rate_value(
            attrs.get("split_rate_true_overall"), "split_rate_true_overall"
        )
        limit = rate_value(attrs.get("max_split_rate_true"), "max_split_rate_true")
        result["split_constraint"] = split - limit
    if "max_merge_rate_true" in attrs:
        merge = rate_value(
            attrs.get("merge_rate_true_overall"), "merge_rate_true_overall"
        )
        cap = rate_value(attrs["max_merge_rate_true"], "max_merge_rate_true")
        result["merge_constraint"] = merge - cap
    result["is_feasible"] = all(value <= 0 for value in result.values())
    return result


def trial_constraints(trial):
    """Optuna requires every signed excess to be <= 0 for a feasible trial."""
    result = constraint_metadata(
        trial.user_attrs,
        require_split=trial.user_attrs.get("objective_mode") != CLAIM_OBJECTIVE_MODE,
    )
    return tuple(
        result[key] for key in ("split_constraint", "merge_constraint") if key in result
    )


def require_two_objectives(study):
    if [direction.name.lower() for direction in study.directions] != DIRECTIONS:
        raise ValueError(
            "This optimizer requires two objectives (maximize efficiency, minimize "
            "fake). Use a new study name; export old studies with their original version."
        )
