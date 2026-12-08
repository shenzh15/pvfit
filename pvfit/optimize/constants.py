"""Shared constants of the optimizer: the overall rates it optimizes and audits.

The names are the rate keys of :mod:`pvfit.optimize.metrics`, which match the
overall analysis CSVs of ``pvfit analyze``.
"""

# ── Objectives, in the order a trial returns them ───────────────────────────
OBJECTIVE_COLUMNS = (
    "efficiency_true_overall",
    "fake_rate_rec_overall",
)
OBJ_LABELS = [
    "Efficiency (true)",
    "Fake rate (rec)",
]
OBJ_DIRS = ["max", "min"]
DIRECTIONS = ["maximize", "minimize"]
DEFAULT_MAX_SPLIT_RATE_TRUE = 0.005

# ── Audit (companion) metrics — recorded with every trial, not optimized ────
AUDIT_COLUMNS = (
    "merge_rate_true_overall",
    "merge_rate_rec_overall",
    "split_rate_true_overall",
    "split_rate_rec_overall",
)

# Used by pvfit/optimize/analysis.py and the notebooks
OBJ_COLS = list(OBJECTIVE_COLUMNS)

# ── Objective modes with two objectives (maximize efficiency, minimize fake) ─
# claim_efficiency_fake optimizes the one-to-one claim rates of the claim_track
# analysis and records the recall/purity efficiency and fake rate as audits.
CLAIM_OBJECTIVE_MODE = "claim_efficiency_fake"
CLAIM_OBJECTIVE_COLUMNS = (
    "efficiency_claim_true_overall",
    "fake_rate_claim_rec_overall",
)
TWO_OBJECTIVE_MODES = {
    "efficiency_fake": (OBJECTIVE_COLUMNS, AUDIT_COLUMNS),
    CLAIM_OBJECTIVE_MODE: (
        CLAIM_OBJECTIVE_COLUMNS,
        (*OBJECTIVE_COLUMNS, *AUDIT_COLUMNS),
    ),
}


def objective_mode_of_columns(columns):
    """The two-objective mode whose objectives are ``columns``, else None."""
    for mode, (objectives, _) in TWO_OBJECTIVE_MODES.items():
        if tuple(columns) == objectives:
            return mode
    return None
