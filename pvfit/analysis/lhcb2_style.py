"""The LHCb2 figure style shared by the analysis plots."""

from contextlib import contextmanager

import matplotlib.pyplot as plt
import mplhep as hep

# Compact paper styling on top of LHCb2: thin frames and short inward ticks.
COMPACT_RC = {
    "axes.linewidth": 0.7,
    "font.weight": "normal",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
}


@contextmanager
def lhcb2_style():
    """Apply LHCb2 with the compact frame; restore the previous rcParams on exit."""
    with plt.rc_context():
        hep.style.use(hep.style.LHCb2)
        plt.rcParams.update(COMPACT_RC)
        yield
