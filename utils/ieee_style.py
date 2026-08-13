# utils/ieee_style.py
#
# Shared IEEE-style settings for all visualization scripts in sdn_vanet_7.
# Import this module first in every plotting script.

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Palette (colorblind-safe) ────────────────────────────────────────────────
COLORS = {
    "Static":   "#0072B2",   # blue
    "XGBoost":  "#E69F00",   # orange-yellow
    "DQN":      "#009E73",   # green
    "DDQN":     "#D55E00",   # vermillion
    "CRDDQN":   "#FF7F0E",   # orange (proposed method highlight)
}

# ─── Hatch patterns (B&W-printable) ───────────────────────────────────────────
HATCHES = {
    "Static":   "",
    "XGBoost":  "///",
    "DQN":      "\\\\\\\\",
    "DDQN":     "xxx",
    "CRDDQN":   "...",
}

# ─── Line/marker styles ───────────────────────────────────────────────────────
MARKERS = {
    "Static":   "o",
    "XGBoost":  "s",
    "DQN":      "^",
    "DDQN":     "D",
    "CRDDQN":   "*",
}

LINESTYLES = {
    "Static":   "-",
    "XGBoost":  "--",
    "DQN":      "-.",
    "DDQN":     ":",
    "CRDDQN":   "-",
}

# ─── Display labels ───────────────────────────────────────────────────────────
LABELS = {
    "Static":   "Single-τ",
    "XGBoost":  "XGBoost",
    "DQN":      "DQN",
    "DDQN":     "DDQN",
    "CRDDQN":   "CR-DDQN (Proposed)",
}


# DDQN is deliberately excluded from METHOD_ORDER (2026-07): with the
# best-of-10-seed checkpoints selected via utils/multi_seed.py, DQN, DDQN,
# and CR-DDQN(lambda=1) all converge to a near-identical near-constant
# tau=15 policy, so a DDQN bar next to DQN and CR-DDQN adds visual clutter
# without new information -- and CR-DDQN's own lambda=1 setting already IS
# an apples-to-apples reproduction of DDQN's objective, so the lambda sweep
# (utils/lambda_sweep_plot.py) subsumes DDQN's role as a reference point.
# DDQN's raw results are still collected by main.py and reported separately
# in the multi-seed regret table (results/multiseed_regret.csv), which is
# the more informative place for its seed-to-seed instability story.
METHOD_ORDER = ["Static", "XGBoost", "DQN", "CRDDQN"]

# ─── Figure widths (inches) ───────────────────────────────────────────────────
FIG_W_1COL  = 3.5   # single column
FIG_W_15COL = 5.0   # 1.5 column
FIG_W_2COL  = 7.0   # double column


def apply_ieee_style():
    """Call once at top of each script to apply global rcParams."""
    plt.rcParams.update({
        "font.family":        "serif",
        "font.size":          8,
        "axes.labelsize":     8,
        "axes.titlesize":     8,
        "xtick.labelsize":    7,
        "ytick.labelsize":    7,
        "legend.fontsize":    7,
        "legend.framealpha":  0.9,
        "axes.linewidth":     0.6,
        "grid.linewidth":     0.4,
        "lines.linewidth":    1.2,
        "patch.linewidth":    0.5,
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.02,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "figure.dpi":         100,
    })


def save_fig(fig, path):
    """Save figure at 300 DPI."""
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"  Saved: {path}")