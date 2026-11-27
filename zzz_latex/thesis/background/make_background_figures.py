"""Background figures of the thesis, in the thesis colors:
aleatoric_epistemic.pdf (Figure fig:bg:unc:types) and calibration_diagrams.pdf (Figure fig:bg:unc:calibration).

Both figures are illustrative. The first uses a Gaussian process on synthetic data: its posterior variance plays the
knowledge uncertainty, a noise level that grows from left to right plays the data uncertainty. The second uses fixed
illustrative bin values. Run from any folder; the PDFs are written next to this script.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

# thesis palette (Darkcandyapplered of the LaTeX figures and the drawio diagrams, plus neutral greys)
RED = "#A30000"
GREY = "#7F7F7F"
DARK = "#595959"
INK = "#262626"
BAND_DATA = "#E3B3B3"     # data (aleatoric) band
BAND_TOTAL = "#EAEAEA"    # total band
GAP = "#F1D9D9"           # calibration gap

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 11,
    "axes.edgecolor": DARK,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "legend.edgecolor": "#BFBFBF",
    "legend.framealpha": 1.0,
    "pdf.fonttype": 42,
})


# --------------------------------------------------------------------------------------------------------------
# Figure 1: aleatoric and epistemic uncertainty
# --------------------------------------------------------------------------------------------------------------
def true_function(x):
    return 0.42 * np.sin(2 * np.pi * (x - 0.1) / 5.2)


def sigma_data(x):
    """Noise level of the process: low on the left, high on the right."""
    return 0.06 + 0.30 / (1 + np.exp(-(x - 5.2) / 0.6))


def gp_posterior(x_train, y_train, noise_var, x_test, amplitude=0.42, length=0.75):
    def kernel(a, b):
        return amplitude ** 2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / length ** 2)

    prior_mean = y_train.mean()
    k_tt = kernel(x_train, x_train) + np.diag(noise_var)
    k_st = kernel(x_test, x_train)
    alpha = np.linalg.solve(k_tt, y_train - prior_mean)
    mean = prior_mean + k_st @ alpha
    var = amplitude ** 2 - np.einsum("ij,ji->i", k_st, np.linalg.solve(k_tt, k_st.T))
    return mean, np.clip(var, 0, None)


def figure_aleatoric_epistemic():
    rng = np.random.default_rng(7)
    x_left = np.sort(rng.uniform(1.6, 3.2, 22))
    x_right = np.sort(rng.uniform(6.6, 8.6, 30))
    x_train = np.concatenate([x_left, x_right])
    y_train = true_function(x_train) + rng.normal(0, sigma_data(x_train))

    x = np.linspace(0, 10, 500)
    mean, var_knowledge = gp_posterior(x_train, y_train, sigma_data(x_train) ** 2, x)
    s_data = sigma_data(x)
    s_total = np.sqrt(var_knowledge + s_data ** 2)

    fig, ax = plt.subplots(figsize=(10, 5.3))
    ax.fill_between(x, mean - 2 * s_total, mean + 2 * s_total, color=BAND_TOTAL, lw=0,
                    label=r"mean $\pm\,2\,\sigma_{\mathrm{total}}$")
    ax.fill_between(x, mean - 2 * s_data, mean + 2 * s_data, color=BAND_DATA, lw=0,
                    label=r"mean $\pm\,2\,\sigma_{\mathrm{data}}$  (aleatoric)")
    ax.plot(x, true_function(x), color=GREY, lw=2, ls=(0, (5, 3)), label="true function")
    ax.plot(x, mean, color=RED, lw=2.2, label="predicted mean")
    ax.scatter(x_train, y_train, s=26, color=INK, zorder=5, linewidths=0)

    ax.set_xlim(0, 10)
    y_lo, y_hi = (mean - 2 * s_total).min() - 0.45, (mean + 2 * s_total).max() + 0.55
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("input $x$", fontsize=13)
    ax.set_ylabel("target $y$", fontsize=13)

    arrow = dict(arrowstyle="->", color=GREY, lw=1.1)
    text = dict(ha="center", va="bottom", fontsize=11, color=DARK)
    gap_x = 5.0
    gap_top = (mean + 2 * s_total)[np.argmin(np.abs(x - gap_x))]
    ax.annotate("no training data:\nknowledge uncertainty grows\n"
                r"($\sigma_{\mathrm{total}} \gg \sigma_{\mathrm{data}}$)",
                xy=(gap_x, gap_top + 0.02), xytext=(gap_x, y_hi - 0.02), arrowprops=arrow,
                **{**text, "va": "top"})
    left_low = (mean - 2 * s_total)[np.argmin(np.abs(x - 2.3))]
    ax.annotate("dense, low-noise data:\nboth uncertainties small", xy=(2.3, left_low - 0.03),
                xytext=(2.3, y_lo + 0.08), arrowprops=arrow, **text)
    right_low = (mean - 2 * s_data)[np.argmin(np.abs(x - 7.7))]
    ax.annotate("noisier data:\nlarger data uncertainty", xy=(7.7, right_low - 0.03),
                xytext=(7.7, y_lo + 0.08), arrowprops=arrow, **text)

    ax.legend(loc="upper left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "aleatoric_epistemic.pdf", bbox_inches="tight")
    return fig


# --------------------------------------------------------------------------------------------------------------
# Figure 2: calibration diagrams (illustrative bin values)
# --------------------------------------------------------------------------------------------------------------
CONF = np.arange(0.05, 1.0, 0.1)
ACC_BEFORE = np.array([0.015, 0.062, 0.120, 0.180, 0.302, 0.402, 0.508, 0.648, 0.782, 0.928])
ACC_AFTER = np.array([0.050, 0.155, 0.240, 0.348, 0.444, 0.556, 0.650, 0.746, 0.840, 0.946])
RMV = np.array([0.400, 0.556, 0.712, 0.866, 1.022, 1.180, 1.336, 1.490, 1.648])
RMSE_BEFORE = np.array([0.535, 0.738, 0.995, 1.196, 1.292, 1.525, 1.787, 1.988, 2.220])
RMSE_AFTER = np.array([0.405, 0.620, 0.680, 0.860, 1.086, 1.200, 1.356, 1.480, 1.600])


def calibration_panel(ax, x, before, after, after_label, lim, xlabel, ylabel, title, note, gap_label, gap_xy,
                      gap_text):
    ax.fill_between(x, before, x, color=GAP, lw=0, zorder=1)
    ax.plot(lim, lim, color=DARK, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.plot(x, before, color=GREY, lw=2, marker="o", ms=8, mec="white", mew=1.2, zorder=3,
            label="before calibration")
    ax.plot(x, after, color=RED, lw=2, marker="s", ms=7.5, mec="white", mew=1.2, zorder=4, label=after_label)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=12, color=INK)
    ax.text(0.05, 0.95, note, transform=ax.transAxes, ha="left", va="top", fontsize=10.5, style="italic",
            color=DARK)
    ax.annotate(gap_label, xy=gap_xy, xytext=gap_text, fontsize=10.5, color=DARK,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.1))
    ax.legend(loc="lower right", fontsize=10)


def figure_calibration():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.4, 5.0))
    calibration_panel(ax_a, CONF, ACC_BEFORE, ACC_AFTER, "after temperature scaling", (0, 1),
                      r"confidence $\mathrm{conf}(B_q)$", r"accuracy $\mathrm{acc}(B_q)$", "(a) classification",
                      "overconfident\n(conf > acc)", "calibration gap", (0.64, 0.58), (0.10, 0.73))
    ax_a.set_xticks(np.linspace(0, 1, 5))
    ax_a.set_yticks(np.linspace(0, 1, 5))
    calibration_panel(ax_b, RMV, RMSE_BEFORE, RMSE_AFTER, r"after $\sigma$-scaling", (0.2, 2.35),
                      r"root mean predicted variance $\mathrm{RMV}(q)$", r"empirical error $\mathrm{RMSE}(q)$",
                      r"(b) regression, per $\sigma$-bin",
                      "overconfident: predicted $\\sigma$ too small\n(RMSE > RMV)", "bin gap", (1.18, 1.34),
                      (1.42, 0.94))
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "calibration_diagrams.pdf", bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import sys

    preview = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    for name, make in (("aleatoric_epistemic", figure_aleatoric_epistemic), ("calibration_diagrams", figure_calibration)):
        fig = make()
        if preview is not None:
            fig.savefig(preview / f"{name}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    print("written:", OUT / "aleatoric_epistemic.pdf", OUT / "calibration_diagrams.pdf")
