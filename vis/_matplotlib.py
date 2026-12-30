"""The one plot style of the vis/ scripts: save/show handling, colours and labels.

Every vis script gets its figures through `import_pyplot`, which also applies
the shared look (`STYLE`), and finishes them with `finalize_figure`. Every
quantity has one colour and one label, defined here and nowhere else, so z+
is the same red with the same symbol in every plot:

    COLORS[name], LABELS[name]     name = z_plus, z_minus, du_par, db_par, drho,
                                   total, compressive, the reservoirs w_* and
                                   the budget terms (buoyancy, dissipation, ...)
    ZERO_LINE, REFERENCE_LINE,     the line at zero, a reference value, and the
    WINDOW_BAND                    shaded averaging window

Conventions shared by all scripts (see vis/plot_kpar0_energy.py):

    - the run directory is the positional argument (any file inside it also works)
    - the figure is saved to RUN_DIRECTORY/<script name without plot_>.png
      unless --output is given; --show also displays it (e.g. in Spyder)
    - the time axis is labelled "time"; time windows are --tmin / --tmax, and the
      help text of each script says what they default to
    - `parser.error` reports a bad command-line value; `raise SystemExit(message)`
      reports missing or unusable run data
    - the figure title is `run_name(run_dir) + ": what is plotted"`
    - `--thesis` makes a figure for LaTeX (`add_thesis_args`): larger fonts, no
      figure title (it is printed instead, for the caption) and a vector .pdf next
      to the .png. `--title` / `--no-title` set the title on its own

Without `--show`, scripts use the noninteractive `Agg` backend so they work as
batch plot writers. With `--show`, the active backend is kept, so the same
script works from Spyder, IPython or a normal command line.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.ticker import FuncFormatter, LogFormatter


_INTERACTIVE_BACKENDS = ("QtAgg", "TkAgg", "MacOSX")

# The shared look. Sizes are chosen for figures of roughly 5-6 inches per panel.
STYLE = {
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "figure.titlesize": 12,
    "legend.fontsize": 9,
    "legend.title_fontsize": 9,
    "legend.framealpha": 0.85,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.6,
    "figure.constrained_layout.use": True,
    "savefig.dpi": 160,
    "image.cmap": "viridis",
}

# Changes to STYLE for --thesis. Fonts are 1.3 times larger, because LaTeX shrinks a wide
# figure to the text width. pdf.fonttype 42 embeds real fonts, so PDF text stays selectable.
THESIS_STYLE = {
    **{name: 1.3 * size for name, size in STYLE.items() if name.endswith(("size", "fontsize"))},
    "lines.linewidth": 2.0,
    "pdf.fonttype": 42,
}

# Set by import_pyplot and read by finalize_figure, so that a script states its options once.
_options = {"thesis": False, "title": True}

# One colour per quantity. Fields and the reservoirs holding their energy share
# a colour: z+ and W+ are red, z- and W- cyan, du_par and W_par^u green,
# db_par and W_par^B orange, drho and W_s blue.
COLORS = {
    "total": "black",
    "z_plus": "tab:red",
    "z_minus": "tab:cyan",
    "du_par": "tab:green",
    "db_par": "tab:orange",
    "drho": "tab:blue",
    "compressive": "tab:blue",
    "w_plus": "tab:red",
    "w_minus": "tab:cyan",
    "w_par_u": "tab:green",
    "w_par_b": "tab:orange",
    "w_p": "tab:brown",
    "w_s": "tab:blue",
    # Budget terms (each drawn inside one reservoir's panel).
    "buoyancy": "tab:purple",
    "drive_KB": "tab:olive",
    "drive_KBKp": "tab:brown",
    "drive_Ks": "tab:olive",
    "exchange_lin": "tab:blue",
    "exchange_nl": "tab:cyan",
    "transport": "black",
    "dissipation": "tab:red",
    "dissipation_perp": "tab:red",
    "dissipation_par": "tab:blue",
    "forcing": "tab:green",
    "projection": "tab:gray",
    "stratification": "tab:purple",
    "acr_g": "tab:purple",
    "acr_B": "tab:olive",
    "acr_th": "tab:brown",
    # Heating channels made of several budget terms (vis/plot_net_heating.py, plot_dcf_ccr_acr.py).
    "pressure_work": "tab:green",
    "dcf_acr": "tab:orange",
    # Sign of a budget term: energy added, energy removed.
    "gain": "tab:green",
    "loss": "tab:red",
    # Measured value against a closure estimate.
    "measured": "black",
    "predicted": "tab:purple",
}

# Lines and shading that mean the same thing in every plot, used as e.g.
# ax.axhline(0.0, **ZERO_LINE). A reference line marks a value to compare with,
# such as chi_A = 1; the window band shades the times that were averaged over.
ZERO_LINE = {"color": "black", "lw": 0.6}
REFERENCE_LINE = {"color": "0.5", "ls": ":", "lw": 1.0}
WINDOW_BAND = {"color": "0.92", "zorder": 0}

# One label per quantity, as matplotlib mathtext.
LABELS = {
    "total": "total",
    "z_plus": r"$z^+$",
    "z_minus": r"$z^-$",
    "du_par": r"$\delta u_\parallel$",
    "db_par": r"$\delta B_\parallel$",
    "drho": r"$\delta\rho$",
    "compressive": r"compressive ($\delta u_\parallel$, $\delta B_\parallel$, $\delta\rho$)",
    "w_plus": r"$W^+$",
    "w_minus": r"$W^-$",
    "w_par_u": r"$W_\parallel^u$",
    "w_par_b": r"$W_\parallel^B$",
    "w_p": r"$W^p$",
    "w_s": r"$W_s$",
    "buoyancy": "buoyancy",
    "drive_KB": r"$\mathcal{K} B$ drive",
    "drive_KBKp": r"$\mathcal{K} B,\ \mathcal{K} p$ drive",
    "drive_Ks": r"$\mathcal{K} s$ drive",
    "exchange_lin": r"linear exchange ($\partial_z$)",
    "exchange_nl": r"nonlinear exchange ($\delta B_\perp\cdot\nabla$)",
    "transport": r"transport $\mp v_A\partial_z W$",
    "dissipation": "dissipation",
    "dissipation_perp": r"$k_\perp$ dissipation ($\nu_\perp k_\perp^{2n_\perp}$)",
    "dissipation_par": r"$k_\parallel$ dissipation ($\nu_\parallel k_\parallel^{2n_\parallel}$)",
    "forcing": "forcing",
    "projection": "projection",
    "stratification": "stratification",
    "acr_g": r"ACR, gravity ($g V_{\rho,x}$)",
    "acr_B": r"ACR, magnetic ($-v_A^2 \mathcal{K}_{B0} V_{\psi,x}$)",
    "acr_th": "ACR, thermal",
    # Fluxes across the background gradient.
    "pressure_work": r"pressure work ($-\tilde V_\psi\cdot\nabla p$)",
    "V_rho_x": r"$V_{\rho,x} = \langle(\delta\rho/\rho_0)\,\delta u_x\rangle$",
    "V_psi_x_db_par": r"$\langle(\delta B_\parallel/B_0)\,\delta u_x\rangle$, part of $V_{\psi,x}$",
    "V_psi_x_du_par": r"$-\langle(\delta u_\parallel/v_A)\,\delta B_x/B_0\rangle$, part of $V_{\psi,x}$",
}


def run_name(run_dir) -> str:
    """Short name of a run for figure titles: `parent/run`."""
    run_dir = Path(run_dir)
    return f"{run_dir.parent.name}/{run_dir.name}"


def add_thesis_args(parser) -> None:
    """Add the shared --thesis and --title/--no-title options to a vis/ script's ArgumentParser."""
    parser.add_argument("--thesis", action="store_true",
                        help="Figure for LaTeX: larger fonts, no figure title or run labels, and a .pdf next to the image.")
    parser.add_argument("--title", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep or drop the figure title (default: keep, but drop with --thesis).")


def import_pyplot(*, show: bool, thesis: bool = False, title: bool | None = None) -> Any:
    """Import pyplot with the shared style, after choosing a backend.

    Without `--show`, force the noninteractive `Agg` backend. With `--show`,
    keep the active backend; if pyplot is already on `Agg`, make a best-effort
    switch to a common interactive backend so repeated Spyder runs can still
    display figures. `thesis` and `title` are the options of `add_thesis_args`;
    they hold until the next call.
    """

    if not show:
        matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    if show and "agg" in matplotlib.get_backend().lower():
        for backend_name in _INTERACTIVE_BACKENDS:
            try:
                plt.switch_backend(backend_name)
                break
            except Exception:
                continue

    _options.update(thesis=thesis, title=not thesis if title is None else title)
    # Start from STYLE every time: rcParams survive between calls in Spyder.
    plt.rcParams.update({"pdf.fonttype": matplotlib.rcParamsDefault["pdf.fonttype"], **STYLE,
                         **(THESIS_STYLE if thesis else {})})
    return plt


def _labelled_mantissas(low: float, high: float) -> tuple[int, ...]:
    """Which of 1..9 (times powers of ten) to label on a log axis from `low` to `high`: about 3 labels."""
    powers = 10.0 ** np.arange(np.floor(np.log10(low)), np.floor(np.log10(high)) + 1)
    for mantissas in ((1, 3), (1, 2, 5), (1, 2, 3, 5), (1, 2, 3, 4, 6, 8)):
        ticks = np.outer(powers, mantissas)
        if np.count_nonzero((ticks >= low) & (ticks <= high)) >= 3:
            return mantissas
    return tuple(range(1, 10))


def clean_log_ticks(ax: Any) -> None:
    """Replace colliding labels such as 2x10^0 3x10^0 4x10^0 by a few short ones (2, 5) on log axes.

    Matplotlib labels the minor ticks only when an axis holds fewer than two
    powers of ten. Dropping them all would then leave at most one number on the
    axis, so a few are kept. Axes with two or more powers of ten, and axes whose
    labels a script set itself, are left alone.
    """
    for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        low, high = sorted(axis.get_view_interval())
        if scale != "log" or low <= 0.0 or not isinstance(axis.get_minor_formatter(), LogFormatter):
            continue
        if np.floor(np.log10(high)) - np.ceil(np.log10(low)) >= 1:  # two powers of ten
            continue

        def label(value, _position, axis=axis):
            if value <= 0.0:
                return ""
            exponent = int(np.floor(np.log10(value) + 1e-9))
            mantissa = value / 10.0**exponent
            wanted = _labelled_mantissas(*sorted(axis.get_view_interval()))
            if not np.isclose(mantissa, wanted).any():
                return ""
            if -3 <= exponent <= 3:
                return f"{value:g}"
            return rf"${mantissa:.0f}\times10^{{{exponent}}}$"

        axis.set_major_formatter(FuncFormatter(label))
        axis.set_minor_formatter(FuncFormatter(label))


def finalize_figure(fig: Any, *, output_path: Path, show: bool, plt: Any) -> None:
    """Tidy the log ticks, save one figure, optionally show it, and then close it.

    The title is dropped, and a .pdf saved as well, as asked for in `import_pyplot`.
    """

    for ax in fig.axes:
        clean_log_ticks(ax)
    if not _options["title"] and fig.get_suptitle():
        print("Title, for the caption: " + " ".join(fig.get_suptitle().split()))
        fig.suptitle("").set_in_layout(False)  # give its space back to the panels

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = [output_path]
    if _options["thesis"] and output_path.suffix.lower() != ".pdf":
        outputs.append(output_path.with_suffix(".pdf"))
    for path in outputs:
        fig.savefig(path)
        print(f"Saved {path}")
    if show:
        plt.show()
    plt.close(fig)
