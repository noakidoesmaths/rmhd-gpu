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

Without `--show`, scripts use the noninteractive `Agg` backend so they work as
batch plot writers. With `--show`, the active backend is kept, so the same
script works from Spyder, IPython or a normal command line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib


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


def import_pyplot(*, show: bool) -> Any:
    """Import pyplot with the shared style, after choosing a backend.

    Without `--show`, force the noninteractive `Agg` backend. With `--show`,
    keep the active backend; if pyplot is already on `Agg`, make a best-effort
    switch to a common interactive backend so repeated Spyder runs can still
    display figures.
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

    plt.rcParams.update(STYLE)
    return plt


def finalize_figure(fig: Any, *, output_path: Path, show: bool, plt: Any) -> None:
    """Save one figure, optionally show it, and then close it."""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    print(f"Saved {output_path}")
    if show:
        plt.show()
    plt.close(fig)
