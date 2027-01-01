"""Draw the measured risks and distributions in arXiv Figs. 2–5."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

INK, TEXT, RULE = "#182e43", "#405467", "#b3c1cb"
LABELS = np.array(["#c84b33", "#2262a5"])
CURVES = {
    "kl_lr": ("KL · LR", "#00796e", "-"),
    "kl_mlp": ("KL · MLP", "#25539b", (0, (5, 2))),
    "chi_lr": ("χ² · LR", "#b95a09", (0, (5, 2, 1.5, 2))),
    "chi_mlp": ("χ² · MLP", "#9f3766", (0, (2, 2))),
}
STYLE = {
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "axes.titlecolor": INK,
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.7,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.labelcolor": TEXT,
}


def _header(canvas, fig, title, variant):
    name = {
        "original": "Original solver",
        "paired": "Corrected solver, original settings",
        "corrected": "Corrected solver",
    }[variant]
    canvas.text(0.045, 0.925, f"Figure {fig}    {title}", fontsize=16, weight="bold", va="center")
    canvas.text(0.97, 0.925, name, ha="right", va="center", color=TEXT, fontsize=12)


def _save(canvas, out, fig):
    try:
        for ext in ("pdf", "png"):
            canvas.savefig(out / f"figure{fig}.{ext}", dpi=240, facecolor="white")
    finally:
        plt.close(canvas)


@mpl.rc_context(STYLE)
def gaussian(out, variant, fig, x, y, coef, plans):
    """Each plan gives destinations, probability masses and source indices."""
    titles = {
        2: "Cross-entropy under distribution shifts",
        3: "Classification error under distribution shifts",
        4: "Distributions at increasing error thresholds",
    }
    panels = {
        2: ("Empirical", "Reweight", "Move", "Joint"),
        3: ("Empirical", "Joint", "Move", "Reweight"),
        4: tuple(f"Target {r}%" for r in (20, 40, 60, 80)),
    }
    canvas, axes = plt.subplots(1, 4, figsize=(12.4, 4.4))
    canvas.subplots_adjust(left=0.045, right=0.98, bottom=0.16, top=0.73, wspace=0.13)
    _header(canvas, fig, titles[fig], variant)
    handles = [
        Line2D([], [], marker="o", lw=0, ms=7, color=c, label=f"Class {i}") for i, c in enumerate(LABELS)
    ]
    handles.append(Line2D([], [], color=TEXT, lw=1, ls="--", label="Decision boundary"))
    canvas.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.036, 0.837),
        ncol=3,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.25,
    )
    canvas.text(
        0.415,
        0.837,
        "Area shows probability. Faded points mark starting positions.",
        va="center",
        color=TEXT,
        fontsize=9.5,
    )
    if fig != 4:
        goal = ("0.50" if variant == "corrected" else "0.40") if fig == 2 else "30%"
        canvas.text(0.97, 0.837, f"Target {goal}", ha="right", va="center", color=TEXT)
    y = np.asarray(y, int)
    n = len(x)
    u = np.array([-5.0, 5.0])
    v = -(coef[0] * u + coef[2]) / coef[1]
    for j, (ax, name) in enumerate(zip(axes, panels[fig])):
        letter = "abcd"[j]
        if fig in (2, 3) and j == 0:
            z, p, source = x, np.full(n, 1 / n), np.arange(n)
        else:
            z, p, source = plans[f"{fig}{letter}"]
        labels = y[source]
        logits = z @ coef[:2] + coef[2]
        if fig == 2:
            risk = p @ np.logaddexp(0.0, (1 - 2 * labels) * logits)
            value = f"Cross-entropy  {risk:.5f}"
        else:
            risk = p @ ((logits > 0) != labels)
            value = f"Error  {risk:.3%}"
        ax.fill_between(u, v, 12, color="#fff9f6")
        ax.fill_between(u, v, -12, color="#f5f9fe")
        ax.plot(u, v, color=TEXT, lw=0.85, ls="--")
        moved = np.linalg.norm(z - x[source], axis=1) > 0.008
        start = x[source[moved]]
        ax.scatter(*start.T, c=LABELS[labels[moved]], s=14, lw=0, alpha=0.24)
        ax.add_collection(
            LineCollection(
                np.stack([start, z[moved]], axis=1), colors="#718296", linewidths=0.55, alpha=0.55
            )
        )
        order = np.argsort(-p)
        ax.scatter(*z[order].T, c=LABELS[labels[order]], s=3150 * p[order], lw=0, alpha=0.86, zorder=3)
        ax.set(aspect="equal", xlim=(-4.7, 5.0), ylim=(-4.7, 5.0), xticks=[-4, 0, 4], yticks=[-4, 0, 4])
        ax.tick_params(labelsize=9, length=3, labelleft=(j == 0))
        ax.set_title(f"({letter})  {name}", loc="left", fontsize=11.5, weight="bold", pad=7)
        ax.text(0.5, -0.195, value, ha="center", transform=ax.transAxes, fontsize=10.5)
    _save(canvas, out, fig)


@mpl.rc_context(STYLE)
def convergence(out, variant, traces):
    """Show raw iterates in the paper's time windows, and summarize full runs."""
    canvas, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
    canvas.subplots_adjust(left=0.065, right=0.967, bottom=0.245, top=0.705, wspace=0.16)
    _header(canvas, 5, "Risk convergence on California ACS Income", variant)
    handles = [Line2D([], [], c=c, lw=2, ls=ls, label=name) for name, c, ls in CURVES.values()]
    handles.append(Line2D([], [], color=TEXT, lw=1.1, ls=":", label="Target"))
    canvas.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.036, 0.835),
        ncol=5,
        frameon=False,
        columnspacing=1.8,
    )
    for ax, loss, title, target, xmax in zip(
        axes, ("ce", "01"), ("(a)  Cross-entropy", "(b)  Classification error"), (0.5, 0.3), (4000, 2000)
    ):
        ce = loss == "ce"
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
        goal = "0.50" if ce else "30%"
        ax.set_title(f"Target {goal}", loc="right", fontsize=10.5, color=TEXT, pad=9)
        for j, (key, (_, color, style)) in enumerate(CURVES.items()):
            risk = np.asarray(traces[f"{loss}_{key}"])
            ax.plot(risk, c=color, lw=1.5, ls=style, alpha=0.92)
            mean = risk[-500:].mean()
            value = f"{mean:.6f}" if ce else f"{mean:.4%}"
            ax.text((j + 0.5) / 4, -0.35, value, transform=ax.transAxes, ha="center", color=color)
        ax.axhline(target, color=TEXT, ls=":", lw=1.2)
        ax.set(xlim=(0, xmax), xticks=np.linspace(0, xmax, 5), xlabel="Outer iteration")
        if ce:
            peak = max(np.max(traces[f"ce_{k}"]) for k in CURVES)
            ticks = [0.2, 0.5, 1, 3, 10, 30]
            ax.set(
                yscale="log",
                ylim=(0.17, max(32, peak * 1.12)),
                yticks=ticks,
                yticklabels=list(map(str, ticks)),
            )
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        else:
            ax.set(ylim=(0.22, 1.05), yticks=[0.3, 0.5, 0.75, 1.0])
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e9ed", lw=0.65)
        ax.tick_params(labelsize=9.5, length=3)
    canvas.text(
        0.5,
        0.036,
        "Mean risk over the final 500 iterations of each full run, in legend order",
        ha="center",
        color=TEXT,
        fontsize=9.5,
    )
    _save(canvas, out, 5)
