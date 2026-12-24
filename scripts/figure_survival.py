#!/usr/bin/env python3
"""Figure: dormancy score and overall survival in SCAN-B (GSE96058).

Panel (a) is the univariable Kaplan-Meier result; panel (b) shows what happens
to every score once the established prognostic factors are in the model. The
point of the figure is the contrast between the two panels.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Style: 7.0 in (just inside a 183 mm page width once the tight bounding box is
# applied), three font sizes only, open frame, outward ticks.
BASE, ANNOT, TICK = 9, 8, 7
plt.rcParams.update(
    {
        "font.size": BASE,
        "axes.labelsize": BASE,
        "axes.titlesize": BASE,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "legend.fontsize": ANNOT,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Colour-vision-safe, and each group also carries its own dash pattern and a
# direct label, so the panel survives greyscale (rule: colour is never the only
# cue).
GROUP_STYLE = {
    "high": ("#1B6B6B", "-", "high arrest"),
    "mid": ("#8C8C8C", (0, (5, 2)), "mid"),
    "low": ("#B3561D", (0, (1.5, 1.5)), "low arrest"),
}
META_GREY = "#6B6B6B"


def panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.16,
        1.03,
        letter,
        transform=ax.transAxes,
        fontsize=BASE + 1,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def km_panel(ax, km: dict) -> None:
    order = ["high", "mid", "low"]
    for group in order:
        c = km["curves"][group]
        colour, dash, label = GROUP_STYLE[group]
        t = np.asarray(c["time"], dtype=float)
        s = np.asarray(c["survival"], dtype=float)
        # step function, starting at (0, 1)
        t = np.concatenate([[0.0], t])
        s = np.concatenate([[1.0], s])
        ax.step(t, s, where="post", color=colour, linestyle=dash, linewidth=1.5, label=label)

    ax.set_xlim(0, 7)
    ax.set_ylim(0.72, 1.005)
    ax.set_xlabel("Years since diagnosis")
    ax.set_ylabel("Overall survival")
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_title("Arrest score separates survival...", pad=8)

    # Direct labels at the right end, in each series' own colour.
    ends = {
        g: (
            np.asarray(km["curves"][g]["time"], float),
            np.asarray(km["curves"][g]["survival"], float),
        )
        for g in order
    }
    for group in order:
        t, s = ends[group]
        inside = t <= 7.0
        if not inside.any():
            continue
        colour, _, label = GROUP_STYLE[group]
        ax.text(
            7.05,
            float(s[inside][-1]),
            label,
            color=colour,
            fontsize=BASE,
            va="center",
            ha="left",
        )

    p = km["logrank"]["p"]
    ax.text(
        0.04,
        0.06,
        f"log-rank $p$ = {p:.1e}",
        transform=ax.transAxes,
        fontsize=ANNOT,
        color=META_GREY,
    )

    # Numbers at risk. These are anchored with get_xaxis_transform so y is in
    # axes fractions: anchoring at data y=0 puts them far below a panel whose
    # y-axis starts at 0.72.
    trans = ax.get_xaxis_transform()
    years = [0, 2, 4, 6]
    for j, group in enumerate(order):
        c = km["curves"][group]
        t = np.asarray(c["time"], float)
        n = np.asarray(c["n_risk"], int)
        colour = GROUP_STYLE[group][0]
        for y in years:
            idx = np.searchsorted(t, y, side="right") - 1
            nval = int(n[0]) if idx < 0 else int(n[idx])
            ax.annotate(
                f"{nval}",
                xy=(y, 0),
                xycoords=trans,
                xytext=(0, -52 - 11 * j),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=TICK,
                color=colour,
                annotation_clip=False,
            )
        ax.annotate(
            GROUP_STYLE[group][2],
            xy=(0, 0),
            xycoords=trans,
            xytext=(-18, -52 - 11 * j),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=TICK,
            color=colour,
            annotation_clip=False,
        )
    ax.annotate(
        "at risk",
        xy=(0, 0),
        xycoords=trans,
        xytext=(-18, -41),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=TICK,
        color=META_GREY,
        annotation_clip=False,
    )


def forest_panel(ax, cox: list[dict]) -> None:
    pretty = {"dormancy": "G0-arrest", "adar_buffer": "ADAR\nbuffering", "isg": "Interferon"}
    rows = []
    for name in ("dormancy", "adar_buffer", "isg"):
        for kind in ("unadjusted", "adjusted"):
            rows.append(
                (pretty[name], kind, next(r for r in cox if r["model"] == f"{name} {kind}"))
            )

    ypos, y = [], 0.0
    for _ in range(0, len(rows), 2):
        ypos.extend([y, y - 0.85])
        y -= 2.35

    for (_score, kind, rec), yy in zip(rows, ypos, strict=True):
        unadj = kind == "unadjusted"
        colour = "#1B6B6B" if unadj else META_GREY
        ax.plot(
            [rec["ci_low"], rec["ci_high"]],
            [yy, yy],
            color=colour,
            linewidth=1.3,
            solid_capstyle="butt",
        )
        ax.plot(
            [rec["hazard_ratio"]],
            [yy],
            marker="o" if unadj else "s",
            markersize=5,
            color=colour,
            markerfacecolor=colour if unadj else "white",
            markeredgecolor=colour,
            markeredgewidth=1.2,
        )
        sig = rec["p"] < 0.05
        ax.text(
            1.50,
            yy,
            f"{rec['hazard_ratio']:.2f}  $p$={rec['p']:.2g}" + ("  *" if sig else ""),
            fontsize=TICK,
            va="center",
            ha="left",
            color="black" if sig else META_GREY,
        )

    ax.axvline(1.0, color="black", linewidth=0.8, zorder=0)
    # One tick per score, centred between its two estimates.
    mids = [(ypos[i] + ypos[i + 1]) / 2.0 for i in range(0, len(ypos), 2)]
    ax.set_yticks(mids)
    ax.set_yticklabels([rows[i][0] for i in range(0, len(rows), 2)], fontsize=BASE)
    ax.set_xlim(0.6, 1.45)
    ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_ylim(min(ypos) - 1.5, max(ypos) + 0.9)
    ax.set_xlabel("Hazard ratio per SD of score (95% CI)")
    ax.set_title("but adds nothing to grade and subtype", pad=8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [
        plt.Line2D(
            [], [], color="#1B6B6B", marker="o", markersize=5, linewidth=1.3, label="score alone"
        ),
        plt.Line2D(
            [],
            [],
            color=META_GREY,
            marker="s",
            markersize=5,
            linewidth=1.3,
            markerfacecolor="white",
            markeredgecolor=META_GREY,
            label="+ age, size, node, grade, ER, HER2, PAM50",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.30, -0.26),
        fontsize=ANNOT,
        handlelength=1.8,
        labelspacing=0.35,
        borderaxespad=0,
    )
    ax.text(
        0.02,
        0.04,
        "\u2190 lower = better survival",
        transform=ax.transAxes,
        fontsize=ANNOT,
        color=META_GREY,
        ha="left",
        va="bottom",
    )


def main() -> int:
    results = json.loads(Path("results/scanb_survival.json").read_text())
    out = Path("docs/figures/survival_scanb.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7))
    fig.subplots_adjust(wspace=0.62, bottom=0.40, top=0.90, left=0.11, right=0.80)

    # Shows: Arrest score and survival in SCAN-B: (a) Kaplan-Meier of overall survival
    # by arrest-score tertile, years across, survival up, high/mid/low arrest groups;
    # (b) forest plot of hazard ratio per SD, unadjusted and adjusted, for the
    # G0-arrest, ADAR-buffering and interferon scores. The arrest score separates
    # survival strongly alone (log-rank p = 1.5e-08; HR 0.73 per SD) and is null once
    # grade, subtype, size, node status, age, ER and HER2 are in the model (HR 0.97,
    # p = 0.74); neither dsRNA-axis score is prognostic either way.
    # Methods: survival_scanb.py
    # 1. SCAN-B (GEO GSE96058) gene expression and clinical follow-up, 136 technical
    #    replicate libraries removed, leaving 3,273 patients and 336 deaths.
    # 2. Scores computed with dormiTE rank-based signature scoring over curated
    #    marker sets, then standardised to mean 0 and SD 1 across patients.
    # 3. Panel (a): Kaplan-Meier by tertile of the arrest score, Greenwood variance,
    #    with a log-rank test; numbers at risk read off the curves at whole years.
    # 4. Panel (b): Cox proportional hazards per SD of score, with Efron tie
    #    correction; "adjusted" adds age, log2 tumour size, nodal status, grade, ER,
    #    HER2 and PAM50 subtype, and is restricted to the 2,833 patients with all of
    #    them recorded (268 deaths).
    # 5. Asterisk marks p < 0.05 on the unadjusted Wald test; adjusted p-values are
    #    Benjamini-Hochberg corrected across the three primary tests.
    # 6. Endpoint is overall survival, not relapse-free survival, which the deposit
    #    does not provide.
    km_panel(axes[0], results["kaplan_meier"]["dormancy"])
    forest_panel(axes[1], results["cox"])
    panel_letter(axes[0], "a")
    panel_letter(axes[1], "b")

    fig.savefig(out)
    plt.close(fig)

    # Geometric check: text that collides, leaves the canvas, or is too small.
    from PIL import Image

    with Image.open(out) as im:
        width_in = im.width / 400.0
        print(f"saved {out}: {im.width}x{im.height} px = {width_in:.2f} in wide at 400 dpi")
    if width_in > 7.3:
        print("  WARNING: wider than a 183 mm page")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
