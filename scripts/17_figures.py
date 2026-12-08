#!/usr/bin/env python3
"""Generate the paper's figures from the committed result files.

Nothing here is transcribed. Bounds are read from the sweep tables written by
``15_ceiling_sweep.py`` and measured gains from the Gate 2 and test reports
written by ``11_train.py``, both of which are machine-generated with fixed
columns. Transcribing them into this file was the first version and it put the
external corpus's four-class bound on the primary corpus's panel, which is
exactly the class of error a figure script should not be able to make.

Error bars are one standard deviation of the shuffle spread, in the same
percentage units as the gain. The reports print the spread in absolute
perplexity and the gain as a percentage, so the conversion is gain / z, which
is exact: the report's z is the gain in perplexity units divided by that
spread.

Usage:
    python3 scripts/17_figures.py [--outdir paper/figures] [--format pdf]

The figures:

1. Two panels, corpus-wide bound against measured gain beside within-cluster
   bound against measured gain. The point of the pairing is that the left panel
   is a cloud and the right is close to a line, which is section 5.1b's claim.
2. The bound against threshold for three corpora, with the thermophilic
   residue mass underneath, because the uncapped corpus's peak is a feature of
   that row rather than of thermophilic composition.
3. Measured gain against threshold for the three trained configurations. This
   is the plateau result of sections 5.2b and 5.2c in one panel.
4. The granularity series on all three corpora: reachable bound against
   measured test gain at k = 2, 4, 6, 9, with a rank correlation and an exact
   p per corpus. Carries sections 5.2e, 5.2f and 5.2g, and the point of the
   panel is that two corpora lie on a line and the third does not.
5. Every run on the uncapped corpus, split by whether its top class contains
   the 37 degrees C pile. Carries sections 5.2h, 5.2i and 6.2. The grouping is
   each run's own top edge, not a fitted quantity, and the two groups separate
   on the vertical axis while overlapping on the horizontal one -- which is
   the claim that the cut dominates the class count and the bound sees
   neither.

Figures 4 and 5 read each run's bound from the "corpus ceiling" line of its
own Gate 2 report rather than from a table in this file, for the reason in the
second paragraph above.
"""

from __future__ import annotations

import argparse
import re
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"

# Where each configuration's bounds and reports live. Report directories are
# split because the primary corpus's eight thresholds were run in two batches.
SWEEPS = {
    "primary": RESULTS / "external_corpus_20261029" / "sweep_pretrain.txt",
    "external": (RESULTS / "external_corpus_20261029"
                 / "sweep_external_balanced_screened.txt"),
    # Post-screen, because this corpus became training data on 2026-11-01 and
    # the screen changed cluster membership. sweep_external.txt is the
    # pre-screen version and is superseded for every trained comparison.
    "uncapped": (RESULTS / "external_corpus_20261029"
                 / "sweep_external_screened.txt"),
}
BATCH1 = RESULTS / "ceiling_sweep_20261027" / "runs"
BATCH2 = RESULTS / "ceiling_sweep_20261030" / "runs"

# run name -> (report directory, bound corpus, threshold)
RUNS = {
    "primary": {
        30: (BATCH1, "sweep_t30"), 35: (BATCH2, "sweep_t35"),
        45: (BATCH1, "sweep_t45"), 50: (BATCH2, "sweep_t50"),
        55: (BATCH1, "sweep_t55"), 65: (BATCH2, "sweep_t65"),
        70: (BATCH2, "sweep_t70"), 75: (BATCH1, "sweep_t75"),
    },
    "external": {
        30: (BATCH2, "ext_t30"), 40: (BATCH2, "ext_t40"),
        55: (BATCH2, "ext_t55"), 65: (BATCH2, "ext_t65"),
        75: (BATCH2, "ext_t75"),
    },
    "small": {
        30: (BATCH2, "small_t30"), 55: (BATCH2, "small_t55"),
        75: (BATCH2, "small_t75"),
    },
    "uncapped": {
        30: (BATCH2, "unc_t30"), 35: (BATCH2, "unc_t35"),
        45: (BATCH2, "unc_t45"), 60: (BATCH2, "unc_t60"),
    },
}
# The granularity series of sections 5.2e, 5.2f and 5.2g: one series per
# corpus, each partitioned to maximise the smallest class's share of residues
# (scripts/18_label_envelope.py). Bounds are read per run from its own report.
GRAN = {
    "primary": (RESULTS / "granularity_20261103" / "runs", "gran"),
    "external": (RESULTS / "granularity_20261109" / "runs", "gbal"),
    "uncapped": (RESULTS / "granularity_20261110" / "runs", "gext"),
}
GRAN_K = (2, 4, 6, 9)

# Every run on the uncapped corpus, for figure 5. `top` is the run's own top
# edge in degrees C, from the --bin-edges it was launched with (recorded in
# each batch's runs.txt). A top edge at or below 37 leaves the corpus's modal
# temperature inside the top class; above 37 removes it. That is the grouping,
# and it is a property of the run's definition rather than of its result.
UNCAPPED_RUNS = {
    "gext_k2": (RESULTS / "granularity_20261110" / "runs", 2, 35),
    "gext_k4": (RESULTS / "granularity_20261110" / "runs", 4, 37),
    "gext_k6": (RESULTS / "granularity_20261110" / "runs", 6, 37),
    "gext_k9": (RESULTS / "granularity_20261110" / "runs", 9, 38),
    "gplc_nest": (RESULTS / "placement_20261114" / "runs", 7, 38),
    "gplc_match": (RESULTS / "placement_20261114" / "runs", 4, 38),
    "gmod_e38": (RESULTS / "topedge_20261114" / "runs", 6, 38),
    "gmod_e45": (RESULTS / "topedge_20261114" / "runs", 6, 45),
}
# The modal temperature of the uncapped corpus, and its share of residues
# against the share above it (scripts/18_label_envelope.py, residue basis).
# Annotation only: nothing is plotted from these.
MODE_C, MODE_SHARE, ABOVE_SHARE = 37, 27.24, 9.93

# The four-class granularity variant. Its bound is the primary corpus's
# four-class row, which is not comparable to a threshold's (section 6.2), so it
# appears once, marked, in the left panel only.
C4_RUN = (BATCH1, "sweep_c4")

# Figure 1 prints a rank correlation per corpus per panel. They are computed
# here from the same points that are plotted, rather than transcribed from the
# analysis files, so a figure cannot show one number and state another. The
# analysis files are the check: tests/test_figures.py asserts these agree.

# Colour-blind-safe, and separable in greyscale by marker.
INK = "#1a1a1a"
MUTED = "#8c8c8c"
COLOURS = {
    "primary": "#0f6ab4",
    "external": "#c1553b",
    "small": "#4a7c2f",
    "uncapped": "#8a6bbe",
}
MARKERS = {"primary": "o", "external": "s", "small": "^", "uncapped": "D"}
LABELS = {
    "primary": "primary corpus, progen2-base",
    "external": "design-matched corpus, progen2-base",
    "small": "primary corpus, progen2-small",
    "uncapped": "uncapped corpus, progen2-base",
}

def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def _pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else 0.0


def spearman(a, b):
    return _pearson(_rank(a), _rank(b))


def exact_p(pred, measured):
    """One-sided p over every relabeling of the measured column.

    Exact rather than asymptotic because n is 4 to 8, where the usual
    t-approximation to Spearman's null is not trustworthy.
    """
    observed = spearman(pred, measured)
    perms = list(permutations(measured))
    hits = sum(1 for perm in perms if spearman(pred, perm) >= observed - 1e-12)
    return observed, hits / len(perms)


_SWEEP_ROW = re.compile(
    r"^\s*(\d+)\s+([\d.]+)%\s+\+?([\d.]+)%\s+\+?([\d.]+)%")
_GRANULARITY_ROW = re.compile(
    r"^\s*(\d+)\s+[\d,\s]+\s+\+?([\d.]+)%\s+\+?([\d.]+)%")
_GAIN = re.compile(r"relative gain:\s*\+?(-?[\d.]+)%")
_CEILING = re.compile(r"corpus ceiling\s+\+?([\d.]+)%")
_Z = re.compile(r"z vs shuffle spread\s+([\d.]+)")


def read_sweep(path: Path) -> dict[int, tuple[float, float, float]]:
    """Threshold -> (corpus-wide bound, within-cluster bound, thermo mass %)."""
    out: dict[int, tuple[float, float, float]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("==="):
            if "threshold sweep" not in line:
                break  # the rebalanced and granularity tables follow
            continue
        m = _SWEEP_ROW.match(line)
        if m:
            edge, thermo, corpus, within = m.groups()
            out[int(edge)] = (float(corpus), float(within), float(thermo))
    if not out:
        raise SystemExit(f"no sweep rows parsed from {path}")
    return out


def read_granularity(path: Path, n_classes: int) -> tuple[float, float]:
    """(corpus-wide, within-cluster) bound for an n-class equal-mass binning."""
    block = path.read_text().split("=== granularity")[1]
    for line in block.splitlines():
        m = _GRANULARITY_ROW.match(line)
        if m and int(m.group(1)) == n_classes:
            return float(m.group(2)), float(m.group(3))
    raise SystemExit(f"no {n_classes}-class granularity row in {path}")


def read_run(directory: Path, name: str) -> dict[str, tuple[float, float]]:
    """Split -> (gain %, one sigma of the shuffle spread in the same units)."""
    out: dict[str, tuple[float, float]] = {}
    for split, suffix in (("val", "gate2"), ("test", "test")):
        path = directory / f"{name}_{suffix}.txt"
        text = path.read_text()
        gain = _GAIN.search(text)
        z = _Z.search(text)
        if not gain or not z:
            raise SystemExit(f"could not parse gain and z from {path}")
        g, zz = float(gain.group(1)), float(z.group(1))
        out[split] = (g, g / zz)
    return out


def read_bound(directory: Path, name: str) -> float:
    """The run's own reachable bound, from the report it was scored against.

    Taken from the Gate 2 report's "corpus ceiling" line, which 11_train.py
    writes from the --ceiling-gain it was launched with, so the figure and the
    gate cannot disagree about what the run was measured against.
    """
    path = directory / f"{name}_gate2.txt"
    m = _CEILING.search(path.read_text())
    if not m:
        raise SystemExit(f"no corpus ceiling line in {path}")
    return float(m.group(1))


def load() -> dict:
    sweeps = {k: read_sweep(p) for k, p in SWEEPS.items()}
    gains = {
        cfg: {edge: read_run(d, name) for edge, (d, name) in runs.items()}
        for cfg, runs in RUNS.items()
    }
    # progen2-small trained on the primary corpus, so it shares its bounds.
    bounds = {"primary": sweeps["primary"], "external": sweeps["external"],
              "small": sweeps["primary"], "uncapped": sweeps["uncapped"]}
    c4_bound = read_granularity(SWEEPS["primary"], 4)
    return {
        "sweeps": sweeps,
        "bounds": bounds,
        "gains": gains,
        "c4": (c4_bound, read_run(*C4_RUN)),
        "gran": {
            cfg: {
                k: (read_bound(d, f"{stem}_k{k}"), read_run(d, f"{stem}_k{k}"))
                for k in GRAN_K
            }
            for cfg, (d, stem) in GRAN.items()
        },
        "uncapped_runs": {
            name: (k, top, read_bound(d, name), read_run(d, name))
            for name, (d, k, top) in UNCAPPED_RUNS.items()
        },
    }


def _style() -> None:
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def figure1(data: dict, outdir: Path, ext: str) -> Path:
    """The same statistic against measured gain, per aggregation, per corpus.

    The message is the corpus dependence: within-cluster ranks label
    definitions on the two species-balanced corpora and not on the unselected
    one, where the statistic and the measurement are anti-correlated through
    class balance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
    corpora = ("primary", "external", "uncapped")
    panels = (
        ("corpus-wide", 0),
        ("within-cluster (conditioned on family)", 1),
    )
    for ax, (title, col) in zip(axes, panels, strict=True):
        lines = []
        for cfg in corpora:
            bounds, gains = data["bounds"][cfg], data["gains"][cfg]
            edges = sorted(gains)
            xs = [bounds[e][col] for e in edges]
            ys = [gains[e]["val"][0] for e in edges]
            errs = [gains[e]["val"][1] for e in edges]
            ax.errorbar(xs, ys, yerr=errs, fmt=MARKERS[cfg], ms=4.4, lw=0,
                        elinewidth=0.7, capsize=1.6, color=COLOURS[cfg],
                        label=LABELS[cfg].replace(", progen2-base", ""),
                        zorder=3)
            rho, pval = exact_p(xs, ys)
            lines.append((cfg, f"{rho:+.3f}  (p = {pval:.3f}, n = {len(xs)})"))
        if col == 0:
            (c4_corpus, _), c4_gain = data["c4"]
            ax.plot([c4_corpus], [c4_gain["val"][0]], "v", ms=5, color=MUTED,
                    zorder=3, label="4 classes (not comparable; 6.2)")
        # Per-corpus rho, coloured to its series: the whole point of the
        # figure is that one number does not describe all three.
        for i, (cfg, text) in enumerate(lines):
            ax.text(0.03, 0.97 - 0.075 * i, text, transform=ax.transAxes,
                    va="top", ha="left", fontsize=7, color=COLOURS[cfg])
        # 35 C on the primary corpus is the point that moves most between the
        # panels, and the mechanism in section 5.1b is about it.
        x35 = data["bounds"]["primary"][35][col]
        y35 = data["gains"]["primary"][35]["val"][0]
        ax.annotate("35 C", (x35, y35), textcoords="offset points",
                    xytext=(0, 11), fontsize=7, color=INK, ha="center",
                    va="bottom",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
        ax.set_xlabel(f"{title} bound (%)")
        ax.legend(loc="lower right")
    axes[0].set_ylabel("measured conditioning gain, validation (%)")
    axes[0].set_title("corpus-wide", color=INK)
    axes[1].set_title("within-cluster", color=INK)
    fig.text(0.5, -0.07,
             "Spearman and exact permutation p, computed over each corpus's "
             "own thresholds; error bars are one standard deviation of the "
             "shuffle spread. Conditioning on family\nrescues the statistic "
             "on the two species-balanced corpora and not on the unselected "
             "one, where it is anti-correlated with measured gain (5.2d).",
             ha="center", fontsize=6.4, color=MUTED)
    path = outdir / f"figure1_bound_vs_measured.{ext}"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure2(data: dict, outdir: Path, ext: str) -> Path:
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(4.6, 4.4), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.1},
    )
    names = {
        "primary": "primary (Gosha, capped + balanced)",
        "external": "external, design-matched",
        "uncapped": "external, uncapped",
    }
    for cfg, label in names.items():
        sweep = data["sweeps"][cfg]
        edges = sorted(sweep)
        bounds = [sweep[e][0] for e in edges]
        thermo = [sweep[e][2] for e in edges]
        ax.plot(edges, bounds, marker=MARKERS[cfg], ms=3.6, lw=1.1,
                color=COLOURS[cfg], label=label, zorder=3)
        peak = max(range(len(bounds)), key=lambda i: bounds[i])
        ax.plot([edges[peak]], [bounds[peak]], marker=MARKERS[cfg], ms=9,
                mfc="none", mec=COLOURS[cfg], mew=1.2, zorder=4)
        ax.annotate(f"{edges[peak]} C", (edges[peak], bounds[peak]),
                    textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=7, color=COLOURS[cfg])
        bx.plot(edges, thermo, marker=MARKERS[cfg], ms=3.4, lw=1.1,
                color=COLOURS[cfg], zorder=3)
    ax.set_ylabel("corpus-wide bound (%)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.08)  # room for the peak labels
    ax.legend(loc="upper left")
    bx.set_ylabel("thermophilic\nresidue mass (%)")
    bx.set_xlabel("threshold, upper-exclusive (degrees C)")
    bx.set_xticks(sorted(data["sweeps"]["primary"]))
    # The uncapped corpus loses four fifths of its hot class between 35 and 40,
    # and that is where its peak sits: the cliff, not thermophilic composition.
    bx.annotate("37 C pile-up", (37.5, 29), xytext=(45, 55), fontsize=6.8,
                color=COLOURS["uncapped"],
                arrowprops=dict(arrowstyle="->", lw=0.6,
                                color=COLOURS["uncapped"]))
    path = outdir / f"figure2_bound_vs_threshold.{ext}"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure3(data: dict, outdir: Path, ext: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for cfg in ("primary", "external", "small", "uncapped"):
        gains = data["gains"][cfg]
        edges = sorted(gains)
        ys = [gains[e]["val"][0] for e in edges]
        errs = [gains[e]["val"][1] for e in edges]
        ax.errorbar(edges, ys, yerr=errs, marker=MARKERS[cfg], ms=4.0, lw=1.1,
                    elinewidth=0.7, capsize=1.6, color=COLOURS[cfg],
                    label=LABELS[cfg], zorder=3)
    ax.axvspan(45, 65, color=COLOURS["primary"], alpha=0.07, zorder=1)
    ax.set_xlabel("threshold, upper-exclusive (degrees C)")
    ax.set_ylabel("measured conditioning gain, validation (%)")
    ax.set_xticks([30, 35, 40, 45, 50, 55, 65, 70, 75])
    # Headroom for the legend, which otherwise sits on the second corpus's
    # line between 55 and 65 C.
    ax.set_ylim(0, max(ax.get_ylim()[1], 0.60))
    ax.text(55, ax.get_ylim()[1] * 0.04, "plateau, primary corpus",
            ha="center", fontsize=6.8, color=MUTED)
    ax.legend(loc="upper right")
    path = outdir / f"figure3_measured_vs_threshold.{ext}"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure4(data: dict, outdir: Path, ext: str) -> Path:
    """Granularity: reachable bound against measured test gain, three corpora."""
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for cfg in ("primary", "external", "uncapped"):
        series = data["gran"][cfg]
        ks = sorted(series)
        xs = [series[k][0] for k in ks]
        ys = [series[k][1]["test"][0] for k in ks]
        errs = [series[k][1]["test"][1] for k in ks]
        rho, p = exact_p(xs, ys)
        ax.errorbar(xs, ys, yerr=errs, marker=MARKERS[cfg], ms=4.2, lw=1.0,
                    ls="-", elinewidth=0.7, capsize=1.6, color=COLOURS[cfg],
                    label=f"{LABELS[cfg]}  (rho {rho:+.3f}, p = {p:.3f})",
                    zorder=3)
        for k, x, y in zip(ks, xs, ys, strict=True):
            ax.annotate(f"k={k}", (x, y), textcoords="offset points",
                        xytext=(4, -7), fontsize=6.2, color=COLOURS[cfg])
    ax.set_xlabel("reachable bound at this granularity (%)")
    ax.set_ylabel("measured conditioning gain, test (%)")
    # Above the axes: the points run diagonally corner to corner and leave no
    # interior room for three entries this long.
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), borderaxespad=0.0)
    ax.set_ylim(0, max(ax.get_ylim()[1], 0.75))
    path = outdir / f"figure4_granularity.{ext}"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure5(data: dict, outdir: Path, ext: str) -> Path:
    """Every uncapped-corpus run, split by whether its top class holds the mode."""
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    runs = data["uncapped_runs"]
    # gmod_e38 and gmod_e45 sit 0.0016 pp apart on x and 0.003 pp apart on y,
    # which is the point of that pair and also puts their labels on top of
    # each other. Offsets alternate for any pair that close.
    placed: list[tuple[float, float]] = []

    def offset(x: float, y: float) -> tuple[float, float]:
        near = sum(1 for px, py in placed
                   if abs(px - x) < 0.004 and abs(py - y) < 0.006)
        placed.append((x, y))
        return (4.5, -2.5) if near == 0 else (4.5, 5.0 + 6.0 * (near - 1))

    groups = {
        True: dict(colour=COLOURS["uncapped"], marker="D",
                   label=f"top class contains the {MODE_C} C mode"),
        False: dict(colour=COLOURS["external"], marker="o",
                    label=f"top class above the {MODE_C} C mode"),
    }
    for holds_mode, style in groups.items():
        sel = {n: v for n, v in runs.items() if (v[1] <= MODE_C) == holds_mode}
        xs = [v[2] for v in sel.values()]
        ys = [v[3]["test"][0] for v in sel.values()]
        errs = [v[3]["test"][1] for v in sel.values()]
        ax.errorbar(xs, ys, yerr=errs, ls="none", marker=style["marker"],
                    ms=4.6, elinewidth=0.7, capsize=1.6,
                    color=style["colour"], label=style["label"], zorder=3)
        for v, x, y in zip(sel.values(), xs, ys, strict=True):
            ax.annotate(f"k={v[0]}", (x, y), textcoords="offset points",
                        xytext=offset(x, y), fontsize=6.2,
                        color=style["colour"])

    # The gap between the groups, computed from the plotted points so the
    # shading cannot disagree with them.
    low = max(v[3]["test"][0] for v in runs.values() if v[1] <= MODE_C)
    high = min(v[3]["test"][0] for v in runs.values() if v[1] > MODE_C)
    ax.axhspan(low, high, color=MUTED, alpha=0.13, zorder=1)
    ax.annotate(f"{high - low:.3f} pp, no run inside",
                xy=(0.97, (low + high) / 2), xycoords=("axes fraction", "data"),
                ha="right", va="center", fontsize=6.6, color=INK)
    ax.set_xlabel("reachable bound at this partition (%)")
    ax.set_ylabel("measured conditioning gain, test (%)")
    ax.legend(loc="upper left")
    ax.set_ylim(0, max(ax.get_ylim()[1], 0.23))
    path = outdir / f"figure5_cut_not_count.{ext}"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(REPO_ROOT / "paper" / "figures"))
    ap.add_argument("--format", default="pdf", choices=("pdf", "png", "svg"))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = load()
    _style()
    for fn in (figure1, figure2, figure3, figure4, figure5):
        written = fn(data, outdir, args.format)
        try:
            shown = written.resolve().relative_to(REPO_ROOT)
        except ValueError:
            shown = written  # --outdir outside the repo
        print(f"wrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
