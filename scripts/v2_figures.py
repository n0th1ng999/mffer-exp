"""V2 result figures (PNG + vector PDF), from runs/.

    python scripts/v2_figures.py . docs/figures/v2

Arguments: the folder that holds runs/ and docs/results.md, and the output folder.

Needs numpy and matplotlib. Every mean and sd drawn is first checked against docs/results.md; a mismatch stops the
script. Error bars are the standard deviation over splits 0-2 (population sd, as in results.md); dots are the splits.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "axes.edgecolor": "#bdbcb6", "axes.linewidth": 0.8, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.facecolor": "white",
})

NAMES = {
    "t1_a": "T1.1  A", "t1_a_aug": "T1.1  A + aug", "t1_b": "T1.2  B", "t1_b_aug": "T1.2  B + aug",
    "t3a_fedavg_a": "T3a  FedAvg, 1 kiosk per corpus", "t3b_k2_a": "T3b  FedAvg, 2 kiosks",
    "t3b_k5_a": "T3b  FedAvg, 5 kiosks", "t3b_k10_a": "T3b  FedAvg, 10 kiosks",
    "t5_cremad_to_ravdess_a": "T5  CREMA-D → RAVDESS", "t5_ravdess_to_cremad_a": "T5  RAVDESS → CREMA-D",
    "t6_meld": "T6  MELD (zero-shot)",
}
SAME_TEST = list(NAMES)[:8]  # T1 and T3: validated and tested on both corpora, same test clips
PARTS = [("cremad", "displayed_valence"), ("ravdess", "displayed_valence"), ("cremad", "displayed_emotion"),
         ("ravdess", "displayed_emotion"), ("meld", "displayed_valence"), ("meld", "displayed_emotion")]
# results.md, below the per-corpus table: reference points on MELD (notebook 4.7)
MELD_REF = {"displayed_valence": (0.234, 0.268), "displayed_emotion": (0.117, 0.126)}

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
runs = {c: [] for c in NAMES}
for d in sorted((root / "runs").glob("t*-s*")):
    config, split = d.name.split("-")[:2]
    epochs = []
    if (d / "epochs.csv").exists():
        with (d / "epochs.csv").open(encoding="utf-8") as f:
            epochs = [float(r["val_score"]) for r in csv.DictReader(f)]
    runs[config].append({"split": int(split[1:]), "epochs": epochs,
                         "result": json.loads((d / "test.json").read_text(encoding="utf-8")),
                         "meta": json.loads((d / "meta.json").read_text(encoding="utf-8"))})
for c, rs in runs.items():
    rs.sort(key=lambda r: r["split"])
    assert [r["split"] for r in rs] == [0, 1, 2], f"{c}: expected exactly splits 0, 1, 2"


def val(c):
    return np.array([r["result"]["val_at_best"]["val_score"] for r in runs[c]])


def score(c, key="score"):
    return np.array([r["result"]["test"]["score"][key] for r in runs[c]])


def part(c, corpus, head):
    key = f"{corpus}_{head}_macro_f1"
    return score(c, key) if key in runs[c][0]["result"]["test"]["score"] else None


def comm_mb(c):
    """Model traffic until the best round: every client, up and down."""
    return np.array([2 * len(r["meta"]["clients"]) * r["meta"]["update_bytes"] / 1e6 * r["result"]["best_epoch"]
                     for r in runs[c]])


def ms(v, digits=3):
    return "–" if v is None else f"{np.mean(v):.{digits}f} ± {np.std(v):.{digits}f}"


# ---- check every value against results.md, and write them to a table
tables = {}
section = ""
for line in (root / "docs" / "results.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("## "):
        section = line[3:]
    elif line.startswith("| T"):
        cells = [x.strip().strip("*`") for x in line.strip("|").split("|")]
        if cells[1] in NAMES:
            tables[section, cells[1]] = cells
checked, table = 0, []


def check(what, got, want):
    global checked
    if got != want:
        sys.exit(f"MISMATCH {what}: computed {got}, results.md says {want}")
    checked += 1


for c in NAMES:
    v = None if c == "t6_meld" else val(c)
    row = tables["Scores", c]
    check(f"{c} val", ms(v), row[4])
    check(f"{c} test", ms(score(c)), row[5])
    entries = [("val_score", v), ("test_score", score(c))]
    for (corpus, head), want in zip(PARTS, tables["Test macro-F1 per corpus and head", c][2:],
                                    strict=True):
        p = part(c, corpus, head)
        check(f"{c} {corpus} {head}", ms(p), want)
        entries.append((f"test_{corpus}_{head}_macro_f1", p))
    if c.startswith("t3"):
        check(f"{c} MB", ms(comm_mb(c), 0), tables["Costs", c][8])
        entries.append(("mb_until_best_round", comm_mb(c)))
    table += [[c, k, *x, np.mean(x), np.std(x)] for k, x in entries if x is not None]
with (out / "values.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["config", "metric", "split0", "split1", "split2", "mean", "sd"])
    w.writerows(table)
print(f"{checked} values match results.md")


# ---- drawing helpers
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("wrote", name)


def point(ax, x, y, values, color, marker="o", horizontal=True):
    """Mean with sd bar, and the three splits as small translucent dots."""
    m, s = np.mean(values), np.std(values)
    err = {"xerr": s} if horizontal else {"yerr": s}
    pos = (m, y) if horizontal else (x, m)
    ax.errorbar(*pos, **err, fmt="none", ecolor=color, elinewidth=1.4, capsize=0, zorder=3)
    dots = (values, [y] * len(values)) if horizontal else ([x] * len(values), values)
    ax.scatter(*dots, s=9, color=color, alpha=0.4, linewidths=0, zorder=2)
    ax.plot(*pos, marker=marker, ms=6.5, color=color, mec="white", mew=1, ls="none", zorder=4)


def key(color, label, marker="o"):
    return Line2D([], [], color=color, marker=marker, ms=6, mec="white", mew=0.8, lw=1.4, label=label)


SPLIT_KEY = Line2D([], [], color=INK2, alpha=0.5, marker="o", ms=3, lw=0, label="one split (large marker: mean ± sd)")


def rows_axis(ax, labels, shown=True):
    ax.set_yticks(range(len(labels)), labels if shown else [""] * len(labels))
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


# ---- 1: validation and test scores, T1 and T3
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for i, c in enumerate(SAME_TEST):
    point(ax, None, i - 0.17, val(c), BLUE)
    point(ax, None, i + 0.17, score(c), ORANGE, "s")
    ax.text(1.01, i + 0.17, f"{score(c).mean():.3f}", transform=ax.get_yaxis_transform(), va="center", color=INK)
ax.text(1.01, -0.5, "test", transform=ax.get_yaxis_transform(), va="center", color=INK2)
rows_axis(ax, [NAMES[c] for c in SAME_TEST])
ax.axhline(3.5, color="#bdbcb6", lw=0.8)
ax.set_xlim(0.4, 0.85)
ax.set_xlabel("Score (mean macro-F1 of valence and emotion over both corpora; axis starts at 0.4)")
fig.legend(handles=[key(BLUE, "validation"), key(ORANGE, "test", "s"), SPLIT_KEY], ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, 0.89))
save(fig, "fig1_val_vs_test")

# ---- 2: number of kiosks (T3b)
KS = [(2, "t3b_k2_a"), (5, "t3b_k5_a"), (10, "t3b_k10_a")]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"wspace": 0.3})
ref = score("t1_a_aug")
a.axhspan(ref.mean() - ref.std(), ref.mean() + ref.std(), color=INK2, alpha=0.1, lw=0)
a.axhline(ref.mean(), color=INK2, lw=1.2)
a.text(11.8, ref.mean() + ref.std() + 0.004, f"centralised (A + aug) {ref.mean():.3f}", ha="right", va="bottom", color=INK)
a.plot([k for k, _ in KS], [score(c).mean() for _, c in KS], color=ORANGE, lw=1.6, zorder=2)
b.plot([k for k, _ in KS], [comm_mb(c).mean() for _, c in KS], color=BLUE, lw=1.6, zorder=2)
for k, c in KS:
    point(a, k, None, score(c), ORANGE, "s", horizontal=False)
    point(b, k, None, comm_mb(c), BLUE, horizontal=False)
    a.annotate(f"{score(c).mean():.3f}", (k, score(c).mean()), xytext=(7, 5), textcoords="offset points")
    dx, dy, ha = {2: (0, 11, "center"), 5: (7, -11, "left"), 10: (-7, 5, "right")}[k]
    b.annotate(f"{comm_mb(c).mean():,.0f}", (k, comm_mb(c).mean()), xytext=(dx, dy),
               textcoords="offset points", ha=ha)
a.set(title="Test score (axis starts at 0.4)", ylim=(0.4, 0.8))
b.set(title="Data sent until the best round (MB)", ylim=(0, 3300))
b.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
for ax in (a, b):
    ax.set(xlabel="Number of kiosks (random actors)", xticks=[2, 5, 10], xlim=(1, 12.2))
    ax.grid(axis="x", visible=False)
save(fig, "fig2_kiosks")

# ---- 3: new corpus (T5) and MELD (T6)
HEADS = [("displayed_valence", "valence"), ("displayed_emotion", "emotion")]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75), sharey=True, gridspec_kw={"wspace": 0.12})
for ax, corpus, title, other in ((axes[0], "ravdess", "Tested on RAVDESS", "t5_cremad_to_ravdess_a"),
                                 (axes[1], "cremad", "Tested on CREMA-D", "t5_ravdess_to_cremad_a")):
    for i, (head, _) in enumerate(HEADS):
        for dx, c, color, mark in ((-0.15, "t1_a_aug", BLUE, "o"), (0.15, other, ORANGE, "s")):
            p = part(c, corpus, head)
            point(ax, i + dx, None, p, color, mark, horizontal=False)
            ax.annotate(f"{p.mean():.2f}", (i + dx, p.mean()), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_title(title)
for i, (head, _) in enumerate(HEADS):
    p = part("t6_meld", "meld", head)
    point(axes[2], i, None, p, AQUA, "D", horizontal=False)
    axes[2].annotate(f"{p.mean():.2f}", (i, p.mean()), xytext=(7, -3), textcoords="offset points", va="center")
    for y, style in zip(MELD_REF[head], ("-", ":"), strict=True):
        axes[2].plot([i - 0.3, i + 0.3], [y, y], color=INK, lw=1.3, ls=style, zorder=3)
axes[2].set_title("Tested on MELD (T6)")
for ax in axes:
    ax.set(xticks=[0, 1], xticklabels=[n for _, n in HEADS], xlim=(-0.5, 1.6), ylim=(0, 1))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Test macro-F1")
fig.legend(handles=[key(BLUE, "trained on both corpora (T1.1 A + aug)"),
                    key(ORANGE, "trained only on the other corpus (T5)", "s"),
                    key(AQUA, "best federated model, zero-shot (T6)", "D"), SPLIT_KEY,
                    Line2D([], [], color=INK, lw=1.3, label="MELD: always neutral"),
                    Line2D([], [], color=INK, lw=1.3, ls=":", label="MELD: random guess, studio class shares")],
           ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.97))
save(fig, "fig3_new_corpora")

# ---- 4: test macro-F1 by corpus and head, T1 and T3
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.6), sharex=True, gridspec_kw={"wspace": 0.06})
for j, (ax, (head, name)) in enumerate(zip(axes, HEADS, strict=True)):
    for i, c in enumerate(SAME_TEST):
        point(ax, None, i - 0.17, part(c, "cremad", head), BLUE)
        point(ax, None, i + 0.17, part(c, "ravdess", head), ORANGE, "s")
    rows_axis(ax, [NAMES[c] for c in SAME_TEST], shown=j == 0)
    ax.axhline(3.5, color="#bdbcb6", lw=0.8)
    ax.set(title=name.capitalize(), xlim=(0.38, 0.92), xlabel="Test macro-F1 (axis starts at 0.38)")
fig.legend(handles=[key(BLUE, "CREMA-D"), key(ORANGE, "RAVDESS", "s"), SPLIT_KEY], ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, 0.95))
save(fig, "fig4_by_corpus")

# ---- 5: validation curves
trained = [c for c in NAMES if c != "t6_meld"]
fig, axes = plt.subplots(5, 2, figsize=(7.1, 9.6), sharey=True, gridspec_kw={"hspace": 0.8, "wspace": 0.08})
for ax, c in zip(axes.flat, trained, strict=True):
    for r, color in zip(runs[c], (BLUE, ORANGE, AQUA), strict=True):
        e, best = r["epochs"], r["result"]["best_epoch"]
        ax.plot(range(1, len(e) + 1), e, color=color, lw=1.3)
        ax.plot(best, e[best - 1], "o", ms=6.5, color=color, mec="white", mew=1, zorder=4)
    corpus = {"t5_c": " (val: CREMA-D)", "t5_r": " (val: RAVDESS)"}.get(c[:4], "")
    ax.set_title(NAMES[c] + corpus)
    ax.set(ylim=(0, 0.9), xlabel="Round" if c.startswith("t3") else "Epoch")
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
fig.supylabel("Validation score", x=0.045, fontsize=8, color=INK2)
fig.legend(handles=[Line2D([], [], color=x, lw=1.6, label=f"split {i}") for i, x in enumerate((BLUE, ORANGE, AQUA))]
           + [Line2D([], [], color=INK2, marker="o", ms=6, mec="white", lw=0, label="selected epoch or round")],
           ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.905))
save(fig, "fig5_training_curves")
