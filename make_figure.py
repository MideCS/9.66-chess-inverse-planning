"""Results figure for the write-up, from the memo held-out run.

    python make_figure.py results/memo_heldout_stockfish.json results/figures/results
writes results/figures/results.png (300 dpi) and .pdf
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "results/memo_heldout_stockfish.json"
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/figures/results")
d = json.load(open(src))
R, C = d["results"], d["comparisons"]
eng = d.get("engine", "Stockfish")

GREY, DARK, ACCENT = "#9a9a9a", "#333333", "#1f6fd1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": DARK, "axes.labelcolor": DARK,
                     "xtick.color": DARK, "ytick.color": DARK})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.75})

# ----- A: test error as more history is used -----
ks = sorted(int(k[2:]) for k in R if k.startswith("k="))
a.plot(ks, [R[f"k={k}"]["nll"] for k in ks], "-o", color=ACCENT, ms=3.5, lw=1.4, zorder=3)
refs = [(eng, R["engine"]["nll"]), ("Fixed blend", R["blend"]["nll"]),
        ("Sticky goals (fitted h)", R["sticky"]["nll"])]
for name, v in refs:
    a.axhline(v, color=GREY, lw=0.9, ls="--", zorder=1)
    a.text(10.1, v + 0.004, f"{name} {v:.2f}", va="bottom", ha="right", color=DARK, fontsize=7)
a.text(0.3, R["k=0"]["nll"] - 0.012, "goal model,\nlast k moves", color=ACCENT, fontsize=7, va="top")
a.set_xlabel("k = previous moves used to infer the goal")
a.set_ylabel("Test NLL per move (lower is better)")
a.set_xticks(ks[::2])
a.set_xlim(-0.4, 10.2)
a.set_title("A   More history does not help", loc="left", fontsize=9, fontweight="bold", color=DARK)

# ----- B: key comparisons with 95% CIs -----
rows = [("sticky vs engine", f"Goals vs {eng}"),
        ("sticky+q vs engine", f"Goals + quality vs {eng}"),
        ("sticky vs blend", "Goals vs fixed blend"),
        ("sticky vs blend (off-engine)", "Goals vs fixed blend,\noff-engine moves"),
        ("sticky+q vs blend+q", "Goals + quality vs\nblend + quality"),
        ("sticky vs k=0", "Sticky history vs\nno history")]
for i, (key, label) in enumerate(rows):
    g, (lo, hi) = C[key]["gain"], C[key]["ci"]
    col = ACCENT if lo > 0 else GREY
    y = len(rows) - 1 - i
    b.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
    b.plot(g, y, "o", color=col, ms=5)
    txt = "0.00" if abs(g) < 0.005 else f"{g:+.2f}".replace("-", "\u2212")
    b.text(0.47, y, txt, va="center", ha="right", fontsize=7, color=DARK)
b.axvline(0, color=DARK, lw=0.8)
b.set_yticks(range(len(rows)))
b.set_yticklabels([r[1] for r in rows][::-1], fontsize=7)
b.tick_params(axis="y", length=0)
b.spines["left"].set_visible(False)
b.set_xlim(-0.45, 0.47)
b.set_xlabel("Gain in log-likelihood, nats per move\n(> 0: first model better; 95% CI by game)")
b.set_title("B   Model comparisons", loc="left", fontsize=9, fontweight="bold", color=DARK)

out.parent.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"wrote {out}.png and .pdf")
