"""Regenerates the one README figure that is not produced by the R scripts.

Every other figure in this repository comes from the ggplot scripts under each
phase's R/figures/ folder. This one exists because no thesis figure compares the
four trained conditions against the untrained keyword rule, which is the
headline result. It reads only committed files and recomputes each value from
the stored per-paper predictions rather than from any summary table.

    python3 figures/make_readme_figures.py
"""
import csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
INK, GRID = "#1a1a1a", "#d8d8d8"


def rows(path):
    with open(ROOT / path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def f1(data, truth_col, pred_col):
    tp = fp = fn = 0
    for r in data:
        y, h = int(r[truth_col]), int(r[pred_col])
        tp += y & h; fp += (1 - y) & h; fn += y & (1 - h)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def main():
    oof = rows("phase2_gold_vs_regex/output/oof_predictions.csv")
    gold = rows("phase2_gold_vs_regex/data/CoV_Fever_GoldenLabels_notext.csv")

    bars = [
        ("CNN\nGold labels",         f1(oof, "gold_label", "cnn_gold_pred_label"),   False),
        ("CNN\nRegex labels",        f1(oof, "gold_label", "cnn_regex_pred_label"),  False),
        ("BiomedBERT\nGold labels",  f1(oof, "gold_label", "bert_gold_pred_label"),  False),
        ("BiomedBERT\nRegex labels", f1(oof, "gold_label", "bert_regex_pred_label"), False),
        ("Regex rule\n(untrained)",
         f1(gold, "Fever_MainText_Gold", "Fever_MainText_Regex"), True),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (label, value, is_baseline) in enumerate(bars):
        ax.bar(i, value, width=0.62,
               color="#e8c4a0" if is_baseline else "#b9c6d6",
               edgecolor=INK, linewidth=0.9, hatch="//" if is_baseline else "")
        ax.text(i, value - 0.009, f"{value:.3f}", ha="center", va="top",
                fontsize=10, color=INK)

    ax.axhline(bars[-1][1], color="#c8894a", linestyle="--", linewidth=1.1, zorder=0)
    ax.text(-0.46, bars[-1][1] + 0.004, "keyword-rule baseline",
            fontsize=8.5, color="#a06a33", va="bottom")
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9.5)
    ax.set_ylabel("Pooled $F_1$ against gold labels", fontsize=10.5)
    ax.set_ylim(0.70, 0.90)
    ax.set_title("No trained model beats the keyword rule it was meant to improve on",
                 fontsize=11.5, color=INK, pad=12)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.01, 0.015,
             "600 SARS-CoV-2 papers, 5-fold nested cross-validation, pooled out-of-fold predictions.",
             fontsize=8, color="#5a5a5a")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(ROOT / "figures/phase2_f1_vs_baseline.png", dpi=200)
    print("wrote figures/phase2_f1_vs_baseline.png")


if __name__ == "__main__":
    main()
