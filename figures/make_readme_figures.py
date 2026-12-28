"""Regenerates the two figures shown in README.md.

Reads only committed result files; computes every number from the stored
per-paper predictions rather than from any summary table.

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


def prf(data, truth_col, pred_col):
    """Precision, recall, specificity and F1 from 0/1 columns."""
    tp = fp = fn = tn = 0
    for r in data:
        y, h = int(r[truth_col]), int(r[pred_col])
        tp += y & h; fp += (1 - y) & h; fn += y & (1 - h); tn += (1 - y) & (1 - h)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return dict(precision=precision, recall=recall,
                specificity=tn / (tn + fp),
                f1=2 * precision * recall / (precision + recall))


def figure_one():
    """Phase 2: pooled F1 of the four trained conditions vs the regex rule."""
    oof = rows("phase2_gold_vs_regex/output/oof_predictions.csv")
    gold = rows("phase2_gold_vs_regex/data/CoV_Fever_GoldenLabels_notext.csv")

    bars = [
        ("CNN\nGold labels",        prf(oof, "gold_label", "cnn_gold_pred_label")["f1"],   False),
        ("CNN\nRegex labels",       prf(oof, "gold_label", "cnn_regex_pred_label")["f1"],  False),
        ("BiomedBERT\nGold labels", prf(oof, "gold_label", "bert_gold_pred_label")["f1"],  False),
        ("BiomedBERT\nRegex labels",prf(oof, "gold_label", "bert_regex_pred_label")["f1"], False),
        ("Regex rule\n(untrained)", prf(gold, "Fever_MainText_Gold", "Fever_MainText_Regex")["f1"], True),
    ]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (label, value, is_baseline) in enumerate(bars):
        ax.bar(i, value, width=0.62,
               color="#b9c6d6" if not is_baseline else "#e8c4a0",
               edgecolor=INK, linewidth=0.9,
               hatch="" if not is_baseline else "//")
        ax.text(i, value - 0.009, f"{value:.3f}", ha="center", va="top",
                fontsize=10, color=INK)

    ax.axhline(bars[-1][1], color="#c8894a", linestyle="--", linewidth=1.1, zorder=0)
    ax.text(-0.46, bars[-1][1] + 0.004, "keyword-rule baseline", fontsize=8.5,
            color="#a06a33", va="bottom")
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


def figure_two():
    """Cross-virus: zero-shot transfer vs training on several coronaviruses."""
    tbl = {r["virus"]: r for r in
           rows("phase1_abstract_classifier/output/cross_virus/combined_model_final/comparison_table.csv")}
    viruses = ["MERS-CoV", "HCoV-HKU1", "COMBINED"]
    names = ["MERS-CoV", "HCoV-HKU1", "Both"]

    metrics = [("$F_1$", "F1"), ("Recall", "Recall"), ("Specificity", "Specificity")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.9), sharey=True)
    for ax, (pretty, key) in zip(axes, metrics):
        zs = [float(tbl[v][f"{key}_zero_shot"]) for v in viruses]
        jt = [float(tbl[v][f"{key}_joint"]) for v in viruses]
        x = range(len(viruses))
        ax.bar([i - 0.19 for i in x], zs, width=0.36, label="Zero-shot",
               color="#cfcfcf", edgecolor=INK, linewidth=0.8)
        ax.bar([i + 0.19 for i in x], jt, width=0.36, label="Trained on several",
               color="#9fb3c8", edgecolor=INK, linewidth=0.8)
        ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=9)
        ax.set_title(pretty, fontsize=10.5, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.7); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Score on held-out target-virus papers", fontsize=10)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Specificity is what cross-virus training buys, and recall is what it costs",
                 fontsize=11.5, color=INK, y=1.0)
    fig.text(0.01, 0.015,
             "Identical held-out papers in both arms (n = 154). Zero-shot model frozen from Phase 1.",
             fontsize=8, color="#5a5a5a")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(ROOT / "figures/cross_virus_transfer.png", dpi=200)
    print("wrote figures/cross_virus_transfer.png")


if __name__ == "__main__":
    figure_one()
    figure_two()
