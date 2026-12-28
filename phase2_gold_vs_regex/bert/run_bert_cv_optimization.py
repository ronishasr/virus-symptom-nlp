"""
BiomedBERT hyperparameter/design-fix pass -- an EXPLORATORY SECONDARY analysis on top
of the already-reported primary nested-CV result (see bert/run_bert_cv.py, which this
script does not modify and whose outputs it never touches). Approved design:
WHY THIS EXISTS: the abstract-input / main-text-derived-label proxy task itself is
intentional (the model learns "does the abstract predict main-text fever relevance",
not "does the abstract contain the word fever") and is NOT changed here. What this
script fixes is how BERT was tuned:
  1. warmup_steps=100 (fixed) could consume most/all of a 1-3 epoch run -> warmup_ratio.
  2. Epoch selection used raw eval_loss, not the actual objective -> Gold-val F1 at an
     optimal threshold, evaluated per epoch via a custom compute_metrics.
  3. Threshold selection rounded F1 mid-search and couldn't express all-positive/
     all-negative predictions -> full-precision search with np.nextafter boundaries.
  4. Every result was single-seed -> 3 seeds per (condition, fold, weighting), BOTH
     individual per-seed results AND a 3-seed ensemble are reported (neither replaces
     the other).
  5. Class weighting was applied unconditionally -> weighted and unweighted CE are run
     as two PRESPECIFIED PARALLEL arms; this script never compares their outer-test
     results to pick a "winner" (that would be outer-test-driven model selection).
  6. The selection stage was missing logging_strategy="epoch" (refit already had it).
  7. No visibility into abstracts exceeding BERT's 512-token limit -> audited once.
  8. Data integrity (pmid uniqueness, one role per fold, exactly-one outer-test
     appearance, duplicate/near-duplicate abstracts) is now checked explicitly.
  9. Every run configuration gets its own output directory; a unit is marked complete
     only after ALL of its output files have been appended, in a fixed order, with the
     diagnostics-CSV append LAST -- so a crash mid-unit is never mistaken for "done".
  10. This is a SECONDARY analysis. It does not replace the reported 2x2 table. See
      README_exploratory_analysis.md (written into --output-root) for the full framing.

LEARNING-RATE SELECTION IS STRICTLY PER (label_condition, outer_fold) -- never pooled
across folds. Pooling would let a paper that's outer_test in one fold influence the LR
decision via its role as inner_train/inner_val in another fold, breaking nested-CV
independence. The search itself: for each of --learning-rates, run ONE selection fit
(seed_idx=0's selection seed, UNWEIGHTED loss -- cheap, shared default, reused for both
weighting arms of that fold) using only that fold's own inner_train/inner_val. Winner =
highest inner_val Gold F1 at its optimal threshold; ties broken by the smaller LR. The
winning LR is then used for every seed and both weighting arms of that (condition, fold)
-- the seed_idx=0 unweighted fit from the search is reused directly (not rerun) as that
seed's unweighted-arm selection result.

Standalone, portable -- ships to the GPU machine together with run_bert_cv.py (both
files, same folder) in For GPU/bert_gpu_package_optimization.zip.

Results are written incrementally; re-running skips any (label_condition, outer_fold,
weighting, seed_idx) unit already complete in that weighting arm's bert_cv_diagnostics.csv.
"""

import argparse
import json
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, set_seed

from run_bert_cv import (
    BERT_CHECKPOINT, MAX_SEQ_LEN_BERT, BATCH_SIZE, SELECTION_MAX_EPOCHS, PATIENCE,
    MIN_EPOCH_FLOOR, compute_metrics, compute_class_weights, make_dataset, fresh_model,
    FloorEarlyStoppingCallback, bert_predict, append_csv, load_data, _EVAL_STRATEGY_KEY,
)

N_SEEDS = 3
DEFAULT_LEARNING_RATES = [1e-5, 2e-5, 3e-5]
DEFAULT_WARMUP_RATIO = 0.1  # matches the claude.ai v2 script's value (was 0.06)

# Disjoint from run_bert_cv.py's 21xx/22xx/23xx/24xx ranges so provenance stays
# unambiguous if both scripts' logs are ever compared side by side.
SEED_SELECTION_BASE = {"gold": 9000, "regex": 9200}
SEED_REFIT_BASE = {"gold": 9100, "regex": 9300}


def get_seed(stage, label_condition, outer_fold, seed_idx):
    base = (SEED_SELECTION_BASE if stage == "selection" else SEED_REFIT_BASE)[label_condition]
    return base + (outer_fold - 1) * (N_SEEDS + 1) + seed_idx  # +1 spacing keeps fold blocks non-overlapping


def softmax_np(logits):
    logits = np.asarray(logits, dtype=float)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def f1_unrounded(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def select_threshold_precise(probs, y_true_gold):
    """Item 3, corrected: full-precision F1 throughout the search (rounding happens only
    when a value is later written to a CSV, never here), and the candidate set can
    express all-positive/all-negative predictions via np.nextafter boundaries rather
    than a fixed epsilon (correct regardless of the probability scale)."""
    probs = np.asarray(probs, dtype=float)
    y_true_gold = np.asarray(y_true_gold)
    lo = np.nextafter(probs.min(), -np.inf)  # below every prob -> predicts all-positive
    hi = np.nextafter(probs.max(), np.inf)   # above every prob -> predicts all-negative
    candidates = sorted(set([lo, hi, 0.5] + probs.tolist()))
    f1s = [f1_unrounded(y_true_gold, (probs > th).astype(int)) for th in candidates]
    best_f1 = max(f1s)
    tied = [c for c, f in zip(candidates, f1s) if f == best_f1]
    selected = min(tied, key=lambda c: abs(c - 0.5))
    return selected, best_f1  # full precision -- caller rounds only at CSV-write time


def hf_eval_metrics(eval_pred):
    """Item 2: epoch selection targets Gold-val F1 at its optimal threshold, not raw
    eval_loss. eval_pred.label_ids are always the inner_val Gold labels (the eval
    dataset is built with Gold labels regardless of training label_condition)."""
    probs = softmax_np(eval_pred.predictions)[:, 1]
    _, best_f1 = select_threshold_precise(probs, eval_pred.label_ids)
    return {"f1_opt_threshold": best_f1}


class WeightedOrPlainLossTrainer(Trainer):
    """Item 5: class_weights=None falls back to plain unweighted CrossEntropyLoss --
    the unweighted arm is not "no loss function", it's ordinary CE."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def run_selection_fit_v2(tokenizer, train_texts, train_labels, val_texts, val_labels_gold,
                          weighting, learning_rate, warmup_ratio, seed, output_dir):
    set_seed(int(seed)); random.seed(int(seed)); np.random.seed(int(seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = fresh_model()
    train_ds = make_dataset(tokenizer, train_texts, train_labels, MAX_SEQ_LEN_BERT)
    val_ds = make_dataset(tokenizer, val_texts, val_labels_gold, MAX_SEQ_LEN_BERT)

    ta_kwargs = dict(
        output_dir=output_dir, num_train_epochs=int(SELECTION_MAX_EPOCHS),
        per_device_train_batch_size=int(BATCH_SIZE), per_device_eval_batch_size=int(BATCH_SIZE),
        weight_decay=0.01, warmup_ratio=float(warmup_ratio), learning_rate=float(learning_rate),
        lr_scheduler_type="linear",  # was the implicit default; explicit for reproducibility (matches v2)
        logging_dir=os.path.join(output_dir, "logs"), logging_strategy="epoch",  # item 6 -- was missing here
        seed=int(seed), report_to=[],
        # Raised from 2 to SELECTION_MAX_EPOCHS: every epoch's checkpoint must
        # survive on disk long enough for the floor-filtered best-epoch
        # reselection below to run (mirrors the same fix in run_bert_cv.py).
        save_total_limit=int(SELECTION_MAX_EPOCHS),
    )
    ta_kwargs[_EVAL_STRATEGY_KEY] = "epoch"
    ta_kwargs["save_strategy"] = "epoch"
    # load_best_model_at_end must stay True -- EarlyStoppingCallback asserts
    # this and needs metric_for_best_model/greater_is_better set to run its
    # patience logic at all. But its own "best" tracking ignores
    # MIN_EPOCH_FLOOR, same gap as run_bert_cv.py -- let it run as required,
    # then override trainer.model below with our own floor-filtered choice.
    ta_kwargs["load_best_model_at_end"] = True
    ta_kwargs["metric_for_best_model"] = "f1_opt_threshold"  # item 2 -- was eval_loss
    ta_kwargs["greater_is_better"] = True

    training_args = TrainingArguments(**ta_kwargs)
    class_weights_tensor = None
    if weighting == "weighted":
        cw = compute_class_weights(train_labels)
        class_weights_tensor = torch.tensor([cw["w0"], cw["w1"]], dtype=torch.float32)

    trainer = WeightedOrPlainLossTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        class_weights=class_weights_tensor, compute_metrics=hf_eval_metrics,
        callbacks=[FloorEarlyStoppingCallback(early_stopping_patience=int(PATIENCE), min_epoch_floor=MIN_EPOCH_FLOOR)],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    eval_rows = [r for r in trainer.state.log_history if "eval_f1_opt_threshold" in r]
    # Floor-filtered: only epoch >= MIN_EPOCH_FLOOR is eligible to be "best"
    # (mirrors run_bert_cv.py). SELECTION_MAX_EPOCHS >= MIN_EPOCH_FLOOR
    # guarantees at least one eligible row always exists.
    eligible_rows = [r for r in eval_rows if round(r["epoch"]) >= MIN_EPOCH_FLOOR]
    best_row = max(eligible_rows, key=lambda r: r["eval_f1_opt_threshold"])
    best_epoch = max(1, min(int(round(best_row["epoch"])), int(SELECTION_MAX_EPOCHS)))
    stopping_epoch = int(round(eval_rows[-1]["epoch"]))
    loss_curve = [
        {"epoch": int(round(r["epoch"])), "train_loss": r.get("loss"), "val_loss": r.get("eval_loss"),
         "val_f1_opt_threshold": r.get("eval_f1_opt_threshold")}
        for r in trainer.state.log_history if "loss" in r or "eval_loss" in r
    ]

    # trainer.model right now holds whatever load_best_model_at_end=True
    # auto-loaded -- HF's own floor-blind "best", NOT necessarily best_row's.
    # Override it with the actual floor-filtered best checkpoint, reloaded by
    # its step number (save_total_limit above was raised so every epoch's
    # checkpoint is still on disk to choose from).
    best_ckpt_dir = os.path.join(output_dir, f"checkpoint-{int(best_row['step'])}")
    best_model = AutoModelForSequenceClassification.from_pretrained(
        best_ckpt_dir, num_labels=2, id2label={0: "NO", 1: "YES"}, label2id={"NO": 0, "YES": 1}
    ).to(device)
    trainer.model = best_model

    val_preds = trainer.predict(val_ds)
    val_probs = softmax_np(val_preds.predictions)[:, 1]
    selected_threshold, gold_val_f1 = select_threshold_precise(val_probs, np.asarray(val_labels_gold))

    del trainer, model, best_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "device": device, "elapsed_seconds": elapsed, "best_epoch": best_epoch,
        "stopping_epoch": stopping_epoch, "min_eval_loss": float(best_row.get("eval_loss", float("nan"))),
        "loss_curve": loss_curve, "val_probs": val_probs,
        "selected_threshold": selected_threshold, "gold_val_f1": gold_val_f1,
        "learning_rate": learning_rate, "warmup_ratio": warmup_ratio, "weighting": weighting, "seed": seed,
    }


def run_refit_v2(tokenizer, train_texts, train_labels, n_epochs, weighting, learning_rate,
                  warmup_ratio, seed, output_dir):
    set_seed(int(seed)); random.seed(int(seed)); np.random.seed(int(seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # fresh from the pretrained checkpoint, not continued from selection
    model = fresh_model()
    train_ds = make_dataset(tokenizer, train_texts, train_labels, MAX_SEQ_LEN_BERT)

    ta_kwargs = dict(
        output_dir=output_dir, num_train_epochs=int(n_epochs),
        per_device_train_batch_size=int(BATCH_SIZE), per_device_eval_batch_size=int(BATCH_SIZE),
        weight_decay=0.01, warmup_ratio=float(warmup_ratio), learning_rate=float(learning_rate),
        lr_scheduler_type="linear",
        logging_dir=os.path.join(output_dir, "logs"), logging_strategy="epoch",
        seed=int(seed), report_to=[], save_total_limit=2,
    )
    ta_kwargs[_EVAL_STRATEGY_KEY] = "no"
    ta_kwargs["save_strategy"] = "no"

    training_args = TrainingArguments(**ta_kwargs)
    class_weights_tensor = None
    if weighting == "weighted":
        cw = compute_class_weights(train_labels)
        class_weights_tensor = torch.tensor([cw["w0"], cw["w1"]], dtype=torch.float32)

    trainer = WeightedOrPlainLossTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=None,
        class_weights=class_weights_tensor, callbacks=[],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    loss_curve = [
        {"epoch": int(round(r["epoch"])), "train_loss": r.get("loss"), "val_loss": None}
        for r in trainer.state.log_history if "loss" in r
    ]

    return {"device": device, "elapsed_seconds": elapsed, "loss_curve": loss_curve, "trainer": trainer}


# ============================================================================
# ITEM 8 -- DATA INTEGRITY CHECKS
# ============================================================================

def validate_data_integrity(full_data, nested):
    """Hard asserts for structural correctness (a violation means the fold assignment
    file itself is corrupt); a hard RAISE specifically when an exact-duplicate abstract
    straddles a fold's train/test boundary (real leakage for that fold); everything else
    (same-side exact duplicates, near-duplicates) is informational only -- near-dupes
    like a preprint/published pair can legitimately exist (documented known limitation,
    not something to silently drop)."""
    assert not full_data["pmid"].duplicated().any(), "duplicate pmid in full_data"

    role_counts = nested.groupby(["outer_fold", "pmid"]).size()
    assert (role_counts == 1).all(), "some pmid has more than one role row within an outer_fold"

    outer_test_counts = nested[nested["role"] == "outer_test"].groupby("pmid").size()
    assert len(outer_test_counts) == len(full_data), "not every pmid appears as outer_test in some fold"
    assert (outer_test_counts == 1).all(), "some pmid is outer_test in more than one fold"

    norm_text = full_data["abstract"].astype(str).str.lower().str.split().str.join(" ")
    dup_groups = full_data.assign(_norm=norm_text).groupby("_norm")["pmid"].apply(list)
    exact_dup_groups = [g for g in dup_groups if len(g) > 1]

    role_lookup = nested.set_index(["outer_fold", "pmid"])["role"]
    folds = sorted(nested["outer_fold"].unique())
    leakage_pairs, same_side_dup_pairs = [], []
    for group in exact_dup_groups:
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                pmid_a, pmid_b = group[i], group[j]
                straddles = False
                for fold in folds:
                    role_a = role_lookup.get((fold, pmid_a))
                    role_b = role_lookup.get((fold, pmid_b))
                    if role_a is None or role_b is None or role_a == role_b:
                        continue
                    if role_a == "outer_test" or role_b == "outer_test":
                        straddles = True
                        break
                (leakage_pairs if straddles else same_side_dup_pairs).append((pmid_a, pmid_b))

    if leakage_pairs:
        raise RuntimeError(
            "Exact-duplicate abstracts straddle a fold's train/outer_test boundary -- "
            f"real leakage, halting: {leakage_pairs}"
        )

    # Near-duplicates: 5-word shingle Jaccard > 0.9, with a length-ratio prefilter
    # (Jaccard on shingles can't exceed ~min/max length ratio, so this is a safe cut,
    # not an approximation) to keep the ~180K-pair sweep over 600 abstracts fast.
    texts = full_data.set_index("pmid")["abstract"].astype(str).to_dict()
    words = {pmid: t.lower().split() for pmid, t in texts.items()}
    shingles = {pmid: set(tuple(w[i:i + 5]) for i in range(max(1, len(w) - 4))) for pmid, w in words.items()}
    lengths = {pmid: len(w) for pmid, w in words.items()}
    already_flagged = {frozenset(p) for p in leakage_pairs + same_side_dup_pairs}

    pmid_list = list(texts.keys())
    near_dup_pairs = []
    for i in range(len(pmid_list)):
        a = pmid_list[i]
        for j in range(i + 1, len(pmid_list)):
            b = pmid_list[j]
            la, lb = lengths[a], lengths[b]
            if la == 0 or lb == 0 or min(la, lb) / max(la, lb) < 0.5:
                continue
            if frozenset((a, b)) in already_flagged:
                continue
            sa, sb = shingles[a], shingles[b]
            union = len(sa | sb)
            if union == 0:
                continue
            jac = len(sa & sb) / union
            if jac > 0.9:
                near_dup_pairs.append((a, b, round(jac, 4)))

    print(f"Data integrity: pmid uniqueness OK, fold-role structure OK, "
          f"{len(same_side_dup_pairs)} same-side exact-duplicate pair(s), "
          f"{len(near_dup_pairs)} near-duplicate pair(s) (Jaccard>0.9) -- see data_integrity_report.csv.")
    return {"same_side_exact_duplicate_pairs": same_side_dup_pairs, "near_duplicate_pairs": near_dup_pairs}


def save_integrity_report(report, output_root):
    rows = [{"pmid_a": a, "pmid_b": b, "kind": "exact_duplicate_same_side", "jaccard": 1.0}
             for a, b in report["same_side_exact_duplicate_pairs"]]
    rows += [{"pmid_a": a, "pmid_b": b, "kind": "near_duplicate", "jaccard": j}
              for a, b, j in report["near_duplicate_pairs"]]
    pd.DataFrame(rows, columns=["pmid_a", "pmid_b", "kind", "jaccard"]).to_csv(
        os.path.join(output_root, "data_integrity_report.csv"), index=False
    )


# ============================================================================
# ITEM 7 -- ABSTRACT TRUNCATION AUDIT
# ============================================================================

def audit_abstract_lengths(tokenizer, full_data, output_root):
    rows = []
    for pmid, text in zip(full_data["pmid"], full_data["abstract"]):
        n_tokens = len(tokenizer(str(text), truncation=False)["input_ids"])
        rows.append({"pmid": pmid, "token_length": n_tokens, "truncated": n_tokens > MAX_SEQ_LEN_BERT})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_root, "abstract_length_audit.csv"), index=False)
    n_trunc = int(df["truncated"].sum())
    print(f"Abstract length audit: {n_trunc}/{len(df)} ({100 * n_trunc / len(df):.1f}%) "
          f"exceed {MAX_SEQ_LEN_BERT} tokens -> output/.../abstract_length_audit.csv")
    return df


# ============================================================================
# RESUME HELPERS
# ============================================================================

def already_done_seed(wdir, label_condition, outer_fold, seed_idx):
    path = os.path.join(wdir, "bert_cv_diagnostics.csv")
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    return ((df["label_condition"] == label_condition) & (df["outer_fold"] == outer_fold)
             & (df["seed_idx"] == seed_idx)).any()


def already_done_ensemble(wdir, label_condition, outer_fold):
    path = os.path.join(wdir, "bert_ensemble_diagnostics.csv")
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    return ((df["label_condition"] == label_condition) & (df["outer_fold"] == outer_fold)).any()


def purge_unit_rows(path, label_condition, outer_fold, weighting, seed_idx):
    """A unit that isn't already_done_seed() is about to be (re)computed and its rows
    (re)appended to inner_val/loss/oof files. If a PRIOR attempt crashed after appending
    some of those rows but before the diagnostics row landed (the thing that marks a
    unit done), those stale rows are still sitting in the file -- without this, redoing
    the unit would duplicate them, which for oof/inner_val skews the seed-ensemble mean
    toward whichever seed got redone. Called before every (re)write, no-op if clean."""
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    mask = ((df["label_condition"] == label_condition) & (df["outer_fold"] == outer_fold)
            & (df["weighting"] == weighting) & (df["seed_idx"] == seed_idx))
    if mask.any():
        df[~mask].to_csv(path, index=False)


README_TEXT = """# BERT hyperparameter/design fixes -- exploratory secondary analysis

This is a SECONDARY optimization analysis, run after the primary nested-CV result
(`output/Run3_New_Maxlen400/model_comparison_results.xlsx`,
`fever_detection_partial_report.html`) was already computed, verified, and written up.
That primary result stands as-is and is not replaced by anything here.

What this answers: whether the primary BERT numbers were limited by an unfixed
learning-rate schedule, loss-based (rather than F1-based) epoch selection, imprecise
thresholding, single-seed noise, or an unexamined class-weighting choice. See the
docstring of `bert/run_bert_cv_optimization.py` for the full list of what changed and
why.

What this is NOT: a replacement for the reported 2x2 table, or a claim that any
winning configuration found here has been confirmed on an independent test set (no
such set currently exists -- that confirmation is a suggested next step, not attempted
here).

Weighted and unweighted cross-entropy are reported as two prespecified parallel arms.
Neither is declared "the winner" by this script -- that would be outer-test-driven
model selection. Individual per-seed BERT runs and the 3-seed ensemble are both
reported; the ensemble does not replace or hide the per-seed numbers.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold-csv", default="CoV_Fever_GoldenLabels.csv")
    parser.add_argument("--regex-csv", default="CoV_Fever_RegexLabels_600.csv")
    parser.add_argument("--fold-csv", default="fever_nested_cv_assignment.csv")
    parser.add_argument("--output-root", default=os.path.join("output", "Run2_Bert_optimization"))
    parser.add_argument("--learning-rates", default=",".join(str(x) for x in DEFAULT_LEARNING_RATES))
    parser.add_argument("--warmup-ratio", type=float, default=DEFAULT_WARMUP_RATIO)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--weighting-modes", default="weighted,unweighted")
    parser.add_argument("--label-conditions", default="gold,regex")
    parser.add_argument("--outer-folds", default="1-5")
    parser.add_argument("--keep-models", action="store_true",
                         help="keep refit model weights on disk (default: discard after prediction -- "
                              "this is an exploratory sweep, not the artifact-producing run; "
                              "~24GB across the full grid if kept)")
    args = parser.parse_args()

    label_conditions = args.label_conditions.split(",")
    weighting_modes = args.weighting_modes.split(",")
    learning_rates = [float(x) for x in args.learning_rates.split(",")]
    n_seeds = args.n_seeds

    fold_list = []
    for part in args.outer_folds.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            fold_list.extend(range(int(lo), int(hi) + 1))
        else:
            fold_list.append(int(part))

    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("No GPU detected -- running on CPU (much slower, but produces identical results).")

    os.makedirs(args.output_root, exist_ok=True)
    full_root = os.path.join(args.output_root, "full")
    os.makedirs(full_root, exist_ok=True)
    weighting_dirs = {w: os.path.join(full_root, f"{w}_seeds{n_seeds}") for w in weighting_modes}
    for d in weighting_dirs.values():
        os.makedirs(d, exist_ok=True)

    readme_path = os.path.join(args.output_root, "README_exploratory_analysis.md")
    if not os.path.exists(readme_path):
        with open(readme_path, "w") as f:
            f.write(README_TEXT)

    full_data, nested = load_data(args)
    integrity = validate_data_integrity(full_data, nested)
    save_integrity_report(integrity, args.output_root)

    tokenizer = AutoTokenizer.from_pretrained(BERT_CHECKPOINT)
    audit_abstract_lengths(tokenizer, full_data, args.output_root)

    lr_search_log_path = os.path.join(full_root, "lr_search_log.csv")

    for label_condition in label_conditions:
        own_col = "gold_label" if label_condition == "gold" else "regex_label"
        print(f"\n========== BERT-OPT ARM: {label_condition.upper()} labels ==========")

        for i in fold_list:
            # Skip the whole fold only if EVERY weighting arm's seeds AND ensemble are
            # already done -- checking seeds alone would wrongly skip a fold where a
            # prior run crashed after the last seed's diagnostics row but before the
            # ensemble step ran, silently leaving that ensemble row missing forever.
            fully_done = all(
                already_done_seed(weighting_dirs[w], label_condition, i, s)
                for w in weighting_modes for s in range(n_seeds)
            ) and all(
                already_done_ensemble(weighting_dirs[w], label_condition, i) for w in weighting_modes
            )
            if fully_done:
                print(f"  [{label_condition.upper()}] outer_fold {i} -- fully done, skipping.")
                continue

            rows_i = full_data.merge(nested[nested["outer_fold"] == i][["pmid", "role"]], on="pmid")
            assert len(rows_i) == 600
            inner_train = rows_i[rows_i["role"] == "inner_train"].reset_index(drop=True)
            inner_val = rows_i[rows_i["role"] == "inner_val"].reset_index(drop=True)
            outer_test = rows_i[rows_i["role"] == "outer_test"].reset_index(drop=True)
            outer_train_pool = rows_i[rows_i["role"] != "outer_test"].reset_index(drop=True)

            # ---------------- PER-FOLD LR SEARCH (unweighted, seed_idx=0) ----------------
            seed0_sel = get_seed("selection", label_condition, i, 0)
            lr_fits = {}
            lr_log_rows = []
            for lr in learning_rates:
                sel_dir = os.path.join(full_root, "_lr_search_tmp", f"{label_condition}_fold{i}_lr{lr}")
                shutil.rmtree(sel_dir, ignore_errors=True)
                res = run_selection_fit_v2(
                    tokenizer, inner_train["abstract"].tolist(), inner_train[own_col].tolist(),
                    inner_val["abstract"].tolist(), inner_val["gold_label"].tolist(),
                    weighting="unweighted", learning_rate=lr, warmup_ratio=args.warmup_ratio,
                    seed=seed0_sel, output_dir=sel_dir,
                )
                shutil.rmtree(sel_dir, ignore_errors=True)
                lr_fits[lr] = res
                lr_log_rows.append({
                    "label_condition": label_condition, "outer_fold": i, "learning_rate": lr,
                    "seed": seed0_sel, "best_epoch": res["best_epoch"],
                    "gold_val_f1": round(res["gold_val_f1"], 4), "is_winner": False,
                })

            best_f1 = max(r["gold_val_f1"] for r in lr_fits.values())
            tied_lrs = [lr for lr, r in lr_fits.items() if r["gold_val_f1"] == best_f1]
            winner_lr = min(tied_lrs)  # tie-break: smaller LR
            for row in lr_log_rows:
                if row["learning_rate"] == winner_lr:
                    row["is_winner"] = True
            append_csv(lr_search_log_path, pd.DataFrame(lr_log_rows))
            print(f"  [{label_condition.upper()}] outer_fold {i} -- LR search winner: {winner_lr} "
                  f"(gold_val_f1={best_f1:.4f})")

            # ---------------- WEIGHTED / UNWEIGHTED PARALLEL ARMS ----------------
            for weighting in weighting_modes:
                wdir = weighting_dirs[weighting]
                diagnostics_path = os.path.join(wdir, "bert_cv_diagnostics.csv")
                loss_curves_path = os.path.join(wdir, "bert_loss_curves.csv")
                oof_path = os.path.join(wdir, "bert_oof_predictions.csv")
                inner_val_path = os.path.join(wdir, "bert_inner_val_predictions.csv")

                any_seed_recomputed = False
                for seed_idx in range(n_seeds):
                    if already_done_seed(wdir, label_condition, i, seed_idx):
                        print(f"    [{weighting}] outer_fold {i} seed {seed_idx} -- already done, skipping.")
                        continue
                    any_seed_recomputed = True

                    sel_seed = get_seed("selection", label_condition, i, seed_idx)
                    refit_seed = get_seed("refit", label_condition, i, seed_idx)

                    if weighting == "unweighted" and seed_idx == 0:
                        res_sel = lr_fits[winner_lr]  # reuse -- same config, no need to rerun
                    else:
                        sel_dir = os.path.join(wdir, "_tmp", f"{label_condition}_fold{i}_seed{seed_idx}_selection")
                        shutil.rmtree(sel_dir, ignore_errors=True)
                        res_sel = run_selection_fit_v2(
                            tokenizer, inner_train["abstract"].tolist(), inner_train[own_col].tolist(),
                            inner_val["abstract"].tolist(), inner_val["gold_label"].tolist(),
                            weighting=weighting, learning_rate=winner_lr, warmup_ratio=args.warmup_ratio,
                            seed=sel_seed, output_dir=sel_dir,
                        )
                        shutil.rmtree(sel_dir, ignore_errors=True)

                    refit_dir = os.path.join(wdir, "models", label_condition, f"outer_fold_{i}_seed{seed_idx}")
                    res_refit = run_refit_v2(
                        tokenizer, outer_train_pool["abstract"].tolist(), outer_train_pool[own_col].tolist(),
                        res_sel["best_epoch"], weighting, winner_lr, args.warmup_ratio, refit_seed, refit_dir,
                    )

                    outer_test_prob = bert_predict(res_refit["trainer"], tokenizer, outer_test["abstract"].tolist())
                    pred_selected = (outer_test_prob > res_sel["selected_threshold"]).astype(int)
                    pred_at_05 = (outer_test_prob > 0.5).astype(int)
                    m_sel = compute_metrics(outer_test["gold_label"], pred_selected)
                    m_05 = compute_metrics(outer_test["gold_label"], pred_at_05)

                    print(f"    [{weighting}] outer_fold {i} seed {seed_idx} -- lr={winner_lr} "
                          f"best_epoch={res_sel['best_epoch']} outer-test f1={m_sel['f1']} (f1@0.5={m_05['f1']})")

                    # Write order matters for resume-safety: inner_val preds, loss curves,
                    # and oof preds all land BEFORE the diagnostics row. already_done_seed()
                    # only checks diagnostics, so "done" now genuinely implies every other
                    # file already has this unit's data too. purge first in case a prior
                    # crash left stale rows from an incomplete attempt at this same unit.
                    for p in (inner_val_path, loss_curves_path, oof_path):
                        purge_unit_rows(p, label_condition, i, weighting, seed_idx)

                    inner_val_rows = pd.DataFrame({
                        "pmid": inner_val["pmid"].values, "label_condition": label_condition,
                        "outer_fold": i, "weighting": weighting, "seed_idx": seed_idx,
                        "gold_label": inner_val["gold_label"].values,
                        "pred_prob": np.round(res_sel["val_probs"], 6),
                    })
                    append_csv(inner_val_path, inner_val_rows)

                    sel_curve = pd.DataFrame(res_sel["loss_curve"]); sel_curve.insert(0, "stage", "selection")
                    refit_curve = pd.DataFrame(res_refit["loss_curve"]); refit_curve.insert(0, "stage", "refit")
                    loss_rows = pd.concat([sel_curve, refit_curve], ignore_index=True)
                    loss_rows.insert(0, "seed_idx", seed_idx)
                    loss_rows.insert(0, "outer_fold", i)
                    loss_rows.insert(0, "weighting", weighting)
                    loss_rows.insert(0, "label_condition", label_condition)
                    append_csv(loss_curves_path, loss_rows)

                    oof_rows = pd.DataFrame({
                        "pmid": outer_test["pmid"].values, "label_condition": label_condition,
                        "outer_fold": i, "weighting": weighting, "seed_idx": seed_idx,
                        "gold_label": outer_test["gold_label"].values,
                        "pred_prob": np.round(outer_test_prob, 6), "pred_label": pred_selected,
                        "threshold_used": res_sel["selected_threshold"], "pred_label_at_05": pred_at_05,
                    })
                    append_csv(oof_path, oof_rows)

                    diag_row = pd.DataFrame([{
                        "arm": "BERT-OPT", "label_condition": label_condition, "outer_fold": i,
                        "weighting": weighting, "seed_idx": seed_idx,
                        "learning_rate": winner_lr, "warmup_ratio": args.warmup_ratio,
                        "selection_seed": sel_seed, "refit_seed": refit_seed,
                        "selection_n_train": len(inner_train), "selection_n_val": len(inner_val),
                        "refit_n_train": len(outer_train_pool),
                        "selection_best_epoch": res_sel["best_epoch"],
                        "selection_stopping_epoch": res_sel["stopping_epoch"],
                        "selection_min_gold_val_loss": round(res_sel["min_eval_loss"], 4),
                        "selected_threshold": round(res_sel["selected_threshold"], 4),
                        "threshold_selection_gold_val_f1": round(res_sel["gold_val_f1"], 4),
                        "accuracy": m_sel["accuracy"], "precision": m_sel["precision"], "recall": m_sel["recall"],
                        "specificity": m_sel["specificity"], "f1": m_sel["f1"],
                        "TP": m_sel["TP"], "FP": m_sel["FP"], "TN": m_sel["TN"], "FN": m_sel["FN"],
                        "accuracy_at_05": m_05["accuracy"], "precision_at_05": m_05["precision"],
                        "recall_at_05": m_05["recall"], "specificity_at_05": m_05["specificity"],
                        "f1_at_05": m_05["f1"],
                        "elapsed_seconds_selection": round(res_sel["elapsed_seconds"], 1),
                        "elapsed_seconds_refit": round(res_refit["elapsed_seconds"], 1),
                        "device": res_refit["device"],
                    }])
                    append_csv(diagnostics_path, diag_row)  # LAST -- marks the unit complete

                    del res_refit["trainer"]
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if not args.keep_models:
                        shutil.rmtree(refit_dir, ignore_errors=True)

                # ---------------- ENSEMBLE (3 seeds -> one prediction per paper) ----------------
                # any_seed_recomputed guards a stale-ensemble edge case: if a unit that had
                # already contributed to a *previously computed* ensemble gets redone here
                # (e.g. a diagnostics row was lost/corrupted after the ensemble already ran),
                # the ensemble must be recomputed too -- otherwise it silently keeps averaging
                # in the old seed's predictions instead of the freshly recomputed ones.
                if already_done_ensemble(wdir, label_condition, i) and not any_seed_recomputed:
                    print(f"    [{weighting}] outer_fold {i} -- ensemble already done, skipping.")
                    continue

                inner_val_df = pd.read_csv(inner_val_path)
                inner_val_df = inner_val_df[(inner_val_df["label_condition"] == label_condition)
                                             & (inner_val_df["outer_fold"] == i)]
                assert inner_val_df["seed_idx"].nunique() == n_seeds
                ens_val = inner_val_df.groupby("pmid").agg(gold_label=("gold_label", "first"),
                                                             pred_prob=("pred_prob", "mean")).reset_index()
                ens_threshold, ens_val_f1 = select_threshold_precise(
                    ens_val["pred_prob"].to_numpy(), ens_val["gold_label"].to_numpy()
                )

                oof_df = pd.read_csv(oof_path)
                oof_df = oof_df[(oof_df["label_condition"] == label_condition) & (oof_df["outer_fold"] == i)]
                assert oof_df["seed_idx"].nunique() == n_seeds
                ens_test = oof_df.groupby("pmid").agg(gold_label=("gold_label", "first"),
                                                        pred_prob=("pred_prob", "mean")).reset_index()
                ens_pred_selected = (ens_test["pred_prob"] > ens_threshold).astype(int)
                ens_pred_at_05 = (ens_test["pred_prob"] > 0.5).astype(int)
                m_ens_sel = compute_metrics(ens_test["gold_label"], ens_pred_selected)
                m_ens_05 = compute_metrics(ens_test["gold_label"], ens_pred_at_05)

                print(f"    [{weighting}] outer_fold {i} -- 3-seed ENSEMBLE outer-test f1={m_ens_sel['f1']} "
                      f"(f1@0.5={m_ens_05['f1']}, inner_val ensemble f1={ens_val_f1:.4f})")

                ensemble_diag_path = os.path.join(wdir, "bert_ensemble_diagnostics.csv")
                ensemble_oof_path = os.path.join(wdir, "bert_ensemble_oof_predictions.csv")
                if any_seed_recomputed:
                    # A stale ensemble row from before the seed redo may already be sitting
                    # in these files (see the any_seed_recomputed guard above) -- drop it so
                    # the fresh row below replaces it instead of duplicating it.
                    for p in (ensemble_diag_path, ensemble_oof_path):
                        if os.path.exists(p):
                            df = pd.read_csv(p)
                            mask = (df["label_condition"] == label_condition) & (df["outer_fold"] == i)
                            if mask.any():
                                df[~mask].to_csv(p, index=False)

                append_csv(ensemble_oof_path, pd.DataFrame({
                    "pmid": ens_test["pmid"].values, "label_condition": label_condition, "outer_fold": i,
                    "gold_label": ens_test["gold_label"].values,
                    "pred_prob": np.round(ens_test["pred_prob"].values, 6), "pred_label": ens_pred_selected,
                    "threshold_used": ens_threshold, "pred_label_at_05": ens_pred_at_05,
                }))
                append_csv(ensemble_diag_path, pd.DataFrame([{
                    "arm": "BERT-OPT-ENSEMBLE", "label_condition": label_condition, "outer_fold": i,
                    "weighting": weighting, "n_seeds": n_seeds, "learning_rate": winner_lr,
                    "ensemble_threshold": round(ens_threshold, 4), "ensemble_inner_val_f1": round(ens_val_f1, 4),
                    "accuracy": m_ens_sel["accuracy"], "precision": m_ens_sel["precision"],
                    "recall": m_ens_sel["recall"], "specificity": m_ens_sel["specificity"], "f1": m_ens_sel["f1"],
                    "TP": m_ens_sel["TP"], "FP": m_ens_sel["FP"], "TN": m_ens_sel["TN"], "FN": m_ens_sel["FN"],
                    "accuracy_at_05": m_ens_05["accuracy"], "precision_at_05": m_ens_05["precision"],
                    "recall_at_05": m_ens_05["recall"], "specificity_at_05": m_ens_05["specificity"],
                    "f1_at_05": m_ens_05["f1"],
                }]))

    # ---------------- RUN METADATA (per weighting arm) ----------------
    for weighting, wdir in weighting_dirs.items():
        meta_path = os.path.join(wdir, "bert_run_metadata.json")
        if not os.path.exists(meta_path):
            with open(meta_path, "w") as f:
                json.dump({
                    "bert_checkpoint": BERT_CHECKPOINT,
                    "transformers_version": __import__("transformers").__version__,
                    "torch_version": torch.__version__,
                    "weighting": weighting, "n_seeds": n_seeds, "warmup_ratio": args.warmup_ratio,
                    "learning_rates_searched": learning_rates,
                    "lr_selection_rule": "per (label_condition, outer_fold), highest inner_val Gold "
                                          "F1-at-optimal-threshold from a seed0/unweighted selection fit; "
                                          "ties broken by the smaller learning rate",
                    "seed_scheme": "get_seed(stage, label_condition, outer_fold, seed_idx) -- see module source",
                    "epoch_selection_rule": "argmax inner_val Gold F1 at its optimal threshold (not eval_loss)",
                    "threshold_selection_rule": "full-precision argmax F1 over unique inner_val probabilities "
                                                 "plus np.nextafter all-positive/all-negative boundaries and 0.5, "
                                                 "ties -> closest to 0.5",
                    "ensemble_rule": "mean of 3 seeds' inner_val probs -> threshold selected on that mean -> "
                                     "applied to mean of 3 seeds' outer_test probs",
                    "run_started": pd.Timestamp.now().isoformat(),
                }, f, indent=2)

    print("\nDONE: BERT optimization sweep complete. Copy back to the local machine: "
          f"{args.output_root}/")


if __name__ == "__main__":
    main()
