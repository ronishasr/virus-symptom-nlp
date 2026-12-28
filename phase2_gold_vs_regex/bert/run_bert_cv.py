"""
BiomedBERT (formerly named PubMedBERT on Hugging Face) arm of the nested-CV
gold-vs-regex comparison. See the approved plan:
Standalone, portable script -- plain `python run_bert_cv.py`, no notebook-
specific calls. Run it on whatever GPU machine is available; it auto-detects
CUDA and falls back to CPU.

WHAT TO COPY TO THE GPU MACHINE (4 files, same folder by default):
  CoV_Fever_GoldenLabels.csv
  CoV_Fever_RegexLabels_600.csv
  fever_nested_cv_assignment.csv
  run_bert_cv.py (this file)
If the files live elsewhere, point at them individually: --gold-csv, --regex-csv,
--fold-csv (each defaults to the plain filename in the current directory).

Per (label_condition in {gold, regex}, outer_fold in 1..5):

  1. SELECTION FIT -- fine-tunes BiomedBERT (freshly loaded from the
     pretrained checkpoint) on 384 inner_train papers using the condition's
     OWN label; early-stops against 96 inner_val papers, ALWAYS scored with
     Gold labels regardless of training label (load_best_model_at_end=True,
     metric_for_best_model="eval_loss", greater_is_better=False); then
     sweeps decision thresholds against those same inner_val Gold
     predictions from the best checkpoint. Discarded afterward -- not saved.

  2. FINAL REFIT -- BiomedBERT freshly loaded from the SAME pretrained
     checkpoint again (never continued from the selection fit's fine-tuned
     weights) and fine-tuned on all 480 outer-training papers (inner_train +
     inner_val combined) using the condition's own label, for EXACTLY
     selection_best_epoch epochs, no early stopping, no validation split.
     This is the model that gets saved.

  3. OUTER EVAL -- the refit model scores the untouched 120-paper outer_test
     fold exactly once, blind, always against Gold. Scored both at the
     selected threshold (primary) and at a fixed 0.5 (sensitivity).

BiomedBERT uses its fixed pretrained tokenizer throughout -- nothing is ever
fit or adapted; only the CNN arm fits a vocabulary.

2 label conditions x 5 outer folds x 2 fits (selection + refit) = 20 BERT
model fits. Only the 10 refit models are saved.

Results are written INCREMENTALLY, one (label_condition, outer_fold) at a
time -- a crash partway through doesn't cost completed folds. Re-running the
script skips any (label_condition, outer_fold) already present in
bert_cv_diagnostics.csv.
"""

import argparse
import inspect
import json
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
    EarlyStoppingCallback, set_seed,
)
from datasets import Dataset

BERT_CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
MAX_SEQ_LEN_BERT = 512
BATCH_SIZE = 8
SELECTION_MAX_EPOCHS = 10
PATIENCE = 3
MIN_EPOCH_FLOOR = 3  # early stopping cannot trigger before this many epochs --
                      # mirrors the same fix applied to the CNN arm after 2/5 Gold
                      # folds there early-stopped at epoch 1-2, before the model had
                      # any real chance to start learning (val_loss still noise-level)
K = 5

# Distinct, documented seed ranges per stage x label condition -- deterministic,
# not tuned, recorded in bert_run_metadata.json. Disjoint from the CNN arm's
# seed ranges purely to keep provenance unambiguous in shared logs -- the two
# frameworks' RNGs aren't equivalent anyway, so there's no "paired
# stochasticity" to preserve.
SEEDS_SELECTION = {"gold": [2100 + i for i in range(K)], "regex": [2200 + i for i in range(K)]}
SEEDS_REFIT      = {"gold": [2300 + i for i in range(K)], "regex": [2400 + i for i in range(K)]}


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "accuracy": round((tp + tn) / (tp + tn + fp + fn), 4),
        "precision": round(precision, 4), "recall": round(recall, 4),
        "specificity": round(specificity, 4), "f1": round(f1, 4),
    }


def compute_class_weights(y):
    y = np.asarray(y)
    n = len(y); n1 = int((y == 1).sum()); n0 = n - n1
    return {"w0": n / (2 * n0), "w1": n / (2 * n1)}


def select_threshold(probs, y_true_gold):
    """Candidate thresholds = every unique predicted probability on inner_val,
    plus 0.5 explicitly (not a fixed grid). Selects the threshold maximizing
    F1 against Gold; ties broken by the candidate closest to 0.5."""
    candidates = sorted(set(list(probs) + [0.5]))
    f1s = []
    for th in candidates:
        pred = (probs > th).astype(int)
        f1s.append(compute_metrics(y_true_gold, pred)["f1"])
    f1s = np.array(f1s)
    best_f1 = f1s.max()
    tied = [c for c, f in zip(candidates, f1s) if f == best_f1]
    selected = min(tied, key=lambda c: abs(c - 0.5))
    return selected, best_f1


_ta_params = inspect.signature(TrainingArguments.__init__).parameters
_EVAL_STRATEGY_KEY = "eval_strategy" if "eval_strategy" in _ta_params else "evaluation_strategy"


class FloorEarlyStoppingCallback(EarlyStoppingCallback):
    """Same as EarlyStoppingCallback, except it does nothing at all (no patience
    counting, no stop signal) until `state.epoch >= min_epoch_floor`. This
    prevents stopping during a noisy opening phase before the model has had a
    fair chance to improve -- the underlying issue observed in the CNN arm."""

    def __init__(self, early_stopping_patience, min_epoch_floor, **kwargs):
        super().__init__(early_stopping_patience=early_stopping_patience, **kwargs)
        self.min_epoch_floor = min_epoch_floor

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if state.epoch is not None and state.epoch < self.min_epoch_floor:
            return control
        return super().on_evaluate(args, state, control, metrics=metrics, **kwargs)


class WeightedLossTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def make_dataset(tokenizer, texts, labels, max_len):
    enc = tokenizer(list(texts), truncation=True, padding=True, max_length=int(max_len))
    d = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    if labels is not None:
        d["labels"] = [int(v) for v in labels]
    return Dataset.from_dict(d)


def fresh_model():
    # Always loaded fresh from the pretrained checkpoint -- never continued
    # from another stage's fine-tuned weights.
    return AutoModelForSequenceClassification.from_pretrained(
        BERT_CHECKPOINT, num_labels=2, id2label={0: "NO", 1: "YES"}, label2id={"NO": 0, "YES": 1}
    )


def run_selection_fit(tokenizer, train_texts, train_labels, val_texts, val_labels_gold,
                       class_weights, seed, output_dir):
    set_seed(int(seed)); random.seed(int(seed)); np.random.seed(int(seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = fresh_model()
    train_ds = make_dataset(tokenizer, train_texts, train_labels, MAX_SEQ_LEN_BERT)
    val_ds = make_dataset(tokenizer, val_texts, val_labels_gold, MAX_SEQ_LEN_BERT)

    ta_kwargs = dict(
        output_dir=output_dir, num_train_epochs=int(SELECTION_MAX_EPOCHS),
        per_device_train_batch_size=int(BATCH_SIZE), per_device_eval_batch_size=int(BATCH_SIZE),
        weight_decay=0.01, warmup_steps=100, logging_dir=os.path.join(output_dir, "logs"),
        seed=int(seed), report_to=[],
        # Raised from 1 to SELECTION_MAX_EPOCHS: every epoch's checkpoint must
        # survive on disk until the floor-filtered best-epoch selection below
        # has run. The caller (main loop) rmtree's this whole directory right
        # after run_selection_fit() returns, so nothing lingers afterward.
        save_total_limit=int(SELECTION_MAX_EPOCHS),
    )
    ta_kwargs[_EVAL_STRATEGY_KEY] = "epoch"
    ta_kwargs["save_strategy"] = "epoch"
    # load_best_model_at_end must stay True -- transformers.EarlyStoppingCallback
    # (the parent of FloorEarlyStoppingCallback) asserts this at on_train_begin
    # and needs metric_for_best_model/greater_is_better set to run its patience
    # logic at all. BUT its own "best" tracking ignores MIN_EPOCH_FLOOR
    # entirely and can (and empirically did, in every one of the 10 primary
    # folds) settle on an epoch-1/epoch-2 checkpoint from the noisy opening
    # phase the floor exists to rule out. So: let it run as required, then
    # explicitly override trainer.model below with our own floor-filtered
    # choice instead of trusting what got auto-loaded here.
    ta_kwargs["load_best_model_at_end"] = True
    ta_kwargs["metric_for_best_model"] = "eval_loss"
    ta_kwargs["greater_is_better"] = False

    training_args = TrainingArguments(**ta_kwargs)
    weights_tensor = torch.tensor([class_weights["w0"], class_weights["w1"]], dtype=torch.float32)

    trainer = WeightedLossTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        class_weights=weights_tensor,
        callbacks=[FloorEarlyStoppingCallback(early_stopping_patience=int(PATIENCE), min_epoch_floor=MIN_EPOCH_FLOOR)],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    eval_rows = [r for r in trainer.state.log_history if "eval_loss" in r]
    # Floor-filtered: only epoch >= MIN_EPOCH_FLOOR is eligible to be "best",
    # mirroring what FloorEarlyStoppingCallback already enforces for stopping.
    # SELECTION_MAX_EPOCHS (10) >= MIN_EPOCH_FLOOR (3) guarantees at least one
    # eligible row always exists.
    eligible_rows = [r for r in eval_rows if round(r["epoch"]) >= MIN_EPOCH_FLOOR]
    best_row = min(eligible_rows, key=lambda r: r["eval_loss"])
    best_epoch = max(1, min(int(round(best_row["epoch"])), int(SELECTION_MAX_EPOCHS)))
    stopping_epoch = int(round(eval_rows[-1]["epoch"]))
    loss_curve = [
        {"epoch": int(round(r["epoch"])), "train_loss": r.get("loss"), "val_loss": r.get("eval_loss")}
        for r in trainer.state.log_history if "loss" in r or "eval_loss" in r
    ]

    # trainer.model right now holds whatever load_best_model_at_end=True
    # auto-loaded -- HF's own floor-blind "best" checkpoint, NOT necessarily
    # best_row's. Override it with the actual floor-filtered best checkpoint,
    # reloaded by its step number (save_total_limit above was raised so every
    # epoch's checkpoint is still on disk to choose from).
    best_ckpt_dir = os.path.join(output_dir, f"checkpoint-{int(best_row['step'])}")
    best_model = AutoModelForSequenceClassification.from_pretrained(
        best_ckpt_dir, num_labels=2, id2label={0: "NO", 1: "YES"}, label2id={"NO": 0, "YES": 1}
    ).to(device)
    trainer.model = best_model

    val_preds = trainer.predict(val_ds)
    val_probs = torch.softmax(torch.tensor(val_preds.predictions), dim=1)[:, 1].numpy()

    # This model is discarded (see module docstring) -- free it and its
    # optimizer/GPU state now rather than waiting on Python's GC, since the
    # very next step in the caller loads a second fresh model (the refit) in
    # the same process. Over 20 fits without this, VRAM use only grows.
    del trainer, model, best_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "device": device, "elapsed_seconds": elapsed, "best_epoch": best_epoch,
        "min_eval_loss": float(best_row["eval_loss"]), "stopping_epoch": stopping_epoch,
        "loss_curve": loss_curve, "val_probs": val_probs,
    }


def run_refit(tokenizer, train_texts, train_labels, n_epochs, class_weights, seed, output_dir):
    set_seed(int(seed)); random.seed(int(seed)); np.random.seed(int(seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = fresh_model()  # fresh from the pretrained checkpoint, not continued from selection
    train_ds = make_dataset(tokenizer, train_texts, train_labels, MAX_SEQ_LEN_BERT)

    ta_kwargs = dict(
        output_dir=output_dir, num_train_epochs=int(n_epochs),
        per_device_train_batch_size=int(BATCH_SIZE), per_device_eval_batch_size=int(BATCH_SIZE),
        weight_decay=0.01, warmup_steps=100, logging_dir=os.path.join(output_dir, "logs"),
        seed=int(seed), report_to=[], save_total_limit=1,
        logging_strategy="epoch",  # without this, default logging_steps (500) is never
                                    # reached at ~60 steps/epoch on 480 papers -- refit's
                                    # loss curve was silently empty for every fold until
                                    # this was added; doesn't affect training itself
    )
    ta_kwargs[_EVAL_STRATEGY_KEY] = "no"
    ta_kwargs["save_strategy"] = "no"  # no early stopping, no validation split during refit

    training_args = TrainingArguments(**ta_kwargs)
    weights_tensor = torch.tensor([class_weights["w0"], class_weights["w1"]], dtype=torch.float32)

    trainer = WeightedLossTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=None,
        class_weights=weights_tensor, callbacks=[],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    loss_curve = [
        {"epoch": int(round(r["epoch"])), "train_loss": r.get("loss"), "val_loss": None}
        for r in trainer.state.log_history if "loss" in r
    ]

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    return {"device": device, "elapsed_seconds": elapsed, "loss_curve": loss_curve, "trainer": trainer}


def bert_predict(trainer, tokenizer, texts):
    ds = make_dataset(tokenizer, texts, None, MAX_SEQ_LEN_BERT)
    preds = trainer.predict(ds)
    return torch.softmax(torch.tensor(preds.predictions), dim=1)[:, 1].numpy()


def load_data(args):
    gold = pd.read_csv(args.gold_csv, dtype={"pmid": str})
    gold["gold_label"] = gold["Fever_MainText_Gold"].astype(int)
    gold = gold[gold["abstract"].notna() & gold["gold_label"].notna()][["pmid", "abstract", "gold_label"]].reset_index(drop=True)

    regex = pd.read_csv(args.regex_csv, dtype={"pmid": str})
    regex["regex_label"] = regex["Fever_MainText_Regex"].astype(int)
    regex = regex[regex["regex_label"].notna()][["pmid", "regex_label"]].reset_index(drop=True)

    full_data = gold.merge(regex, on="pmid")
    assert len(full_data) == 600, "expected 600 rows after joining gold + regex labels"

    nested = pd.read_csv(args.fold_csv, dtype={"pmid": str})
    assert len(nested) == 5 * 600, "fever_nested_cv_assignment.csv should have 3000 rows (5 outer folds x 600 pmids)"
    assert set(nested["role"].unique()) == {"outer_test", "inner_train", "inner_val"}
    assert set(nested["pmid"]) == set(full_data["pmid"]), \
        "fever_nested_cv_assignment.csv doesn't match the uploaded label CSVs -- copy the matching set."

    print("Integrity checks passed: 600 rows, 3000-row nested assignment matches both label CSVs.")
    return full_data, nested


def append_csv(path, df):
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)


def already_done(diagnostics_path, label_condition, outer_fold):
    if not os.path.exists(diagnostics_path):
        return False
    done = pd.read_csv(diagnostics_path)
    return ((done["label_condition"] == label_condition) & (done["outer_fold"] == outer_fold)).any()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold-csv", default="CoV_Fever_GoldenLabels.csv")
    parser.add_argument("--regex-csv", default="CoV_Fever_RegexLabels_600.csv")
    parser.add_argument("--fold-csv", default="fever_nested_cv_assignment.csv")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--label-conditions", default="gold,regex", help="comma-separated subset to run")
    parser.add_argument("--outer-folds", default="1-5", help="e.g. '1-5' or '2,4' -- which outer folds to run")
    args = parser.parse_args()

    label_conditions = args.label_conditions.split(",")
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

    os.makedirs(args.output_dir, exist_ok=True)
    models_root = os.path.join(args.output_dir, "models", "bert")
    for lc in ("gold", "regex"):
        os.makedirs(os.path.join(models_root, lc), exist_ok=True)

    diagnostics_path = os.path.join(args.output_dir, "bert_cv_diagnostics.csv")
    loss_curves_path = os.path.join(args.output_dir, "bert_loss_curves.csv")
    oof_path = os.path.join(args.output_dir, "bert_oof_predictions.csv")
    meta_path = os.path.join(args.output_dir, "bert_run_metadata.json")

    full_data, nested = load_data(args)

    if not os.path.exists(meta_path):
        run_metadata = {
            "bert_checkpoint": BERT_CHECKPOINT,
            "transformers_version": __import__("transformers").__version__,
            "torch_version": torch.__version__,
            "datasets_version": __import__("datasets").__version__,
            "seeds_selection": SEEDS_SELECTION, "seeds_refit": SEEDS_REFIT,
            "max_seq_len_bert": MAX_SEQ_LEN_BERT, "batch_size": BATCH_SIZE,
            "selection_max_epochs_ceiling": SELECTION_MAX_EPOCHS, "early_stopping_patience": PATIENCE,
            "min_epoch_floor": MIN_EPOCH_FLOOR,
            "k_outer_folds": K,
            "threshold_selection_rule": "argmax F1 over unique inner_val probabilities + 0.5, ties -> closest to 0.5",
            "refit_rule": "fresh model loaded from the pretrained checkpoint, trained on the full 480-paper "
                          "outer_train_pool for exactly selection_best_epoch epochs, no early stopping",
            "run_started": pd.Timestamp.now().isoformat(),
        }
        with open(meta_path, "w") as f:
            json.dump(run_metadata, f, indent=2)
        print("Saved", meta_path)

    tokenizer = AutoTokenizer.from_pretrained(BERT_CHECKPOINT)  # fixed pretrained tokenizer, used throughout, never fit

    for label_condition in label_conditions:
        own_col = "gold_label" if label_condition == "gold" else "regex_label"
        print(f"\n========== BERT ARM: {label_condition.upper()} labels -- 5 outer folds (selection + refit) ==========")

        for i in fold_list:
            if already_done(diagnostics_path, label_condition, i):
                print(f"  [{label_condition.upper()}] outer_fold {i} already in {diagnostics_path} -- skipping.")
                continue

            rows_i = full_data.merge(nested[nested["outer_fold"] == i][["pmid", "role"]], on="pmid")
            assert len(rows_i) == 600

            inner_train = rows_i[rows_i["role"] == "inner_train"].reset_index(drop=True)
            inner_val = rows_i[rows_i["role"] == "inner_val"].reset_index(drop=True)
            outer_test = rows_i[rows_i["role"] == "outer_test"].reset_index(drop=True)
            outer_train_pool = rows_i[rows_i["role"] != "outer_test"].reset_index(drop=True)
            assert len(inner_train) + len(inner_val) == len(outer_train_pool)

            # ---------------- SELECTION FIT ----------------
            seed_sel = SEEDS_SELECTION[label_condition][i - 1]
            cw_sel = compute_class_weights(inner_train[own_col])

            sel_out_dir = os.path.join(models_root, label_condition, f"outer_fold_{i}_selection_tmp")
            # Clear any stale leftover from a previous crashed attempt at this
            # exact fold (e.g. a crash between the selection fit finishing and
            # the cleanup below running) before starting fresh.
            shutil.rmtree(sel_out_dir, ignore_errors=True)
            res_sel = run_selection_fit(
                tokenizer, inner_train["abstract"].tolist(), inner_train[own_col].tolist(),
                inner_val["abstract"].tolist(), inner_val["gold_label"].tolist(),
                cw_sel, seed_sel, sel_out_dir,
            )
            selected_threshold, threshold_selection_gold_val_f1 = select_threshold(
                res_sel["val_probs"], inner_val["gold_label"].to_numpy()
            )

            # The selection fit is explicitly discarded (see module docstring) --
            # everything needed from it (best_epoch, threshold, loss curve) has
            # already been extracted above. save_strategy="epoch" during that fit
            # wrote real checkpoint files here; without this, a full run leaves
            # ~10 stray multi-hundred-MB checkpoint directories on disk that were
            # never meant to be kept.
            shutil.rmtree(sel_out_dir, ignore_errors=True)

            # ---------------- FINAL REFIT ----------------
            seed_refit = SEEDS_REFIT[label_condition][i - 1]
            cw_refit = compute_class_weights(outer_train_pool[own_col])

            refit_out_dir = os.path.join(models_root, label_condition, f"outer_fold_{i}")
            res_refit = run_refit(
                tokenizer, outer_train_pool["abstract"].tolist(), outer_train_pool[own_col].tolist(),
                res_sel["best_epoch"], cw_refit, seed_refit, refit_out_dir,
            )

            # ---------------- OUTER EVAL (blind, once) ----------------
            outer_test_prob = bert_predict(res_refit["trainer"], tokenizer, outer_test["abstract"].tolist())
            pred_selected = (outer_test_prob > selected_threshold).astype(int)
            pred_at_05 = (outer_test_prob > 0.5).astype(int)

            m_sel = compute_metrics(outer_test["gold_label"], pred_selected)
            m_05 = compute_metrics(outer_test["gold_label"], pred_at_05)

            print(f"  [{label_condition.upper()}] outer_fold {i} - selection_best_epoch: {res_sel['best_epoch']} "
                  f"selected_threshold: {round(selected_threshold, 3)} | outer-test f1: {m_sel['f1']} (f1 @0.5: {m_05['f1']}) "
                  f"device: {res_refit['device']}")

            row = pd.DataFrame([{
                "arm": "BERT", "label_condition": label_condition, "outer_fold": i,
                "selection_n_train": len(inner_train), "selection_n_val": len(inner_val), "refit_n_train": len(outer_train_pool),
                "selection_seed": seed_sel, "refit_seed": seed_refit,
                "selection_best_epoch": res_sel["best_epoch"], "selection_stopping_epoch": res_sel["stopping_epoch"],
                "selection_min_gold_val_loss": round(res_sel["min_eval_loss"], 4),
                "selected_threshold": round(selected_threshold, 4), "threshold_selection_gold_val_f1": threshold_selection_gold_val_f1,
                "train_label_positive_count": int((outer_train_pool[own_col] == 1).sum()),
                "gold_val_positive_count": int((inner_val["gold_label"] == 1).sum()),
                "gold_test_positive_count": int((outer_test["gold_label"] == 1).sum()),
                "accuracy": m_sel["accuracy"], "precision": m_sel["precision"], "recall": m_sel["recall"],
                "specificity": m_sel["specificity"], "f1": m_sel["f1"],
                "TP": m_sel["TP"], "FP": m_sel["FP"], "TN": m_sel["TN"], "FN": m_sel["FN"],
                "accuracy_at_05": m_05["accuracy"], "precision_at_05": m_05["precision"], "recall_at_05": m_05["recall"],
                "specificity_at_05": m_05["specificity"], "f1_at_05": m_05["f1"],
                "elapsed_seconds_selection": round(res_sel["elapsed_seconds"], 1),
                "elapsed_seconds_refit": round(res_refit["elapsed_seconds"], 1),
                "device": res_refit["device"], "max_seq_len": MAX_SEQ_LEN_BERT, "batch_size": BATCH_SIZE,
            }])
            append_csv(diagnostics_path, row)

            sel_curve = pd.DataFrame(res_sel["loss_curve"])
            sel_curve.insert(0, "stage", "selection")
            refit_curve = pd.DataFrame(res_refit["loss_curve"])
            refit_curve.insert(0, "stage", "refit")
            loss_rows = pd.concat([sel_curve, refit_curve], ignore_index=True)
            loss_rows.insert(0, "outer_fold", i)
            loss_rows.insert(0, "label_condition", label_condition)
            loss_rows.insert(0, "arm", "BERT")
            append_csv(loss_curves_path, loss_rows)

            oof_rows = pd.DataFrame({
                "pmid": outer_test["pmid"].values, "label_condition": label_condition, "outer_fold": i,
                "gold_label": outer_test["gold_label"].values,
                "pred_prob": np.round(outer_test_prob, 4), "pred_label": pred_selected,
                "threshold_used": round(selected_threshold, 4), "pred_label_at_05": pred_at_05,
            })
            append_csv(oof_path, oof_rows)

            # The refit model is already saved to disk (trainer.save_model() inside
            # run_refit) -- release its in-memory GPU state before the next fold
            # loads two more fresh models (selection + refit).
            del res_refit["trainer"]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"  -> appended to {diagnostics_path}, {loss_curves_path}, {oof_path}; refit model saved to {refit_out_dir}")

    # Plain ASCII on purpose -- a Unicode checkmark here crashed with
    # UnicodeEncodeError on Windows' default (non-UTF-8) console codepage,
    # right after all 20 fits completed and everything was already saved.
    print("\nDONE: BERT arm complete. Copy back to the local machine: "
          f"{diagnostics_path}, {loss_curves_path}, {oof_path}, {meta_path}, and {models_root}/")


if __name__ == "__main__":
    main()
