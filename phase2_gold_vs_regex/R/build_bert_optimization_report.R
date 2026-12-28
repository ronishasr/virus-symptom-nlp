# Local-run companion to bert/run_bert_cv_optimization.py -- summarizes the BERT
# hyperparameter/design-fix exploratory sweep and compares it against the already-
# reported primary result. Approved design:
#
# Run this AFTER output/Run2_Bert_optimization/ has been copied back from the GPU machine.
# It is intentionally a separate, local script (not part of run_bert_cv_optimization.py
# itself) because the comparison-vs-primary step needs output/Run3_New_Maxlen400/, which
# never leaves this machine -- the GPU handoff package only ships the 3 data CSVs and
# the two .py scripts, not the primary run's results.
#
# This is an EXPLORATORY, POST-HOC analysis. It does not replace the primary nested-CV
# 2x2 comparison (output/Run3_New_Maxlen400/model_comparison_results.xlsx) -- see
# output/Run2_Bert_optimization/README_exploratory_analysis.md for the full framing.

library(readr)
library(dplyr)
library(tidyr)
library(tibble)
library(here)

set.seed(20260726L)  # bootstrap RNG seed for this report, distinct from the primary
                      # report's 20260725L seed so provenance stays unambiguous
N_BOOTSTRAP <- 10000L

compute_metrics <- function(y_true, y_pred) {
  tp <- sum(y_true == 1 & y_pred == 1)
  fp <- sum(y_true == 0 & y_pred == 1)
  tn <- sum(y_true == 0 & y_pred == 0)
  fn <- sum(y_true == 1 & y_pred == 0)
  precision <- if ((tp + fp) > 0) tp / (tp + fp) else 0
  recall <- if ((tp + fn) > 0) tp / (tp + fn) else 0
  specificity <- if ((tn + fp) > 0) tn / (tn + fp) else 0
  list(
    accuracy = round((tp + tn) / (tp + tn + fp + fn), 4),
    precision = round(precision, 4),
    recall = round(recall, 4),
    specificity = round(specificity, 4),
    f1 = round(if ((precision + recall) > 0) 2 * precision * recall / (precision + recall) else 0, 4)
  )
}
f1_of <- function(y_true, y_pred) compute_metrics(y_true, y_pred)$f1

OPT_ROOT <- here::here("output", "Run2_Bert_optimization")
WEIGHTING_MODES <- c("weighted", "unweighted")
LABEL_CONDITIONS <- c("gold", "regex")

opt_dir <- function(weighting) file.path(OPT_ROOT, "full", paste0(weighting, "_seeds3"))

for (w in WEIGHTING_MODES) {
  needed <- file.path(opt_dir(w), c("bert_ensemble_oof_predictions.csv", "bert_ensemble_diagnostics.csv",
                                     "bert_cv_diagnostics.csv"))
  missing <- needed[!file.exists(needed)]
  if (length(missing) > 0) {
    stop("Missing required file(s), copy output/Run2_Bert_optimization/ back from the GPU machine first:\n  ",
         paste(missing, collapse = "\n  "))
  }
}

primary_oof_path <- here::here("output", "Run3_New_Maxlen400_CNN", "oof_predictions.csv")
if (!file.exists(primary_oof_path)) {
  stop("Missing primary result file: ", primary_oof_path,
       "\nThis comparison needs the already-verified primary nested-CV output.")
}
primary_oof <- read_csv(primary_oof_path, show_col_types = FALSE) %>% mutate(pmid = as.character(pmid))

# ============================================================================
# LOAD -- ensemble OOF predictions, ensemble diagnostics, per-seed diagnostics
# ============================================================================

ensemble_oof <- lapply(WEIGHTING_MODES, function(w) {
  read_csv(file.path(opt_dir(w), "bert_ensemble_oof_predictions.csv"), show_col_types = FALSE) %>%
    mutate(pmid = as.character(pmid), weighting = w)
}) %>% bind_rows()

ensemble_diag <- lapply(WEIGHTING_MODES, function(w) {
  read_csv(file.path(opt_dir(w), "bert_ensemble_diagnostics.csv"), show_col_types = FALSE)
}) %>% bind_rows()

seed_diag <- lapply(WEIGHTING_MODES, function(w) {
  read_csv(file.path(opt_dir(w), "bert_cv_diagnostics.csv"), show_col_types = FALSE)
}) %>% bind_rows()

n_folds_present <- length(unique(ensemble_diag$outer_fold))
if (n_folds_present < 5) {
  cat("NOTE: only", n_folds_present, "of 5 outer folds present -- this is a partial sweep;",
      "pooled/comparison numbers below cover fewer than 600 papers.\n\n")
}

# ============================================================================
# 1. POOLED OUT-OF-FOLD METRICS (ensemble predictions)
# ============================================================================

pooled_summary <- ensemble_oof %>%
  group_by(weighting, label_condition) %>%
  summarise(n_pooled = n(), m = list(compute_metrics(gold_label, pred_label)), .groups = "drop") %>%
  mutate(accuracy = sapply(m, `[[`, "accuracy"), precision = sapply(m, `[[`, "precision"),
         recall = sapply(m, `[[`, "recall"), specificity = sapply(m, `[[`, "specificity"),
         f1 = sapply(m, `[[`, "f1")) %>%
  select(-m)

cat("========== 1. POOLED OOF METRICS (3-seed ensemble) ==========\n")
print(pooled_summary)

# ============================================================================
# 2. FOLD MEAN +/- SD (ensemble, and per-seed individually)
# ============================================================================

ensemble_fold_summary <- ensemble_diag %>%
  group_by(weighting, label_condition) %>%
  summarise(n_folds = n(), fold_mean_f1 = round(mean(f1), 4), fold_sd_f1 = round(sd(f1), 4), .groups = "drop")

perseed_fold_summary <- seed_diag %>%
  group_by(weighting, label_condition) %>%
  summarise(n_rows = n(), perseed_mean_f1 = round(mean(f1), 4), perseed_sd_f1 = round(sd(f1), 4), .groups = "drop")

cat("\n========== 2. FOLD MEAN +/- SD ==========\n")
cat("-- 3-seed ensemble (one score per fold) --\n")
print(ensemble_fold_summary)
cat("-- individual per-seed runs (pooled across folds AND seeds -- see part 3 for seed-only variability) --\n")
print(perseed_fold_summary)

# ============================================================================
# 3. SEED-TO-SEED VARIABILITY -- SD across the 3 seeds, per (weighting,
# label_condition, outer_fold). Directly answers "how much of the fold-to-fold
# swings already reported is training-run noise vs. signal."
# ============================================================================

seed_variability <- seed_diag %>%
  group_by(weighting, label_condition, outer_fold) %>%
  summarise(n_seeds = n(), seed_mean_f1 = round(mean(f1), 4), seed_sd_f1 = round(sd(f1), 4), .groups = "drop") %>%
  arrange(label_condition, weighting, outer_fold)

cat("\n========== 3. SEED-TO-SEED VARIABILITY (per fold) ==========\n")
print(seed_variability)

# ============================================================================
# 4. ENSEMBLE vs. INDIVIDUAL SEEDS -- both reported side by side, neither
# replaces the other (per the plan's Fix 4 correction).
# ============================================================================

ensemble_vs_individual <- ensemble_diag %>%
  select(weighting, label_condition, outer_fold, ensemble_f1 = f1) %>%
  inner_join(seed_variability, by = c("weighting", "label_condition", "outer_fold")) %>%
  select(weighting, label_condition, outer_fold, ensemble_f1, seed_mean_f1, seed_sd_f1)

cat("\n========== 4. ENSEMBLE vs. INDIVIDUAL SEEDS (per fold) ==========\n")
print(ensemble_vs_individual)

# ============================================================================
# 5. PAIRED EXPLORATORY BOOTSTRAP vs. THE PRIMARY REPORTED RESULT
# Same methodology as R/build_comparison_report.R's bootstrap (stratified by
# Gold class, paired by pmid, Holm correction across all comparisons run here).
# Labeled exploratory: these 4 comparisons were not prespecified before the
# primary result was already examined -- this is a post-hoc follow-up.
# ============================================================================

comparison_rows <- list()
for (w in WEIGHTING_MODES) {
  for (cond in LABEL_CONDITIONS) {
    new_col <- paste0("bert_", cond, "_pred_label_NEW")
    old_col <- paste0("bert_", cond, "_pred_label")

    new_preds <- ensemble_oof %>% filter(weighting == w, label_condition == cond) %>%
      select(pmid, gold_label, !!new_col := pred_label)
    joined <- new_preds %>% inner_join(primary_oof %>% select(pmid, !!old_col), by = "pmid")

    if (nrow(joined) == 0) {
      cat("Skipping", w, cond, "-- no overlapping pmids with the primary result (fold not run?).\n")
      next
    }

    gold_vec <- joined$gold_label
    pos_idx <- which(gold_vec == 1); neg_idx <- which(gold_vec == 0)
    n_pos <- length(pos_idx); n_neg <- length(neg_idx)

    new_pred <- joined[[new_col]]
    old_pred <- joined[[old_col]]

    point_diff <- f1_of(gold_vec, new_pred) - f1_of(gold_vec, old_pred)
    boot_diffs <- numeric(N_BOOTSTRAP)
    for (b in seq_len(N_BOOTSTRAP)) {
      idx <- c(if (n_pos > 0) sample(pos_idx, n_pos, replace = TRUE) else integer(0),
               if (n_neg > 0) sample(neg_idx, n_neg, replace = TRUE) else integer(0))
      boot_diffs[b] <- f1_of(gold_vec[idx], new_pred[idx]) - f1_of(gold_vec[idx], old_pred[idx])
    }
    le0 <- sum(boot_diffs <= 0); ge0 <- sum(boot_diffs >= 0)
    raw_p <- min(2 * min((le0 + 1) / (N_BOOTSTRAP + 1), (ge0 + 1) / (N_BOOTSTRAP + 1)), 1)

    comparison_rows[[length(comparison_rows) + 1]] <- tibble(
      comparison = paste0("BERT-OPT-ENSEMBLE(", w, ")×", cond, " − primary_BERT×", cond),
      weighting = w, label_condition = cond, n_pmids = nrow(joined),
      point_estimate = round(point_diff, 4),
      ci_low = round(quantile(boot_diffs, 0.025), 4),
      ci_high = round(quantile(boot_diffs, 0.975), 4),
      ci_excludes_zero = (quantile(boot_diffs, 0.025) > 0) | (quantile(boot_diffs, 0.975) < 0),
      p_value_unadjusted = round(raw_p, 4)
    )
  }
}

comparison_vs_primary <- bind_rows(comparison_rows) %>%
  mutate(p_value_holm = round(p.adjust(p_value_unadjusted, method = "holm"), 4),
         holm_significant_at_05 = p_value_holm < 0.05)

cat("\n========== 5. PAIRED EXPLORATORY BOOTSTRAP vs. PRIMARY RESULT (", N_BOOTSTRAP, "resamples) ==========\n")
cat("EXPLORATORY -- these comparisons were not prespecified before the primary result was\n")
cat("examined. Reporting 'CI excluded zero' (unadjusted) and the Holm-adjusted call separately.\n")
print(comparison_vs_primary)

# ============================================================================
# 6. PAIRED BOOTSTRAP vs. CNN (primary result, output/Run3_New_Maxlen400/)
# Same paired/stratified bootstrap methodology as section 5, but comparing the
# BERT-optimization ensemble against the CNN arm of the primary nested-CV
# result. Reads CNN's own pooled OOF predictions straight from
# Run3_New_Maxlen400 (max_len=400) -- this replaces an earlier, orphaned
# comparison_vs_cnn.csv that had been built from the archived
# Run1_Old_Maxlen150 CNN numbers by a script that no longer exists in this
# project. Holm correction here is scoped to just these 4 comparisons,
# separate from section 5's family.
# ============================================================================

set.seed(20260727L)  # distinct seed for this comparison family

cnn_oof_path <- here::here("output", "Run3_New_Maxlen400_CNN", "cnn_oof_predictions.csv")
if (!file.exists(cnn_oof_path)) {
  stop("Missing primary CNN result file: ", cnn_oof_path)
}
cnn_oof <- read_csv(cnn_oof_path, show_col_types = FALSE) %>%
  mutate(pmid = as.character(pmid)) %>%
  select(pmid, label_condition, cnn_pred_label = pred_label)

cnn_vs_rows <- list()
for (w in WEIGHTING_MODES) {
  for (cond in LABEL_CONDITIONS) {
    bert_side <- ensemble_oof %>% filter(weighting == w, label_condition == cond) %>%
      select(pmid, gold_label, bert_pred_label = pred_label)
    cnn_side <- cnn_oof %>% filter(label_condition == cond) %>% select(pmid, cnn_pred_label)
    joined <- bert_side %>% inner_join(cnn_side, by = "pmid")
    stopifnot(nrow(joined) == 600, !anyDuplicated(joined$pmid))

    gold_vec <- joined$gold_label
    pos_idx <- which(gold_vec == 1); neg_idx <- which(gold_vec == 0)
    n_pos <- length(pos_idx); n_neg <- length(neg_idx)

    bert_pred <- joined$bert_pred_label
    cnn_pred <- joined$cnn_pred_label

    bert_f1 <- f1_of(gold_vec, bert_pred)
    cnn_f1 <- f1_of(gold_vec, cnn_pred)
    point_diff <- bert_f1 - cnn_f1

    boot_diffs <- numeric(N_BOOTSTRAP)
    for (b in seq_len(N_BOOTSTRAP)) {
      idx <- c(sample(pos_idx, n_pos, replace = TRUE), sample(neg_idx, n_neg, replace = TRUE))
      boot_diffs[b] <- f1_of(gold_vec[idx], bert_pred[idx]) - f1_of(gold_vec[idx], cnn_pred[idx])
    }
    le0 <- sum(boot_diffs <= 0); ge0 <- sum(boot_diffs >= 0)
    raw_p <- min(2 * min((le0 + 1) / (N_BOOTSTRAP + 1), (ge0 + 1) / (N_BOOTSTRAP + 1)), 1)

    cnn_vs_rows[[length(cnn_vs_rows) + 1]] <- tibble(
      weighting = w, condition = cond, n = nrow(joined),
      bert_opt_f1 = round(bert_f1, 4), cnn_f1 = round(cnn_f1, 4),
      diff = round(point_diff, 4),
      ci_low = round(quantile(boot_diffs, 0.025), 4),
      ci_high = round(quantile(boot_diffs, 0.975), 4),
      ci_excludes_zero = (quantile(boot_diffs, 0.025) > 0) | (quantile(boot_diffs, 0.975) < 0),
      p_unadj = round(raw_p, 4)
    )
  }
}

comparison_vs_cnn <- bind_rows(cnn_vs_rows) %>%
  mutate(p_holm = round(p.adjust(p_unadj, method = "holm"), 4),
         holm_significant = p_holm < 0.05)

cat("\n========== 6. PAIRED BOOTSTRAP vs. CNN (Run3_New_Maxlen400, ", N_BOOTSTRAP, "resamples) ==========\n")
print(comparison_vs_cnn)

# ============================================================================
# SAVE
# ============================================================================

write_csv(pooled_summary, file.path(OPT_ROOT, "bert_optimization_pooled_summary.csv"))
write_csv(ensemble_fold_summary, file.path(OPT_ROOT, "bert_optimization_fold_summary.csv"))
write_csv(seed_variability, file.path(OPT_ROOT, "bert_optimization_seed_variability.csv"))
write_csv(ensemble_vs_individual, file.path(OPT_ROOT, "bert_optimization_ensemble_vs_individual.csv"))
write_csv(comparison_vs_primary, file.path(OPT_ROOT, "comparison_vs_primary_result.csv"))
write_csv(comparison_vs_cnn, file.path(OPT_ROOT, "comparison_vs_cnn.csv"))

cat("\nSaved to", OPT_ROOT, ":\n",
    " bert_optimization_pooled_summary.csv\n",
    " bert_optimization_fold_summary.csv\n",
    " bert_optimization_seed_variability.csv\n",
    " bert_optimization_ensemble_vs_individual.csv\n",
    " comparison_vs_primary_result.csv\n",
    " comparison_vs_cnn.csv\n")
cat("\nDone. Remember: this is a secondary, exploratory analysis -- see README_exploratory_analysis.md.\n")
