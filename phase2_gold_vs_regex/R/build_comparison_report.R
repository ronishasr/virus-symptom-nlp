# Merges the CNN arm (run locally by R/run_cnn_cv.R) and the BERT arm (run on
# a GPU machine by bert/run_bert_cv.py, copied back here) into the final 2x2
# comparison deliverable. Nested-CV design -- see the approved plan:
#
# Every condition (including Regex-trained ones) is scored against Gold, so
# there's no self-consistent/vs-Gold duality to reconcile anymore -- just one
# clean 600-paper out-of-fold table with all 4 conditions' predictions.
#
# Run this ONLY after both output/cnn_cv_diagnostics.csv and
# output/bert_cv_diagnostics.csv exist (the latter copied back from the GPU
# machine along with bert_oof_predictions.csv, bert_loss_curves.csv, and
# bert_run_metadata.json).

library(readr)
library(dplyr)
library(tidyr)
library(tibble)
library(writexl)
library(here)
library(jsonlite)

set.seed(20260725L)  # bootstrap RNG seed, logged in run_metadata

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

cnn_diag_path  <- here::here("output", "cnn_cv_diagnostics.csv")
bert_diag_path <- here::here("output", "bert_cv_diagnostics.csv")
cnn_oof_path   <- here::here("output", "cnn_oof_predictions.csv")
bert_oof_path  <- here::here("output", "bert_oof_predictions.csv")
cnn_meta_path  <- here::here("output", "cnn_run_metadata.json")
bert_meta_path <- here::here("output", "bert_run_metadata.json")

for (p in c(cnn_diag_path, bert_diag_path, cnn_oof_path, bert_oof_path, cnn_meta_path, bert_meta_path)) {
  if (!file.exists(p)) {
    stop("Missing required file: ", p,
         "\nRun R/run_cnn_cv.R locally and bert/run_bert_cv.py on the GPU machine first, ",
         "then copy the BERT outputs back into output/ before running this script.")
  }
}

# ============================================================================
# CV DIAGNOSTICS -- both arms, both label conditions (10 + 10 = 20 rows)
# ============================================================================

cnn_cv  <- read_csv(cnn_diag_path, show_col_types = FALSE)
bert_cv <- read_csv(bert_diag_path, show_col_types = FALSE)
cv_diagnostics <- bind_rows(cnn_cv, bert_cv)

stopifnot(nrow(cv_diagnostics) == 20, nrow(cnn_cv) == 10, nrow(bert_cv) == 10)
cat("cv_diagnostics:", nrow(cv_diagnostics), "rows (", nrow(cnn_cv), "CNN +", nrow(bert_cv), "BERT )\n")

# ============================================================================
# WIDE OUT-OF-FOLD TABLE -- one row per pmid (600), all 4 conditions'
# predictions side by side, Gold as the single answer key. This is what the
# bootstrap needs: "keep the four model predictions for a pmid together."
# ============================================================================

cnn_oof  <- read_csv(cnn_oof_path, show_col_types = FALSE) %>% mutate(pmid = as.character(pmid))
bert_oof <- read_csv(bert_oof_path, show_col_types = FALSE) %>% mutate(pmid = as.character(pmid))
stopifnot(nrow(cnn_oof) == 1200, nrow(bert_oof) == 1200)

pivot_wide_oof <- function(oof, prefix) {
  oof %>%
    transmute(pmid, label_condition, gold_label, pred_prob, pred_label) %>%
    pivot_wider(
      id_cols = c(pmid, gold_label), names_from = label_condition,
      values_from = c(pred_prob, pred_label),
      names_glue = paste0(prefix, "_{label_condition}_{.value}")
    )
}

cnn_wide  <- pivot_wide_oof(cnn_oof, "cnn")
bert_wide <- pivot_wide_oof(bert_oof, "bert")

oof_predictions <- cnn_wide %>%
  inner_join(bert_wide %>% select(-gold_label), by = "pmid") %>%
  rename(
    cnn_gold_pred_label = cnn_gold_pred_label, cnn_regex_pred_label = cnn_regex_pred_label,
    bert_gold_pred_label = bert_gold_pred_label, bert_regex_pred_label = bert_regex_pred_label
  )

stopifnot(nrow(oof_predictions) == 600, !anyDuplicated(oof_predictions$pmid))
cat("oof_predictions (wide):", nrow(oof_predictions), "rows, 4 conditions' predictions per paper\n")

CONDITIONS <- c("cnn_gold", "cnn_regex", "bert_gold", "bert_regex")
condition_labels <- c(cnn_gold = "CNN×Gold", cnn_regex = "CNN×Regex", bert_gold = "BERT×Gold", bert_regex = "BERT×Regex")

# ============================================================================
# PRIMARY RESULT -- pooled out-of-fold metrics, all 600 papers, per condition
# ============================================================================

pooled_summary <- lapply(CONDITIONS, function(cond) {
  pred_col <- paste0(cond, "_pred_label")
  m <- compute_metrics(oof_predictions$gold_label, oof_predictions[[pred_col]])
  tibble(condition = cond, n_pooled = nrow(oof_predictions),
         pooled_accuracy = m$accuracy, pooled_precision = m$precision, pooled_recall = m$recall,
         pooled_specificity = m$specificity, pooled_f1 = m$f1)
}) %>% bind_rows()

# ============================================================================
# DESCRIPTIVE -- fold mean +/- SD across the 5 outer-fold scores per
# condition (not a formal CI -- 5 folds is too few to lean on a
# t-distribution CI; the bootstrap below is the actual inferential tool).
# ============================================================================

fold_descriptive <- cv_diagnostics %>%
  mutate(condition = paste0(tolower(arm), "_", label_condition)) %>%
  group_by(condition) %>%
  summarise(
    n_folds = n(),
    fold_mean_accuracy = round(mean(accuracy), 4), fold_sd_accuracy = round(sd(accuracy), 4),
    fold_mean_f1 = round(mean(f1), 4), fold_sd_f1 = round(sd(f1), 4),
    .groups = "drop"
  )

summary_table <- fold_descriptive %>%
  left_join(pooled_summary, by = "condition") %>%
  mutate(condition_label = condition_labels[condition]) %>%
  select(condition, condition_label, everything())

stopifnot(nrow(summary_table) == 4)
cat("\n========== 2x2 COMPARISON (pooled OOF, primary result) ==========\n")
print(summary_table %>% select(condition_label, n_folds, fold_mean_f1, fold_sd_f1, pooled_f1))

# ============================================================================
# BASELINES -- no training. Kept separate from the primary 2x2.
# ============================================================================

golden_all <- read_csv(here::here("data", "CoV_Fever_GoldenLabels.csv"), col_types = cols(.default = "c")) %>%
  transmute(pmid = as.character(pmid), gold_label = as.integer(Fever_MainText_Gold))
regex_all <- read_csv(here::here("data", "CoV_Fever_RegexLabels_600.csv"), col_types = cols(.default = "c")) %>%
  transmute(pmid = as.character(pmid), regex_label = as.integer(Fever_MainText_Regex))
baseline_data <- golden_all %>% inner_join(regex_all, by = "pmid")
stopifnot(nrow(baseline_data) == 600)

raw_regex_metrics <- compute_metrics(baseline_data$gold_label, baseline_data$regex_label)

# Majority-class baseline MUST be leakage-free: the majority class is
# computed separately from each outer fold's own 480-paper training pool
# (never from all 600 papers), then applied as a constant prediction to that
# fold's own 120-paper outer_test -- pooled the same way as the real models.
nested <- read_csv(here::here("data", "fever_nested_cv_assignment.csv"), show_col_types = FALSE) %>%
  mutate(pmid = as.character(pmid))
nested_labeled <- nested %>% left_join(golden_all, by = "pmid")

majority_oof <- list()
cat("\nMajority-class baseline -- per-fold majority computed from that fold's own training pool only:\n")
for (i in sort(unique(nested_labeled$outer_fold))) {
  pool_i <- nested_labeled %>% filter(outer_fold == i, role != "outer_test")
  test_i <- nested_labeled %>% filter(outer_fold == i, role == "outer_test")
  n_pos <- sum(pool_i$gold_label == 1); n_neg <- sum(pool_i$gold_label == 0)
  majority_class <- if (n_pos >= n_neg) 1L else 0L
  cat("  outer_fold", i, "- pool (n=", nrow(pool_i), ") pos:", n_pos, " neg:", n_neg,
      "-> majority class:", majority_class, "\n")
  majority_oof[[length(majority_oof) + 1]] <- tibble(
    pmid = test_i$pmid, gold_label = test_i$gold_label, pred_label = majority_class
  )
}
majority_oof <- bind_rows(majority_oof)
stopifnot(nrow(majority_oof) == 600, !anyDuplicated(majority_oof$pmid))
majority_metrics <- compute_metrics(majority_oof$gold_label, majority_oof$pred_label)

baselines <- tibble(
  baseline = c("raw_regex_vs_gold", "majority_class_vs_gold"),
  n_pooled = 600,
  pooled_accuracy = c(raw_regex_metrics$accuracy, majority_metrics$accuracy),
  pooled_precision = c(raw_regex_metrics$precision, majority_metrics$precision),
  pooled_recall = c(raw_regex_metrics$recall, majority_metrics$recall),
  pooled_specificity = c(raw_regex_metrics$specificity, majority_metrics$specificity),
  pooled_f1 = c(raw_regex_metrics$f1, majority_metrics$f1)
)
cat("\n========== BASELINES (no training, vs Gold) ==========\n")
print(baselines)

# ============================================================================
# PAIRED STRATIFIED BOOTSTRAP -- 10,000 resamples, pmids resampled with
# replacement (stratified by Gold class, preserving 401 pos / 199 neg),
# keeping all 4 conditions' predictions for a resampled pmid together.
# Reports the 5 prespecified metric (F1) differences.
# ============================================================================

gold_vec <- oof_predictions$gold_label
pred_mat <- as.matrix(oof_predictions[, paste0(CONDITIONS, "_pred_label")])
colnames(pred_mat) <- CONDITIONS

pos_idx <- which(gold_vec == 1)
neg_idx <- which(gold_vec == 0)
n_pos <- length(pos_idx); n_neg <- length(neg_idx)
stopifnot(n_pos == 401, n_neg == 199)

f1_of <- function(y_true, y_pred) compute_metrics(y_true, y_pred)$f1

point_f1 <- setNames(sapply(CONDITIONS, function(c) f1_of(gold_vec, pred_mat[, c])), CONDITIONS)

comparisons <- list(
  "BERT×Gold - CNN×Gold"   = c("bert_gold", "cnn_gold"),
  "BERT×Regex - CNN×Regex" = c("bert_regex", "cnn_regex"),
  "CNN×Gold - CNN×Regex"   = c("cnn_gold", "cnn_regex"),
  "BERT×Gold - BERT×Regex" = c("bert_gold", "bert_regex")
)
point_diff <- sapply(comparisons, function(pair) point_f1[[pair[1]]] - point_f1[[pair[2]]])
point_interaction <- (point_f1[["bert_gold"]] - point_f1[["cnn_gold"]]) - (point_f1[["bert_regex"]] - point_f1[["cnn_regex"]])

boot_diffs <- matrix(NA_real_, nrow = N_BOOTSTRAP, ncol = 5,
                      dimnames = list(NULL, c(names(comparisons), "Interaction")))

cat("\nRunning paired stratified bootstrap (", N_BOOTSTRAP, "resamples)...\n")
for (b in seq_len(N_BOOTSTRAP)) {
  idx <- c(sample(pos_idx, n_pos, replace = TRUE), sample(neg_idx, n_neg, replace = TRUE))
  y_b <- gold_vec[idx]
  f1_b <- setNames(sapply(CONDITIONS, function(c) f1_of(y_b, pred_mat[idx, c])), CONDITIONS)
  diffs_b <- sapply(comparisons, function(pair) f1_b[[pair[1]]] - f1_b[[pair[2]]])
  interaction_b <- (f1_b[["bert_gold"]] - f1_b[["cnn_gold"]]) - (f1_b[["bert_regex"]] - f1_b[["cnn_regex"]])
  boot_diffs[b, ] <- c(diffs_b, interaction_b)
}

point_all <- c(point_diff, Interaction = point_interaction)

# Two-sided bootstrap p-value with a +1 correction so p is never reported as
# exactly zero: p = 2 * min((#resamples <= 0 + 1) / (B + 1), (#resamples >= 0 + 1) / (B + 1)), capped at 1.
bootstrap_p <- function(diffs) {
  le0 <- sum(diffs <= 0); ge0 <- sum(diffs >= 0)
  p <- 2 * min((le0 + 1) / (N_BOOTSTRAP + 1), (ge0 + 1) / (N_BOOTSTRAP + 1))
  min(p, 1)
}

raw_p <- apply(boot_diffs, 2, bootstrap_p)
holm_p <- p.adjust(raw_p, method = "holm")

bootstrap_comparisons <- tibble(
  comparison = colnames(boot_diffs),
  point_estimate = round(point_all, 4),
  ci_low = round(apply(boot_diffs, 2, quantile, probs = 0.025), 4),
  ci_high = round(apply(boot_diffs, 2, quantile, probs = 0.975), 4),
  ci_excludes_zero = (ci_low > 0) | (ci_high < 0),
  p_value_unadjusted = round(raw_p, 4),
  p_value_holm = round(holm_p, 4),
  holm_significant_at_05 = holm_p < 0.05
)

cat("\n========== PAIRED STRATIFIED BOOTSTRAP (", N_BOOTSTRAP, "resamples) ==========\n")
cat("Reporting: 'paired bootstrap 95% CI excluded zero' (unadjusted) and the Holm-adjusted call --\n")
cat("never just 'statistically significant' without noting which of these it refers to.\n")
print(bootstrap_comparisons)

# ============================================================================
# RUN METADATA
# ============================================================================

cnn_meta <- jsonlite::read_json(cnn_meta_path)
bert_meta <- jsonlite::read_json(bert_meta_path)
unwrap <- function(x) if (is.list(x) && length(x) == 1 && is.null(names(x))) x[[1]] else if (is.list(x)) paste(unlist(x), collapse = ",") else x

run_metadata <- tibble(
  key = c(
    "cnn_r_version", "cnn_keras_version", "cnn_tensorflow_version", "cnn_device",
    "bert_checkpoint", "bert_transformers_version", "bert_torch_version",
    "k_outer_folds", "threshold_selection_rule", "refit_rule",
    "bootstrap_resamples", "bootstrap_seed", "multiplicity_correction",
    "merge_timestamp"
  ),
  value = c(
    unwrap(cnn_meta$r_version), unwrap(cnn_meta$keras_version), unwrap(cnn_meta$tensorflow_version), unwrap(cnn_meta$device),
    unwrap(bert_meta$bert_checkpoint), unwrap(bert_meta$transformers_version), unwrap(bert_meta$torch_version),
    unwrap(cnn_meta$k_outer_folds), unwrap(cnn_meta$threshold_selection_rule), unwrap(cnn_meta$refit_rule),
    N_BOOTSTRAP, "20260725", "Holm step-down across the 5 prespecified comparisons",
    as.character(Sys.time())
  )
)

# ============================================================================
# SAVE
# ============================================================================

write_xlsx(
  list(
    cv_diagnostics = cv_diagnostics,
    summary = summary_table,
    bootstrap_comparisons = bootstrap_comparisons,
    baselines = baselines,
    oof_predictions = oof_predictions,
    run_metadata = run_metadata
  ),
  here::here("output", "model_comparison_results.xlsx")
)
cat("\n✓ Saved output/model_comparison_results.xlsx\n")

write_csv(oof_predictions, here::here("output", "oof_predictions.csv"))
cat("✓ Saved output/oof_predictions.csv\n")

cat("\n✓ Comparison report complete.\n")
