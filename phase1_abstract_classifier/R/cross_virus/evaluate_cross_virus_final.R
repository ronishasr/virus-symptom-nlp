# =============================================================================
# FINAL Cross-Virus Zero-Shot Evaluation
# =============================================================================
# Purpose
#   Evaluate the FINAL corrected Phase 1 PMC SARS-CoV-2 CNN on MERS-CoV and
#   HCoV-HKU1 without retraining, refitting the tokenizer, or recalibrating
#   the decision threshold on target-virus labels.
#
# Key rules
#   - exact tokenizer saved with the corrected Phase 1 PMC model
#   - exact corrected Phase 1 PMC model weights
#   - exact Phase 1 OOF-selected decision threshold
#   - no MERS/HKU1 labels influence model, vocabulary, or threshold
#   - post-padding and post-truncation, matching Phase 1
#
# It also creates a deterministic virus x label stratified 80/20 target split.
# The entire target corpus is valid for strict zero-shot reporting because the
# model is completely frozen. The 20% target_test subset is additionally saved
# so that the later joint-training model can be compared with SARS-only zero-shot
# performance on exactly the same target papers.
#
# Inputs
#   output/cross_virus/cross_virus_dataset.rds
#   output/model_Fever_MainText_pmc/tokenizer
#   output/model_Fever_MainText_pmc/final_model/
#   output/model_Fever_MainText_pmc/representation_meta.rds
#   output/model_Fever_MainText_pmc/final_summary.rds
#
# Outputs
#   output/cross_virus/cross_virus_transfer_split.csv
#   output/cross_virus/cross_virus_zero_shot_predictions_final.csv
#   output/cross_virus/cross_virus_zero_shot_metrics_full_final.csv
#   output/cross_virus/cross_virus_zero_shot_metrics_matched_test_final.csv
#   output/cross_virus/cross_virus_zero_shot_summary_final.rds
# =============================================================================

library(keras)
library(tensorflow)
library(dplyr)
library(stringr)
library(here)

MODEL_SOURCE <- "pmc"
SPLIT_SEED <- 20260814L
TARGET_TEST_FRACTION <- 0.20

cross_dir <- here::here("output", "cross_virus")
phase1_dir <- here::here(paste0("output/model_Fever_MainText_", MODEL_SOURCE))

dataset_path <- file.path(cross_dir, "cross_virus_dataset.rds")
tokenizer_path <- file.path(phase1_dir, "tokenizer")
model_dir <- file.path(phase1_dir, "final_model")
rep_meta_path <- file.path(phase1_dir, "representation_meta.rds")
summary_path <- file.path(phase1_dir, "final_summary.rds")
split_path <- file.path(cross_dir, "cross_virus_transfer_split.csv")

stopifnot(
  "cross_virus_dataset.rds not found. Run fetch_pmc_papers.R first." =
    file.exists(dataset_path),
  "Corrected Phase 1 PMC tokenizer not found." =
    file.exists(tokenizer_path),
  "Corrected Phase 1 PMC final model not found." =
    file.exists(model_dir),
  "Corrected Phase 1 representation_meta.rds not found." =
    file.exists(rep_meta_path),
  "Corrected Phase 1 final_summary.rds not found." =
    file.exists(summary_path)
)

cv_data <- readRDS(dataset_path)
tokenizer <- load_text_tokenizer(tokenizer_path)
model <- load_model_tf(model_dir)
rep_meta <- readRDS(rep_meta_path)
phase1_summary <- readRDS(summary_path)

if (!isTRUE(phase1_summary$tokenizer_leakage_fixed))
  stop("The loaded Phase 1 model is not marked tokenizer_leakage_fixed=TRUE.")

if (!identical(as.character(phase1_summary$threshold_selection_method),
               "pooled_out_of_fold_cv"))
  stop("The loaded Phase 1 threshold was not selected by pooled OOF CV.")

if (!identical(as.character(rep_meta$tokenizer_fit_scope),
               "complete_80_percent_trainval_only"))
  stop("The loaded tokenizer is not documented as fitted on Phase 1 train/validation only.")

MAX_LEN <- as.integer(rep_meta$max_len)
VOCAB_SIZE <- as.integer(rep_meta$embedding_input_dim)
THRESHOLD <- as.numeric(phase1_summary$test_threshold)

message("=== FINAL STRICT ZERO-SHOT CROSS-VIRUS EVALUATION ===")
message("Phase 1 source       : ", MODEL_SOURCE)
message("MAX_LEN              : ", MAX_LEN)
message("VOCAB_SIZE           : ", VOCAB_SIZE)
message("Frozen SARS threshold: ", THRESHOLD,
        " (selected from Phase 1 pooled OOF predictions)")

clean_abstract <- function(text) {
  if (is.na(text)) return(NA_character_)
  text |>
    str_remove_all("-\\n") |>
    str_to_lower() |>
    str_remove_all("[^a-z0-9\\-\\s]") |>
    str_squish()
}

cv_data <- cv_data |>
  mutate(
    pmcid = as.character(pmcid),
    Fever_MainText = as.integer(Fever_MainText),
    abstract_clean = vapply(abstract, clean_abstract, FUN.VALUE = character(1))
  ) |>
  filter(!is.na(abstract_clean), nchar(abstract_clean) > 10)

if (anyDuplicated(cv_data$pmcid))
  stop("Duplicate pmcid values found in cross-virus dataset.")

# -----------------------------------------------------------------------------
# Shared target-virus split for apples-to-apples zero-shot vs joint comparison
# -----------------------------------------------------------------------------

if (file.exists(split_path)) {
  transfer_split <- read.csv(split_path, stringsAsFactors = FALSE) |>
    mutate(
      pmcid = as.character(pmcid),
      Fever_MainText = as.integer(Fever_MainText)
    )

  if (!setequal(transfer_split$pmcid, cv_data$pmcid))
    stop("Existing cross_virus_transfer_split.csv does not match the current dataset.")

  message("Using existing shared target split: ", split_path)

} else {
  transfer_split <- cv_data |>
    select(pmcid, virus, Fever_MainText) |>
    mutate(role = "target_train")

  set.seed(SPLIT_SEED)

  strata <- unique(paste(transfer_split$virus,
                         transfer_split$Fever_MainText,
                         sep = "__"))

  for (key in strata) {
    key_now <- paste(transfer_split$virus,
                     transfer_split$Fever_MainText,
                     sep = "__")
    idx <- which(key_now == key)
    n_test <- max(1L, floor(TARGET_TEST_FRACTION * length(idx)))
    chosen <- sample(idx, n_test)
    transfer_split$role[chosen] <- "target_test"
  }

  write.csv(transfer_split, split_path, row.names = FALSE)
  message("Created shared target split: ", split_path)
}

cv_data <- cv_data |>
  left_join(transfer_split |> select(pmcid, role), by = "pmcid")

stopifnot(!anyNA(cv_data$role))

message("\nTarget split:")
print(with(cv_data, table(virus, Fever_MainText, role)))

# -----------------------------------------------------------------------------
# Encode with the exact corrected Phase 1 tokenizer
# -----------------------------------------------------------------------------

sequences <- texts_to_sequences(tokenizer, cv_data$abstract_clean)
padded <- pad_sequences(
  sequences,
  maxlen = MAX_LEN,
  padding = "post",
  truncating = "post"
)

all_tokens <- unlist(sequences)
oov_rate <- if (length(all_tokens) > 0) {
  mean(all_tokens == 1)
} else {
  NA_real_
}

pred_prob <- as.vector(model |> predict(padded, verbose = 0))
pred_label <- as.integer(pred_prob >= THRESHOLD)

cv_data$pred_prob <- pred_prob
cv_data$pred_label <- pred_label
cv_data$correct <- cv_data$Fever_MainText == cv_data$pred_label

# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

auc_rank <- function(y_true, y_prob) {
  y_true <- as.integer(y_true)
  n_pos <- sum(y_true == 1)
  n_neg <- sum(y_true == 0)
  if (n_pos == 0 || n_neg == 0) return(NA_real_)

  ranks <- rank(y_prob, ties.method = "average")
  (sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

eval_metrics <- function(y_true, y_prob, y_pred) {
  conf <- table(
    Actual = factor(y_true, levels = c(0, 1)),
    Predicted = factor(y_pred, levels = c(0, 1))
  )

  tn <- conf["0", "0"]
  fp <- conf["0", "1"]
  fn <- conf["1", "0"]
  tp <- conf["1", "1"]

  precision <- if ((tp + fp) > 0) tp / (tp + fp) else NA_real_
  recall <- if ((tp + fn) > 0) tp / (tp + fn) else NA_real_
  specificity <- if ((tn + fp) > 0) tn / (tn + fp) else NA_real_
  f1 <- if (!is.na(precision) && !is.na(recall) &&
            (precision + recall) > 0) {
    2 * precision * recall / (precision + recall)
  } else {
    NA_real_
  }

  data.frame(
    n = length(y_true),
    n_positive = sum(y_true == 1),
    n_negative = sum(y_true == 0),
    TP = as.integer(tp),
    FP = as.integer(fp),
    TN = as.integer(tn),
    FN = as.integer(fn),
    Accuracy = mean(y_true == y_pred),
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1 = f1,
    AUC = auc_rank(y_true, y_prob)
  )
}

metrics_by_virus <- function(df) {
  viruses <- unique(as.character(df$virus))
  rows <- lapply(c(viruses, "COMBINED"), function(v) {
    sub <- if (v == "COMBINED") df else df |> filter(virus == v)
    cbind(
      virus = v,
      eval_metrics(sub$Fever_MainText, sub$pred_prob, sub$pred_label),
      threshold = THRESHOLD
    )
  })
  bind_rows(rows)
}

metrics_full <- metrics_by_virus(cv_data)
metrics_matched <- metrics_by_virus(cv_data |> filter(role == "target_test"))

message("\n=== STRICT ZERO-SHOT: ALL TARGET PAPERS ===")
print(metrics_full |> select(virus, n, Accuracy, Precision, Recall,
                             Specificity, F1, AUC, threshold),
      row.names = FALSE)

message("\n=== STRICT ZERO-SHOT: SHARED TARGET_TEST SUBSET ===")
print(metrics_matched |> select(virus, n, Accuracy, Precision, Recall,
                                Specificity, F1, AUC, threshold),
      row.names = FALSE)

# -----------------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------------

write.csv(
  cv_data |>
    select(pmcid, virus, Fever_MainText, role,
           pred_prob, pred_label, correct),
  file.path(cross_dir, "cross_virus_zero_shot_predictions_final.csv"),
  row.names = FALSE
)

write.csv(
  metrics_full,
  file.path(cross_dir, "cross_virus_zero_shot_metrics_full_final.csv"),
  row.names = FALSE
)

write.csv(
  metrics_matched,
  file.path(cross_dir, "cross_virus_zero_shot_metrics_matched_test_final.csv"),
  row.names = FALSE
)

zero_shot_summary <- list(
  analysis = "strict_zero_shot_transfer",
  model_source = phase1_dir,
  tokenizer_source = tokenizer_path,
  threshold_source = "Phase 1 pooled out-of-fold CV",
  threshold = THRESHOLD,
  target_labels_used_for_adaptation = FALSE,
  tokenizer_refit_on_target = FALSE,
  model_refit_on_target = FALSE,
  max_len = MAX_LEN,
  vocab_size = VOCAB_SIZE,
  padding = "post",
  truncating = "post",
  split_seed = SPLIT_SEED,
  target_test_fraction = TARGET_TEST_FRACTION,
  n_target_total = nrow(cv_data),
  n_target_test = sum(cv_data$role == "target_test"),
  oov_rate = oov_rate,
  metrics_full = metrics_full,
  metrics_matched_test = metrics_matched
)

saveRDS(
  zero_shot_summary,
  file.path(cross_dir, "cross_virus_zero_shot_summary_final.rds")
)

message("\nSaved FINAL zero-shot outputs to: ", cross_dir)
message("  cross_virus_transfer_split.csv")
message("  cross_virus_zero_shot_predictions_final.csv")
message("  cross_virus_zero_shot_metrics_full_final.csv")
message("  cross_virus_zero_shot_metrics_matched_test_final.csv")
message("  cross_virus_zero_shot_summary_final.rds")
message("\nIMPORTANT: no target-virus label was used to fit the tokenizer, model, or threshold.")
