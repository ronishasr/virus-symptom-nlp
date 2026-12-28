# =============================================================================
# FINAL Multi-Strain Training Evaluation
# =============================================================================
# Purpose
#   Test whether adding MERS-CoV and HCoV-HKU1 training papers reduces the
#   transfer deficit of the Phase 1 SARS-CoV-2 fever-presence detector.
#
# Design
#   - Uses the SAME fixed MERS/HKU1 target_test papers created by
#     evaluate_cross_virus_final.R.
#   - Uses only the Phase 1 PMC SARS train/validation papers (the original
#     Phase 1 SARS held-out test papers remain excluded).
#   - Adds only target_train MERS/HKU1 papers.
#   - Every CV fold fits a fresh tokenizer on fold-training text only.
#   - Threshold is selected from pooled OOF predictions on the training pool.
#   - A temporary inner model selects the final epoch count.
#   - A fresh final tokenizer/model is fitted on the COMPLETE combined training
#     pool and evaluated ONCE on the untouched MERS/HKU1 target_test set.
#   - Results are compared with strict SARS-only zero-shot predictions on the
#     exact same target_test papers.
#
# Run AFTER evaluate_cross_virus_final.R.
#
# Outputs
#   output/cross_virus/combined_model_final/
# =============================================================================

library(keras)
library(tensorflow)
library(dplyr)
library(stringr)
library(here)

SEED <- 42L
K_FOLDS <- 5L
THRESHOLD_GRID <- seq(0.05, 0.95, by = 0.01)

cross_dir <- here::here("output", "cross_virus")
out_dir <- file.path(cross_dir, "combined_model_final")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

phase1_dir <- here::here("output", "model_Fever_MainText_pmc")
phase1_clean_path <- here::here("output", "preprocessed_pmc", "cleaned_data.rds")
phase1_pred_path <- file.path(phase1_dir, "final_predictions.csv")
phase1_summary_path <- file.path(phase1_dir, "final_summary.rds")
phase1_rep_path <- file.path(phase1_dir, "representation_meta.rds")

cross_dataset_path <- file.path(cross_dir, "cross_virus_dataset.rds")
transfer_split_path <- file.path(cross_dir, "cross_virus_transfer_split.csv")
zero_shot_matched_path <- file.path(
  cross_dir,
  "cross_virus_zero_shot_metrics_matched_test_final.csv"
)

stopifnot(
  "Run corrected Phase 1 PMC preprocessing/training first." =
    file.exists(phase1_clean_path),
  "Corrected Phase 1 final_predictions.csv not found." =
    file.exists(phase1_pred_path),
  "Corrected Phase 1 final_summary.rds not found." =
    file.exists(phase1_summary_path),
  "Corrected Phase 1 representation_meta.rds not found." =
    file.exists(phase1_rep_path),
  "Cross-virus dataset not found." =
    file.exists(cross_dataset_path),
  "Run evaluate_cross_virus_final.R first to create the shared split." =
    file.exists(transfer_split_path),
  "Run evaluate_cross_virus_final.R first to create matched zero-shot metrics." =
    file.exists(zero_shot_matched_path)
)

phase1_summary <- readRDS(phase1_summary_path)
rep_meta <- readRDS(phase1_rep_path)

if (!isTRUE(phase1_summary$tokenizer_leakage_fixed))
  stop("Loaded Phase 1 summary is not marked tokenizer_leakage_fixed=TRUE.")

ARCHITECTURE <- as.character(phase1_summary$architecture)
if (ARCHITECTURE != "Conv1D")
  stop("This final multi-strain script expects the Phase 1 Conv1D model.")

NUM_WORDS <- as.integer(rep_meta$num_words)
VOCAB_SIZE <- as.integer(rep_meta$embedding_input_dim)
MAX_LEN <- as.integer(rep_meta$max_len)
TOKEN_FILTERS <- as.character(rep_meta$token_filters)

EMBEDDING_DIM <- as.integer(phase1_summary$embedding_dim)
FILTERS <- as.integer(phase1_summary$filters)
KERNEL_SIZE <- as.integer(phase1_summary$kernel_size)
DROPOUT_RATE <- as.numeric(phase1_summary$dropout)
HIDDEN_UNITS <- as.integer(phase1_summary$hidden_units)
BATCH_SIZE <- as.integer(phase1_summary$batch_size)
EPOCHS_MAX <- as.integer(phase1_summary$epochs_max)

message("=== FINAL MULTI-STRAIN TRAINING ===")
message("Architecture : ", ARCHITECTURE)
message("VOCAB_SIZE   : ", VOCAB_SIZE)
message("MAX_LEN      : ", MAX_LEN)
message("Embedding    : ", EMBEDDING_DIM)
message("Filters      : ", FILTERS)
message("Kernel       : ", KERNEL_SIZE)
message("Dropout      : ", DROPOUT_RATE)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

clean_abstract <- function(text) {
  if (is.na(text)) return(NA_character_)
  text |>
    str_remove_all("-\\n") |>
    str_to_lower() |>
    str_remove_all("[^a-z0-9\\-\\s]") |>
    str_squish()
}

make_tokenizer <- function(train_text) {
  tok <- text_tokenizer(
    num_words = NUM_WORDS,
    oov_token = "<OOV>",
    filters = TOKEN_FILTERS
  )
  tok |> fit_text_tokenizer(train_text)
  tok
}

encode_text <- function(tok, text) {
  pad_sequences(
    texts_to_sequences(tok, text),
    maxlen = MAX_LEN,
    padding = "post",
    truncating = "post"
  )
}

build_model <- function() {
  keras_model_sequential(name = "fever_multistrain_Conv1D") |>
    layer_embedding(
      input_dim = VOCAB_SIZE,
      output_dim = EMBEDDING_DIM,
      input_length = MAX_LEN,
      name = "embedding"
    ) |>
    layer_conv_1d(
      filters = FILTERS,
      kernel_size = KERNEL_SIZE,
      activation = "relu",
      name = "conv"
    ) |>
    layer_global_max_pooling_1d(name = "pool") |>
    layer_dense(
      units = HIDDEN_UNITS,
      activation = "relu",
      name = "hidden"
    ) |>
    layer_dropout(rate = DROPOUT_RATE, name = "dropout") |>
    layer_dense(units = 1, activation = "sigmoid", name = "output")
}

compile_model <- function(model) {
  model |> compile(
    loss = "binary_crossentropy",
    optimizer = optimizer_adam(learning_rate = 1e-3),
    metrics = list("accuracy", metric_auc(name = "auc"))
  )
  model
}

make_class_weights <- function(y) {
  n <- length(y)
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  list("0" = n / (2 * n0), "1" = n / (2 * n1))
}

auc_rank <- function(y_true, y_prob) {
  n_pos <- sum(y_true == 1)
  n_neg <- sum(y_true == 0)
  if (n_pos == 0 || n_neg == 0) return(NA_real_)
  ranks <- rank(y_prob, ties.method = "average")
  (sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

eval_metrics <- function(y_true, y_prob, threshold) {
  y_pred <- as.integer(y_prob >= threshold)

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

  list(
    pred = y_pred,
    Accuracy = mean(y_true == y_pred),
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1 = f1,
    AUC = auc_rank(y_true, y_prob),
    TP = as.integer(tp),
    FP = as.integer(fp),
    TN = as.integer(tn),
    FN = as.integer(fn)
  )
}

make_stratified_fold_membership <- function(df, k, seed) {
  set.seed(seed)
  fold <- integer(nrow(df))
  keys <- paste(df$virus, df$label, sep = "__")

  for (key in unique(keys)) {
    idx <- which(keys == key)
    idx <- sample(idx)
    fold[idx] <- rep(seq_len(k), length.out = length(idx))
  }

  if (any(fold == 0)) stop("Fold assignment failed.")
  fold
}

make_inner_holdout <- function(df, fraction, seed) {
  set.seed(seed)
  role <- rep("inner_train", nrow(df))
  keys <- paste(df$virus, df$label, sep = "__")

  for (key in unique(keys)) {
    idx <- which(keys == key)
    n_val <- max(1L, floor(fraction * length(idx)))
    role[sample(idx, n_val)] <- "inner_val"
  }
  role
}

# -----------------------------------------------------------------------------
# Build EXACT training and test populations
# -----------------------------------------------------------------------------

phase1_clean <- readRDS(phase1_clean_path) |>
  transmute(
    id = as.character(pmid),
    virus = "SARS-CoV-2",
    text = as.character(text),
    label = as.integer(label)
  )

phase1_test_ids <- read.csv(phase1_pred_path, stringsAsFactors = FALSE) |>
  transmute(id = as.character(pmid))

# Fair comparison: use the exact SARS papers available to the corrected Phase 1
# final model, not its held-out 20% SARS test papers.
sars_train <- phase1_clean |>
  anti_join(phase1_test_ids, by = "id") |>
  group_by(id) |>
  arrange(desc(nchar(text)), .by_group = TRUE) |>
  slice(1) |>
  ungroup()

cross_raw <- readRDS(cross_dataset_path) |>
  transmute(
    id = as.character(pmcid),
    virus = as.character(virus),
    text = vapply(abstract, clean_abstract, FUN.VALUE = character(1)),
    label = as.integer(Fever_MainText)
  ) |>
  filter(!is.na(text), nchar(text) > 10)

transfer_split <- read.csv(transfer_split_path, stringsAsFactors = FALSE) |>
  transmute(
    id = as.character(pmcid),
    split_virus = as.character(virus),
    split_label = as.integer(Fever_MainText),
    role = as.character(role)
  )

cross_raw <- cross_raw |>
  left_join(transfer_split |> select(id, role), by = "id")

if (anyNA(cross_raw$role))
  stop("Shared target split does not cover all cross-virus papers.")

target_train <- cross_raw |> filter(role == "target_train")
target_test <- cross_raw |> filter(role == "target_test")

train_pool <- bind_rows(
  sars_train |> mutate(source = "phase1_sars_trainval"),
  target_train |> mutate(source = "target_train")
)

if (anyDuplicated(paste(train_pool$virus, train_pool$id, sep = "__")))
  stop("Duplicate training IDs found.")

message("\n=== Data used ===")
message("SARS Phase 1 train/validation papers: ", nrow(sars_train))
message("Target-virus training papers         : ", nrow(target_train))
message("Combined training pool               : ", nrow(train_pool))
message("Untouched target-virus test papers   : ", nrow(target_test))
message("\nTraining pool by virus x label:")
print(with(train_pool, table(virus, label)))
message("\nTarget test by virus x label:")
print(with(target_test, table(virus, label)))

write.csv(
  train_pool |> select(id, virus, label, source),
  file.path(out_dir, "training_pool_manifest.csv"),
  row.names = FALSE
)

# -----------------------------------------------------------------------------
# Leakage-safe 5-fold CV within the combined training pool
# -----------------------------------------------------------------------------

fold_membership <- make_stratified_fold_membership(
  train_pool, K_FOLDS, SEED
)

cv_info <- vector("list", K_FOLDS)
oof_list <- vector("list", K_FOLDS)

for (k in seq_len(K_FOLDS)) {
  message("\n--- Combined CV fold ", k, "/", K_FOLDS, " ---")

  val_mask <- fold_membership == k
  train_mask <- !val_mask

  fold_train <- train_pool[train_mask, ]
  fold_val <- train_pool[val_mask, ]

  tok_k <- make_tokenizer(fold_train$text)
  x_tr <- encode_text(tok_k, fold_train$text)
  x_vl <- encode_text(tok_k, fold_val$text)

  set.seed(SEED + k)
  tensorflow::set_random_seed(SEED + k)

  model_k <- build_model() |> compile_model()

  callbacks_k <- list(
    callback_early_stopping(
      monitor = "val_loss",
      patience = 5,
      restore_best_weights = TRUE,
      verbose = 0
    ),
    callback_reduce_lr_on_plateau(
      monitor = "val_loss",
      factor = 0.5,
      patience = 3,
      min_lr = 1e-6,
      verbose = 0
    )
  )

  history_k <- model_k |> fit(
    x = x_tr,
    y = fold_train$label,
    batch_size = BATCH_SIZE,
    epochs = EPOCHS_MAX,
    validation_data = list(x_vl, fold_val$label),
    callbacks = callbacks_k,
    class_weight = make_class_weights(fold_train$label),
    verbose = 0
  )

  best_epoch <- which.min(unlist(history_k$metrics$val_loss))
  val_prob <- as.vector(model_k |> predict(x_vl, verbose = 0))

  cv_info[[k]] <- data.frame(
    fold = k,
    seed = SEED + k,
    n_train = nrow(fold_train),
    n_val = nrow(fold_val),
    best_epoch = best_epoch,
    val_loss = min(unlist(history_k$metrics$val_loss)),
    val_AUC = auc_rank(fold_val$label, val_prob)
  )

  oof_list[[k]] <- data.frame(
    id = fold_val$id,
    virus = fold_val$virus,
    fold = k,
    y_true = fold_val$label,
    y_prob = val_prob
  )

  rm(model_k, history_k, tok_k, x_tr, x_vl)
  k_clear_session()
}

oof_df <- bind_rows(oof_list)

threshold_scan <- bind_rows(lapply(THRESHOLD_GRID, function(t) {
  m <- eval_metrics(oof_df$y_true, oof_df$y_prob, threshold = t)
  data.frame(
    threshold = t,
    F1 = m$F1,
    Precision = m$Precision,
    Recall = m$Recall,
    Specificity = m$Specificity
  )
}))

best_row <- threshold_scan[which.max(threshold_scan$F1), ]
THRESHOLD <- best_row$threshold

cv_results <- lapply(seq_len(K_FOLDS), function(k) {
  fold_oof <- oof_df |> filter(fold == k)
  m <- eval_metrics(fold_oof$y_true, fold_oof$y_prob, THRESHOLD)

  cbind(
    cv_info[[k]],
    val_F1 = m$F1,
    val_precision = m$Precision,
    val_recall = m$Recall,
    val_specificity = m$Specificity
  )
})

cv_df <- bind_rows(cv_results)

message("\nSelected combined-model threshold = ", THRESHOLD,
        " from pooled OOF predictions.")
message("OOF F1 = ", round(best_row$F1, 4))
message("\nCV results:")
print(cv_df, row.names = FALSE)

# -----------------------------------------------------------------------------
# Temporary inner model: select final epoch count
# -----------------------------------------------------------------------------

inner_role <- make_inner_holdout(train_pool, 0.10, SEED)
inner_train <- train_pool[inner_role == "inner_train", ]
inner_val <- train_pool[inner_role == "inner_val", ]

tok_inner <- make_tokenizer(inner_train$text)
x_inner_train <- encode_text(tok_inner, inner_train$text)
x_inner_val <- encode_text(tok_inner, inner_val$text)

set.seed(SEED)
tensorflow::set_random_seed(SEED)

temp_model <- build_model() |> compile_model()

callbacks_inner <- list(
  callback_early_stopping(
    monitor = "val_loss",
    patience = 5,
    restore_best_weights = TRUE,
    verbose = 1
  ),
  callback_reduce_lr_on_plateau(
    monitor = "val_loss",
    factor = 0.5,
    patience = 3,
    min_lr = 1e-6,
    verbose = 1
  )
)

history_inner <- temp_model |> fit(
  x = x_inner_train,
  y = inner_train$label,
  batch_size = BATCH_SIZE,
  epochs = EPOCHS_MAX,
  validation_data = list(x_inner_val, inner_val$label),
  callbacks = callbacks_inner,
  class_weight = make_class_weights(inner_train$label),
  verbose = 2
)

BEST_EPOCH <- max(
  1L,
  as.integer(which.min(unlist(history_inner$metrics$val_loss)))
)

message("\nSelected final epoch count: ", BEST_EPOCH)

rm(temp_model, tok_inner, x_inner_train, x_inner_val)
k_clear_session()

# -----------------------------------------------------------------------------
# FINAL tokenizer/model: fit on ALL combined training data
# -----------------------------------------------------------------------------

final_tokenizer <- make_tokenizer(train_pool$text)
x_train_final <- encode_text(final_tokenizer, train_pool$text)
x_target_test <- encode_text(final_tokenizer, target_test$text)

set.seed(SEED)
tensorflow::set_random_seed(SEED)

final_model <- build_model() |> compile_model()

history_final <- final_model |> fit(
  x = x_train_final,
  y = train_pool$label,
  batch_size = BATCH_SIZE,
  epochs = BEST_EPOCH,
  class_weight = make_class_weights(train_pool$label),
  verbose = 2
)

# First and only final use of target_test
target_prob <- as.vector(final_model |> predict(x_target_test, verbose = 0))
m_target <- eval_metrics(target_test$label, target_prob, THRESHOLD)

target_pred <- m_target$pred

predictions <- target_test |>
  transmute(
    id,
    virus,
    true_label = label,
    pred_prob = target_prob,
    pred_label = target_pred,
    correct = true_label == pred_label
  )

per_virus_rows <- lapply(
  c(unique(target_test$virus), "COMBINED"),
  function(v) {
    sub <- if (v == "COMBINED") {
      predictions
    } else {
      predictions |> filter(virus == v)
    }

    m <- eval_metrics(sub$true_label, sub$pred_prob, THRESHOLD)

    data.frame(
      virus = v,
      n = nrow(sub),
      Accuracy = m$Accuracy,
      Precision = m$Precision,
      Recall = m$Recall,
      Specificity = m$Specificity,
      F1 = m$F1,
      AUC = m$AUC,
      threshold = THRESHOLD,
      TP = m$TP,
      FP = m$FP,
      TN = m$TN,
      FN = m$FN
    )
  }
)

per_virus_df <- bind_rows(per_virus_rows)

message("\n=== FINAL JOINT-TRAINING RESULTS ON SHARED TARGET_TEST ===")
print(
  per_virus_df |>
    select(virus, n, Accuracy, Precision, Recall,
           Specificity, F1, AUC, threshold),
  row.names = FALSE
)

# -----------------------------------------------------------------------------
# Apples-to-apples comparison with strict zero-shot on SAME target_test papers
# -----------------------------------------------------------------------------

zero_shot <- read.csv(zero_shot_matched_path, stringsAsFactors = FALSE)

comparison <- zero_shot |>
  select(
    virus,
    n_zero_shot = n,
    Accuracy_zero_shot = Accuracy,
    Precision_zero_shot = Precision,
    Recall_zero_shot = Recall,
    Specificity_zero_shot = Specificity,
    F1_zero_shot = F1,
    AUC_zero_shot = AUC,
    threshold_zero_shot = threshold
  ) |>
  inner_join(
    per_virus_df |>
      select(
        virus,
        n_joint = n,
        Accuracy_joint = Accuracy,
        Precision_joint = Precision,
        Recall_joint = Recall,
        Specificity_joint = Specificity,
        F1_joint = F1,
        AUC_joint = AUC,
        threshold_joint = threshold
      ),
    by = "virus"
  ) |>
  mutate(
    F1_change = F1_joint - F1_zero_shot,
    Specificity_change = Specificity_joint - Specificity_zero_shot,
    Recall_change = Recall_joint - Recall_zero_shot,
    AUC_change = AUC_joint - AUC_zero_shot
  )

if (any(comparison$n_zero_shot != comparison$n_joint))
  stop("Zero-shot and joint-training results are not based on the same test counts.")

message("\n=== SAME-PAPER COMPARISON: SARS-ONLY ZERO-SHOT vs JOINT TRAINING ===")
print(comparison, row.names = FALSE)

# -----------------------------------------------------------------------------
# Save
# -----------------------------------------------------------------------------

write.csv(cv_df, file.path(out_dir, "cv_results.csv"), row.names = FALSE)
write.csv(oof_df, file.path(out_dir, "oof_predictions.csv"), row.names = FALSE)
write.csv(
  threshold_scan,
  file.path(out_dir, "threshold_scan_oof.csv"),
  row.names = FALSE
)
write.csv(
  predictions,
  file.path(out_dir, "final_predictions.csv"),
  row.names = FALSE
)
write.csv(
  per_virus_df,
  file.path(out_dir, "per_virus_metrics.csv"),
  row.names = FALSE
)
write.csv(
  comparison,
  file.path(out_dir, "comparison_table.csv"),
  row.names = FALSE
)

saveRDS(
  history_inner,
  file.path(out_dir, "history_epoch_selection.rds")
)
saveRDS(
  history_final,
  file.path(out_dir, "history_final_full_training_pool.rds")
)

save_text_tokenizer(final_tokenizer, file.path(out_dir, "tokenizer"))
save_model_tf(final_model, file.path(out_dir, "final_model"))

representation_meta <- list(
  num_words = NUM_WORDS,
  embedding_input_dim = VOCAB_SIZE,
  max_len = MAX_LEN,
  token_filters = TOKEN_FILTERS,
  padding = "post",
  truncating = "post",
  tokenizer_fit_scope = "complete_combined_training_pool_only",
  target_test_used_for_tokenizer = FALSE,
  target_test_used_for_model_selection = FALSE,
  target_test_used_for_threshold_selection = FALSE,
  split_source = transfer_split_path
)
saveRDS(
  representation_meta,
  file.path(out_dir, "representation_meta.rds")
)

final_summary <- list(
  analysis = "multistrain_training_same_target_test_comparison",
  architecture = ARCHITECTURE,
  seed = SEED,
  k_folds = K_FOLDS,
  n_sars_train = nrow(sars_train),
  n_target_train = nrow(target_train),
  n_combined_training_pool = nrow(train_pool),
  n_target_test = nrow(target_test),
  best_epoch = BEST_EPOCH,
  threshold_selection_method = "pooled_out_of_fold_cv_on_combined_training_pool",
  threshold = THRESHOLD,
  oof_F1_at_threshold = best_row$F1,
  cv_F1_mean = mean(cv_df$val_F1),
  cv_F1_sd = sd(cv_df$val_F1),
  cv_AUC_mean = mean(cv_df$val_AUC),
  cv_AUC_sd = sd(cv_df$val_AUC),
  target_test_F1 = m_target$F1,
  target_test_accuracy = m_target$Accuracy,
  target_test_precision = m_target$Precision,
  target_test_recall = m_target$Recall,
  target_test_specificity = m_target$Specificity,
  target_test_AUC = m_target$AUC,
  embedding_dim = EMBEDDING_DIM,
  filters = FILTERS,
  kernel_size = KERNEL_SIZE,
  dropout = DROPOUT_RATE,
  hidden_units = HIDDEN_UNITS,
  vocab_size = VOCAB_SIZE,
  max_len = MAX_LEN,
  batch_size = BATCH_SIZE,
  tokenizer_leakage_fixed = TRUE,
  tensorflow_seeded = TRUE,
  target_test_untouched_until_final_evaluation = TRUE
)
saveRDS(
  final_summary,
  file.path(out_dir, "final_summary.rds")
)

message("\nSaved FINAL multi-strain outputs to: ", out_dir)
message("  training_pool_manifest.csv")
message("  cv_results.csv")
message("  oof_predictions.csv")
message("  threshold_scan_oof.csv")
message("  history_epoch_selection.rds")
message("  history_final_full_training_pool.rds")
message("  tokenizer")
message("  final_model/")
message("  final_predictions.csv")
message("  per_virus_metrics.csv")
message("  comparison_table.csv")
message("  representation_meta.rds")
message("  final_summary.rds")
