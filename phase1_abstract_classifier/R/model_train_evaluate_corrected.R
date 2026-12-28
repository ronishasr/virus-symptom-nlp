# =============================================================================
# Model Training and Evaluation — leakage-safe 5-fold stratified CV
# =============================================================================
# Input:
#   output/preprocessed_maintext/cleaned_data.rds
#   or
#   output/preprocessed_pmc/cleaned_data.rds
#
# Design:
#   1. Load cleaned text only.
#   2. Stratified 80/20 split BEFORE fitting any tokenizer.
#   3. Five-fold stratified CV on the 80% train/validation partition.
#      Each fold fits its OWN tokenizer on that fold's training text only.
#   4. Select decision threshold from pooled out-of-fold CV predictions only.
#   5. Use an inner 10% holdout within the 80% partition to select the final
#      epoch count, with a tokenizer fitted only on the inner-training text.
#   6. Fit a FINAL tokenizer on the complete 80% train/validation text.
#   7. Rebuild and train a fresh final model on the complete 80% for the
#      selected number of epochs.
#   8. Transform and evaluate the untouched 20% test set once.
#
# This prevents held-out test text and CV validation text from influencing
# vocabulary construction.
# =============================================================================

library(keras)
library(tensorflow)
library(dplyr)
library(here)

# =============================================================================
# CONFIGURATION
# =============================================================================

ARCHITECTURE <- "Conv1D"        # "GlobalAvgPool" | "Conv1D" | "BiLSTM"
SEED         <- 42
K_FOLDS      <- 5
BATCH_SIZE   <- 16
EPOCHS       <- 30

THRESHOLD_GRID <- seq(0.05, 0.95, by = 0.01)

EMBEDDING_DIM <- 64
FILTERS       <- 64
KERNEL_SIZE   <- 3
DROPOUT_RATE  <- 0.5
HIDDEN_UNITS  <- 64

# Select corpus. Must match the preprocessing run.
#pre_dir <- here::here("output/preprocessed_maintext")
# For PMC use:
# pre_dir <- here::here("output/preprocessed_pmc")

# =============================================================================
# SECTION 1 — Load CLEANED text, not globally tokenised sequences
# =============================================================================

clean_path <- file.path(pre_dir, "cleaned_data.rds")
meta_path  <- file.path(pre_dir, "preprocessing_meta.rds")

if (!file.exists(clean_path))
  stop("cleaned_data.rds not found. Run text_preprocessing_corrected.R first.")

if (!file.exists(meta_path))
  stop("preprocessing_meta.rds not found. Run text_preprocessing_corrected.R first.")

clean_data <- readRDS(clean_path)
meta       <- readRDS(meta_path)

texts  <- as.character(clean_data$text)
y_data <- as.integer(clean_data$label)
pmids  <- as.character(clean_data$pmid)

TARGET_LABEL  <- meta$TARGET_LABEL
DATA_SOURCE   <- meta$DATA_SOURCE
NUM_WORDS     <- if (!is.null(meta$NUM_WORDS)) meta$NUM_WORDS else 5000
MAX_LEN       <- if (!is.null(meta$MAX_LEN)) meta$MAX_LEN else 400
TOKEN_FILTERS <- if (!is.null(meta$TOKEN_FILTERS)) {
  meta$TOKEN_FILTERS
} else {
  '!"#$%&()*+,./;<=>?@[\\]^_`{|}~\t\n'
}

# With Keras Tokenizer(num_words = 5000), emitted token indices are < 5000.
# Index 0 is available for padding; index 1 is the OOV token.
# Therefore input_dim = 5000 is sufficient and avoids an unused 5001st row.
VOCAB_SIZE <- NUM_WORDS

if (length(texts) != length(y_data) || length(texts) != length(pmids))
  stop("Text, label and identifier vectors have inconsistent lengths.")

message("=== Loaded cleaned data ===")
message("Data source      : ", DATA_SOURCE)
message("Target label     : ", TARGET_LABEL)
message("Architecture     : ", ARCHITECTURE)
message("Papers           : ", length(y_data),
        " (", sum(y_data == 1), " pos | ", sum(y_data == 0), " neg)")
message("NUM_WORDS        : ", NUM_WORDS)
message("Embedding input  : ", VOCAB_SIZE)
message("MAX_LEN          : ", MAX_LEN)

# =============================================================================
# SECTION 2 — Stratified 80/20 split BEFORE tokenizer fitting
# =============================================================================

set.seed(SEED)

pos_all <- which(y_data == 1)
neg_all <- which(y_data == 0)

pos_test <- sample(pos_all, floor(0.20 * length(pos_all)))
neg_test <- sample(neg_all, floor(0.20 * length(neg_all)))
test_idx <- c(pos_test, neg_test)

trainval_idx <- setdiff(seq_along(y_data), test_idx)

text_test     <- texts[test_idx]
y_test        <- y_data[test_idx]
pmids_test    <- pmids[test_idx]

text_trainval <- texts[trainval_idx]
y_trainval    <- y_data[trainval_idx]
pmids_trainval <- pmids[trainval_idx]

message("\n=== Stratified 80/20 split ===")
message("Train+Val (80%): ", length(y_trainval),
        " (", sum(y_trainval == 1), " pos | ", sum(y_trainval == 0), " neg)")
message("Test      (20%): ", length(y_test),
        " (", sum(y_test == 1), " pos | ", sum(y_test == 0), " neg)")
message("Tokenizer has NOT yet been fitted.")

# =============================================================================
# SECTION 3 — Tokenizer / encoding helpers
# =============================================================================

make_tokenizer <- function(train_text) {
  tok <- text_tokenizer(
    num_words = NUM_WORDS,
    oov_token = "<OOV>",
    filters   = TOKEN_FILTERS
  )

  tok |> fit_text_tokenizer(train_text)
  tok
}

encode_text <- function(tokenizer, text) {
  sequences <- texts_to_sequences(tokenizer, text)

  pad_sequences(
    sequences,
    maxlen     = MAX_LEN,
    padding    = "post",
    truncating = "post"
  )
}

sequence_lengths <- function(tokenizer, text) {
  sequences <- texts_to_sequences(tokenizer, text)
  vapply(sequences, length, FUN.VALUE = integer(1))
}

# =============================================================================
# SECTION 4 — Stratified fold assignments within the 80%
# =============================================================================

set.seed(SEED)

pos_tv <- which(y_trainval == 1)
neg_tv <- which(y_trainval == 0)

pos_shuffled <- sample(pos_tv)
neg_shuffled <- sample(neg_tv)

fold_membership <- integer(length(y_trainval))

for (i in seq_along(pos_shuffled))
  fold_membership[pos_shuffled[i]] <- ((i - 1) %% K_FOLDS) + 1

for (i in seq_along(neg_shuffled))
  fold_membership[neg_shuffled[i]] <- ((i - 1) %% K_FOLDS) + 1

message("\nFold sizes (validation papers per fold):")
print(table(fold_membership))

# =============================================================================
# SECTION 5 — Model builder and metric helpers
# =============================================================================

build_model <- function() {

  m <- keras_model_sequential(name = paste0("fever_", ARCHITECTURE)) |>
    layer_embedding(
      input_dim    = VOCAB_SIZE,
      output_dim   = EMBEDDING_DIM,
      input_length = MAX_LEN,
      name         = "embedding"
    )

  if (ARCHITECTURE == "GlobalAvgPool") {
    m <- m |>
      layer_global_average_pooling_1d(name = "avg_pool")

  } else if (ARCHITECTURE == "Conv1D") {
    m <- m |>
      layer_conv_1d(
        filters     = FILTERS,
        kernel_size = KERNEL_SIZE,
        activation  = "relu",
        name        = "conv"
      ) |>
      layer_global_max_pooling_1d(name = "pool")

  } else if (ARCHITECTURE == "BiLSTM") {
    m <- m |>
      bidirectional(layer_lstm(units = FILTERS), name = "bilstm")

  } else {
    stop("Unknown ARCHITECTURE: ", ARCHITECTURE)
  }

  m |>
    layer_dense(units = HIDDEN_UNITS, activation = "relu", name = "hidden") |>
    layer_dropout(rate = DROPOUT_RATE, name = "dropout") |>
    layer_dense(units = 1, activation = "sigmoid", name = "output")
}

compile_model <- function(model) {
  model |> compile(
    loss      = "binary_crossentropy",
    optimizer = optimizer_adam(learning_rate = 1e-3),
    metrics   = list("accuracy", metric_auc(name = "auc"))
  )
  model
}

make_class_weights <- function(y) {
  counts <- table(factor(y, levels = c(0, 1)))

  list(
    "0" = length(y) / (2 * counts[["0"]]),
    "1" = length(y) / (2 * counts[["1"]])
  )
}

eval_metrics <- function(y_true, y_prob, threshold = 0.5) {
  y_pred <- as.integer(y_prob >= threshold)
  conf   <- table(
    Actual    = factor(y_true, levels = c(0, 1)),
    Predicted = factor(y_pred, levels = c(0, 1))
  )

  tn <- conf["0", "0"]
  fp <- conf["0", "1"]
  fn <- conf["1", "0"]
  tp <- conf["1", "1"]

  prec <- if ((tp + fp) > 0) tp / (tp + fp) else NA_real_
  rec  <- if ((tp + fn) > 0) tp / (tp + fn) else NA_real_
  f1   <- if (!is.na(prec) && !is.na(rec) && (prec + rec) > 0) {
    2 * prec * rec / (prec + rec)
  } else {
    NA_real_
  }
  spec <- if ((tn + fp) > 0) tn / (tn + fp) else NA_real_

  list(
    TP = as.integer(tp),
    FP = as.integer(fp),
    FN = as.integer(fn),
    TN = as.integer(tn),
    precision = as.numeric(prec),
    recall = as.numeric(rec),
    F1 = as.numeric(f1),
    specificity = as.numeric(spec)
  )
}

# =============================================================================
# SECTION 6 — Leakage-safe 5-fold cross-validation
# =============================================================================
# Each fold gets a fresh tokenizer fitted ONLY on that fold's training text.
# Validation text is transformed with that tokenizer but does not fit it.
# =============================================================================

message("\n", strrep("=", 60))
message("5-FOLD CROSS-VALIDATION — fold-specific tokenizers")
message(strrep("=", 60))

cv_info  <- vector("list", K_FOLDS)
oof_list <- vector("list", K_FOLDS)

for (k in seq_len(K_FOLDS)) {

  message("\n--- Fold ", k, " of ", K_FOLDS, " ---")

  set.seed(SEED + k)
  tensorflow::set_random_seed(SEED + k)

  val_mask   <- fold_membership == k
  train_mask <- !val_mask

  text_tr <- text_trainval[train_mask]
  y_tr    <- y_trainval[train_mask]

  text_vl <- text_trainval[val_mask]
  y_vl    <- y_trainval[val_mask]

  # Critical leakage fix: fit only on this fold's training text.
  tokenizer_k <- make_tokenizer(text_tr)

  x_tr <- encode_text(tokenizer_k, text_tr)
  x_vl <- encode_text(tokenizer_k, text_vl)

  message("Train: ", length(y_tr),
          " (", sum(y_tr == 1), " pos | ", sum(y_tr == 0), " neg)")
  message("Val  : ", length(y_vl),
          " (", sum(y_vl == 1), " pos | ", sum(y_vl == 0), " neg)")

  model_k <- build_model() |> compile_model()

  cb_k <- list(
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
    x               = x_tr,
    y               = y_tr,
    batch_size      = BATCH_SIZE,
    epochs          = EPOCHS,
    validation_data = list(x_vl, y_vl),
    callbacks       = cb_k,
    class_weight    = make_class_weights(y_tr),
    verbose         = 0
  )

  best_ep   <- which.min(unlist(history_k$metrics$val_loss))
  val_probs <- as.vector(model_k |> predict(x_vl, verbose = 0))

  # Use the validation AUC recorded at the best validation-loss epoch.
  auc_k <- unlist(history_k$metrics$val_auc)[best_ep]

  message(
    "Fold ", k,
    " -> AUC=", round(auc_k, 3),
    "  val_loss=", round(min(unlist(history_k$metrics$val_loss)), 4),
    "  epochs=", length(history_k$metrics$loss),
    "  best_ep=", best_ep
  )

  cv_info[[k]] <- data.frame(
    fold       = k,
    seed       = SEED + k,
    n_train    = length(y_tr),
    n_val      = length(y_vl),
    epochs_run = length(history_k$metrics$loss),
    best_epoch = best_ep,
    val_loss   = round(min(unlist(history_k$metrics$val_loss)), 4),
    val_AUC    = round(auc_k, 4)
  )

  oof_list[[k]] <- data.frame(
    fold   = k,
    y_true = y_vl,
    y_prob = val_probs
  )

  rm(model_k, history_k, tokenizer_k, x_tr, x_vl)
  k_clear_session()
}

oof_df <- bind_rows(oof_list)
message("\nCollected OOF predictions for ", nrow(oof_df), " train/validation papers.")

# =============================================================================
# SECTION 7 — Threshold selection from pooled OOF predictions only
# =============================================================================

threshold_scan <- bind_rows(lapply(THRESHOLD_GRID, function(t) {
  m <- eval_metrics(oof_df$y_true, oof_df$y_prob, threshold = t)
  data.frame(
    threshold   = t,
    F1          = m$F1,
    precision   = m$precision,
    recall      = m$recall,
    specificity = m$specificity
  )
}))

best_row  <- threshold_scan[which.max(threshold_scan$F1), ]
THRESHOLD <- best_row$threshold

message("\nSelected threshold = ", THRESHOLD,
        " (OOF F1=", round(best_row$F1, 3),
        ", precision=", round(best_row$precision, 3),
        ", recall=", round(best_row$recall, 3), ")")

cv_results <- lapply(seq_len(K_FOLDS), function(k) {
  fold_oof <- oof_df[oof_df$fold == k, ]
  m_k <- eval_metrics(fold_oof$y_true, fold_oof$y_prob, threshold = THRESHOLD)

  cbind(
    cv_info[[k]],
    val_F1   = round(m_k$F1, 4),
    val_prec = round(m_k$precision, 4),
    val_rec  = round(m_k$recall, 4),
    val_spec = round(m_k$specificity, 4)
  )
})

cv_df <- bind_rows(cv_results)

message("\n=== 5-fold CV results at selected threshold ===")
print(cv_df, row.names = FALSE)

message("\nCV F1 : ", round(mean(cv_df$val_F1), 3),
        " +/- ", round(sd(cv_df$val_F1), 3))
message("CV AUC: ", round(mean(cv_df$val_AUC), 3),
        " +/- ", round(sd(cv_df$val_AUC), 3))

# =============================================================================
# SECTION 8 — Inner holdout to select final epoch count
# =============================================================================
# This temporary model is NOT the final reported model.
# Its only purpose is to choose the number of epochs for retraining on the full
# 80% train/validation partition.
# =============================================================================

message("\n", strrep("=", 60))
message("INNER HOLDOUT — selecting final epoch count")
message(strrep("=", 60))

set.seed(SEED)
tensorflow::set_random_seed(SEED)

pos_tv_f <- which(y_trainval == 1)
neg_tv_f <- which(y_trainval == 0)

inner_pos <- sample(pos_tv_f, floor(0.10 * length(pos_tv_f)))
inner_neg <- sample(neg_tv_f, floor(0.10 * length(neg_tv_f)))

inner_val_idx   <- c(inner_pos, inner_neg)
inner_train_idx <- setdiff(seq_along(y_trainval), inner_val_idx)

text_inner_train <- text_trainval[inner_train_idx]
y_inner_train    <- y_trainval[inner_train_idx]

text_inner_val <- text_trainval[inner_val_idx]
y_inner_val    <- y_trainval[inner_val_idx]

# Fit only on inner-training text.
tokenizer_inner <- make_tokenizer(text_inner_train)

x_inner_train <- encode_text(tokenizer_inner, text_inner_train)
x_inner_val   <- encode_text(tokenizer_inner, text_inner_val)

temp_model <- build_model() |> compile_model()

cb_inner <- list(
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
  x               = x_inner_train,
  y               = y_inner_train,
  batch_size      = BATCH_SIZE,
  epochs          = EPOCHS,
  validation_data = list(x_inner_val, y_inner_val),
  callbacks       = cb_inner,
  class_weight    = make_class_weights(y_inner_train),
  verbose         = 2
)

BEST_EPOCH <- which.min(unlist(history_inner$metrics$val_loss))
BEST_EPOCH <- max(1L, as.integer(BEST_EPOCH))

message("Selected final epoch count: ", BEST_EPOCH)

rm(temp_model, tokenizer_inner, x_inner_train, x_inner_val)
k_clear_session()

# =============================================================================
# SECTION 9 — Fit FINAL tokenizer on all 80% train/validation text
# =============================================================================
# This is allowed because the 20% test partition remains completely untouched.
# The final tokenizer is the one saved for future inference.
# =============================================================================

final_tokenizer <- make_tokenizer(text_trainval)

x_trainval_final <- encode_text(final_tokenizer, text_trainval)
x_test           <- encode_text(final_tokenizer, text_test)

# Train/validation-only sequence coverage table.
trainval_lengths <- sequence_lengths(final_tokenizer, text_trainval)
padding_options  <- c(150, 200, 250, 300, 350, 400, 450)

coverage_table <- data.frame(
  Padding_Length    = padding_options,
  Abstracts_Covered = vapply(
    padding_options,
    function(p) sum(trainval_lengths <= p),
    FUN.VALUE = integer(1)
  ),
  Coverage_Percent = vapply(
    padding_options,
    function(p) round(mean(trainval_lengths <= p) * 100, 1),
    FUN.VALUE = numeric(1)
  )
)

message("\nTrain/validation sequence coverage:")
print(coverage_table)

n_trainval_truncated <- sum(trainval_lengths > MAX_LEN)
message(
  "At MAX_LEN=", MAX_LEN, ": ",
  length(trainval_lengths) - n_trainval_truncated,
  "/", length(trainval_lengths),
  " train/validation abstracts covered (",
  round(mean(trainval_lengths <= MAX_LEN) * 100, 1), "%)."
)

# Task-specific vocabulary inspection from the FINAL train/validation tokenizer.
vocab_table <- data.frame(
  Word  = names(final_tokenizer$word_index),
  Index = as.integer(unlist(final_tokenizer$word_index)),
  stringsAsFactors = FALSE
) |>
  arrange(Index)

fever_idx <- final_tokenizer$word_index[["fever"]]
if (is.null(fever_idx)) {
  warning("'fever' is not present in the final train/validation vocabulary.")
} else {
  message("'fever' final tokenizer index: ", fever_idx)
}

# =============================================================================
# SECTION 10 — Fresh FINAL model trained on the complete 80%
# =============================================================================

message("\n", strrep("=", 60))
message("FINAL MODEL — fresh model trained on complete 80%")
message(strrep("=", 60))

set.seed(SEED)
tensorflow::set_random_seed(SEED)

final_model <- build_model() |> compile_model()

history_final <- final_model |> fit(
  x            = x_trainval_final,
  y            = y_trainval,
  batch_size   = BATCH_SIZE,
  epochs       = BEST_EPOCH,
  class_weight = make_class_weights(y_trainval),
  verbose      = 2
)

# =============================================================================
# SECTION 11 — One-time evaluation on untouched 20% test set
# =============================================================================

message("\n", strrep("=", 60))
message("TEST SET EVALUATION — first use of held-out test partition")
message(strrep("=", 60))

test_keras <- final_model |> evaluate(x_test, y_test, verbose = 0)
test_probs <- as.vector(final_model |> predict(x_test, verbose = 0))
test_preds <- as.integer(test_probs >= THRESHOLD)
m_test     <- eval_metrics(y_test, test_probs, threshold = THRESHOLD)

conf_test <- table(
  Actual    = factor(y_test, levels = c(0, 1)),
  Predicted = factor(test_preds, levels = c(0, 1))
)

message("\nConfusion matrix:")
print(conf_test)

message("\nTest loss    : ", round(unname(test_keras["loss"]), 4))
message("Test accuracy: ", round(unname(test_keras["accuracy"]), 4))
message("Test AUC     : ", round(unname(test_keras["auc"]), 4))
message("Threshold    : ", THRESHOLD, " (selected from OOF CV only)")
message("Precision    : ", round(m_test$precision, 3))
message("Recall       : ", round(m_test$recall, 3))
message("F1-score     : ", round(m_test$F1, 3))
message("Specificity  : ", round(m_test$specificity, 3))

pred_table <- data.frame(
  pmid       = pmids_test,
  true_label = y_test,
  pred_prob  = round(test_probs, 3),
  pred_label = test_preds,
  correct    = y_test == test_preds
)

misclass <- pred_table |> filter(!correct)
message("Misclassified: ", nrow(misclass), " of ", length(y_test))

# =============================================================================
# SECTION 12 — Save artifacts
# =============================================================================

out_dir <- here::here(paste0("output/model_", TARGET_LABEL, "_", DATA_SOURCE))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

write.csv(cv_df, file.path(out_dir, "cv_results.csv"), row.names = FALSE)
write.csv(oof_df, file.path(out_dir, "oof_predictions.csv"), row.names = FALSE)
write.csv(threshold_scan, file.path(out_dir, "threshold_scan_oof.csv"), row.names = FALSE)
write.csv(pred_table, file.path(out_dir, "final_predictions.csv"), row.names = FALSE)
write.csv(coverage_table, file.path(out_dir, "coverage_table_trainval.csv"), row.names = FALSE)
write.csv(head(vocab_table, 100), file.path(out_dir, "vocab_top100_trainval.csv"), row.names = FALSE)

cv_summary <- data.frame(
  metric = c("val_F1", "val_AUC", "val_precision", "val_recall", "val_specificity"),
  mean   = round(c(
    mean(cv_df$val_F1),
    mean(cv_df$val_AUC),
    mean(cv_df$val_prec),
    mean(cv_df$val_rec),
    mean(cv_df$val_spec)
  ), 4),
  sd = round(c(
    sd(cv_df$val_F1),
    sd(cv_df$val_AUC),
    sd(cv_df$val_prec),
    sd(cv_df$val_rec),
    sd(cv_df$val_spec)
  ), 4)
)

saveRDS(cv_summary, file.path(out_dir, "cv_summary.rds"))
saveRDS(history_inner, file.path(out_dir, "history_epoch_selection.rds"))
saveRDS(history_final, file.path(out_dir, "history_final_full80.rds"))

# Save the final train/validation-fitted tokenizer for inference.
save_text_tokenizer(final_tokenizer, file.path(out_dir, "tokenizer"))

# Save model.
model_dir <- file.path(out_dir, "final_model")
save_model_tf(final_model, model_dir)

representation_meta <- list(
  target_label        = TARGET_LABEL,
  data_source         = DATA_SOURCE,
  num_words           = NUM_WORDS,
  embedding_input_dim = VOCAB_SIZE,
  max_len             = MAX_LEN,
  token_filters       = TOKEN_FILTERS,
  padding             = "post",
  truncating          = "post",
  tokenizer_fit_scope = "complete_80_percent_trainval_only",
  split_seed          = SEED,
  test_fraction       = 0.20
)

saveRDS(representation_meta, file.path(out_dir, "representation_meta.rds"))

final_summary <- list(
  target_label   = TARGET_LABEL,
  data_source    = DATA_SOURCE,
  architecture   = ARCHITECTURE,
  seed           = SEED,
  k_folds        = K_FOLDS,
  n_total        = length(y_data),
  n_trainval     = length(y_trainval),
  n_test         = length(y_test),
  best_epoch     = BEST_EPOCH,
  cv_F1_mean     = round(mean(cv_df$val_F1), 4),
  cv_F1_sd       = round(sd(cv_df$val_F1), 4),
  cv_AUC_mean    = round(mean(cv_df$val_AUC), 4),
  cv_AUC_sd      = round(sd(cv_df$val_AUC), 4),
  threshold_selection_method = "pooled_out_of_fold_cv",
  oof_F1_at_threshold        = round(best_row$F1, 4),
  oof_precision_at_threshold = round(best_row$precision, 4),
  oof_recall_at_threshold    = round(best_row$recall, 4),
  test_loss        = round(unname(test_keras["loss"]), 4),
  test_accuracy    = round(unname(test_keras["accuracy"]), 4),
  test_AUC         = round(unname(test_keras["auc"]), 4),
  test_threshold   = THRESHOLD,
  test_F1          = round(m_test$F1, 4),
  test_precision   = round(m_test$precision, 4),
  test_recall      = round(m_test$recall, 4),
  test_specificity = round(m_test$specificity, 4),
  embedding_dim    = EMBEDDING_DIM,
  filters          = FILTERS,
  kernel_size      = KERNEL_SIZE,
  dropout          = DROPOUT_RATE,
  hidden_units     = HIDDEN_UNITS,
  max_len          = MAX_LEN,
  num_words        = NUM_WORDS,
  vocab_size       = VOCAB_SIZE,
  batch_size       = BATCH_SIZE,
  epochs_max       = EPOCHS,
  tokenizer_leakage_fixed = TRUE
)

saveRDS(final_summary, file.path(out_dir, "final_summary.rds"))

message("\nAll artifacts saved to: ", out_dir)
message("  cv_results.csv")
message("  oof_predictions.csv")
message("  threshold_scan_oof.csv")
message("  coverage_table_trainval.csv")
message("  vocab_top100_trainval.csv")
message("  tokenizer/                  — fitted on full 80% train/validation only")
message("  representation_meta.rds")
message("  final_model/")
message("  final_predictions.csv")
message("  final_summary.rds")
