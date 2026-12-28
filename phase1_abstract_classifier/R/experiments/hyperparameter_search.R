# =============================================================================
# Experiment: Hyperparameter Search — 5-Fold CV, leakage-safe (Conv1D only)
# =============================================================================
# Replaces the old augmented_hyperparameter_search.R, which:
#   (a) ranked its 16 combinations by TEST_F1 (leaked, later fixed to val_F1),
#   (b) used a single 70/15/15 split with no CV (no error bars),
#   (c) used the globally-tokenized preprocessed_data.rds — the tokenizer
#       leak found and fixed elsewhere this project (vocabulary fit on the
#       whole dataset, including test, before any split),
#   (d) trained on augmented (token-dropout) data, a confound not present
#       in the real production pipeline.
#
# This version fixes all four: 80/20 split (test reserved, NEVER touched),
# 5-fold CV per combination on the 80%, a fresh tokenizer fit per fold on
# that fold's own training text only, per-combination OOF threshold
# selection, no augmentation — exactly the same conditions as the real
# production model and the rebuilt architecture_comparison.R.
#
# Run this script ONCE PER CORPUS (flip DATA_SOURCE below).
# =============================================================================

library(keras)
library(tensorflow)
library(dplyr)
library(here)

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_SOURCE  <- "manual"   # "manual" or "pmc" — run once per corpus
ARCHITECTURE <- "Conv1D"   # fixed — this searches hyperparameters, not architecture
SEED         <- 42
K_FOLDS      <- 5
BATCH_SIZE   <- 16
EPOCHS       <- 30
THRESHOLD_GRID <- seq(0.05, 0.95, by = 0.01)

param_grid <- expand.grid(
  embedding_dim = c(64, 128),
  filters       = c(64, 128),
  kernel_size   = c(3, 5),
  dropout       = c(0.3, 0.5),
  stringsAsFactors = FALSE
)
HIDDEN_UNITS <- 64

message("=== Hyperparameter grid: ", nrow(param_grid), " combinations ===")
print(param_grid)


# =============================================================================
# SECTION 1 — Load CLEANED text (not pre-tokenized sequences)
# =============================================================================

pre_dir <- here::here(paste0(
  "output/preprocessed_", ifelse(DATA_SOURCE == "manual", "maintext", "pmc")
))

clean_path <- file.path(pre_dir, "cleaned_data.rds")
meta_path  <- file.path(pre_dir, "preprocessing_meta.rds")

if (!file.exists(clean_path))
  stop("cleaned_data.rds not found. Run text_preprocessing_corrected.R first.")

clean_data <- readRDS(clean_path)
meta       <- readRDS(meta_path)

texts  <- as.character(clean_data$text)
y_data <- as.integer(clean_data$label)

NUM_WORDS     <- if (!is.null(meta$NUM_WORDS)) meta$NUM_WORDS else 5000
MAX_LEN       <- if (!is.null(meta$MAX_LEN)) meta$MAX_LEN else 400
TOKEN_FILTERS <- if (!is.null(meta$TOKEN_FILTERS)) {
  meta$TOKEN_FILTERS
} else {
  '!"#$%&()*+,./;<=>?@[\\]^_`{|}~\t\n'
}
VOCAB_SIZE <- NUM_WORDS

message("\n=== Loaded cleaned data ===")
message("Data source  : ", DATA_SOURCE)
message("Papers       : ", length(y_data),
        "  (", sum(y_data == 1), " pos | ", sum(y_data == 0), " neg)")


# =============================================================================
# SECTION 2 — Stratified 80 / 20 split, BEFORE any tokenizer is fit
# The 20% test set is reserved here but NEVER touched anywhere in this
# script — this experiment only ranks combinations from CV evidence.
# =============================================================================

set.seed(SEED)

pos_all <- which(y_data == 1)
neg_all <- which(y_data == 0)

pos_test <- sample(pos_all, floor(0.20 * length(pos_all)))
neg_test <- sample(neg_all, floor(0.20 * length(neg_all)))
test_idx <- c(pos_test, neg_test)

trainval_idx <- setdiff(seq_along(y_data), test_idx)

text_trainval <- texts[trainval_idx]
y_trainval    <- y_data[trainval_idx]

message("\n=== 80 / 20 split ===")
message("Train+Val (80%): ", length(y_trainval),
        "  |  Test (20%, reserved, NOT used in this script): ", length(test_idx))


# =============================================================================
# SECTION 3 — Build stratified fold assignments (shared across combinations)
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

message("\nFold sizes (val papers per fold):")
print(table(fold_membership))


# =============================================================================
# SECTION 4 — Tokenizer helpers, model builder (parameterized), metrics
# =============================================================================

make_tokenizer <- function(train_text) {
  tok <- text_tokenizer(num_words = NUM_WORDS, oov_token = "<OOV>",
                        filters = TOKEN_FILTERS)
  tok |> fit_text_tokenizer(train_text)
  tok
}

encode_text <- function(tokenizer, text) {
  pad_sequences(texts_to_sequences(tokenizer, text),
                maxlen = MAX_LEN, padding = "post", truncating = "post")
}

build_model <- function(embedding_dim, filters, kernel_size, dropout) {
  keras_model_sequential(name = "hp_search_conv1d") |>
    layer_embedding(input_dim = VOCAB_SIZE, output_dim = embedding_dim,
                     input_length = MAX_LEN, name = "embedding") |>
    layer_conv_1d(filters = filters, kernel_size = kernel_size,
                  activation = "relu", name = "conv") |>
    layer_global_max_pooling_1d(name = "pool") |>
    layer_dense(units = HIDDEN_UNITS, activation = "relu", name = "hidden") |>
    layer_dropout(rate = dropout, name = "dropout") |>
    layer_dense(units = 1, activation = "sigmoid", name = "output")
}

make_class_weights <- function(y) {
  counts <- table(y)
  wts    <- list()
  for (i in seq_along(counts))
    wts[[as.character(i - 1)]] <- sum(counts) / (length(counts) * counts[i])
  wts
}

eval_metrics <- function(y_true, y_prob, threshold = 0.5) {
  y_pred <- as.integer(y_prob >= threshold)
  conf   <- table(Actual = y_true, Predicted = y_pred)
  tp <- if ("1" %in% rownames(conf) && "1" %in% colnames(conf)) conf["1","1"] else 0L
  fp <- if ("0" %in% rownames(conf) && "1" %in% colnames(conf)) conf["0","1"] else 0L
  fn <- if ("1" %in% rownames(conf) && "0" %in% colnames(conf)) conf["1","0"] else 0L
  tn <- if ("0" %in% rownames(conf) && "0" %in% colnames(conf)) conf["0","0"] else 0L
  prec <- if ((tp + fp) > 0) tp / (tp + fp) else NA_real_
  rec  <- if ((tp + fn) > 0) tp / (tp + fn) else NA_real_
  f1   <- if (!is.na(prec) && !is.na(rec) && (prec + rec) > 0)
            2 * prec * rec / (prec + rec) else NA_real_
  spec <- if ((tn + fp) > 0) tn / (tn + fp) else NA_real_
  list(TP=tp, FP=fp, FN=fn, TN=tn, precision=prec, recall=rec, F1=f1, specificity=spec)
}


# =============================================================================
# SECTION 5 — 5-fold CV per hyperparameter combination: fresh tokenizer per
# fold (fit on that fold's training text only), per-combination OOF
# threshold selection.
# =============================================================================

combo_summary <- vector("list", nrow(param_grid))

for (i in seq_len(nrow(param_grid))) {
  p <- param_grid[i, ]
  combo_label <- sprintf("Combo %02d | emb=%d fil=%d ker=%d drop=%.1f",
                         i, p$embedding_dim, p$filters, p$kernel_size, p$dropout)
  message("\n", strrep("=", 60))
  message(combo_label)
  message(strrep("=", 60))

  oof_list  <- vector("list", K_FOLDS)
  fold_info <- vector("list", K_FOLDS)

  for (k in seq_len(K_FOLDS)) {
    seed_k <- SEED + k
    set.seed(seed_k)
    tensorflow::set_random_seed(seed_k)

    val_mask   <- fold_membership == k
    train_mask <- !val_mask

    text_tr <- text_trainval[train_mask]; y_tr <- y_trainval[train_mask]
    text_vl <- text_trainval[val_mask];   y_vl <- y_trainval[val_mask]

    tokenizer_k <- make_tokenizer(text_tr)
    x_tr <- encode_text(tokenizer_k, text_tr)
    x_vl <- encode_text(tokenizer_k, text_vl)

    model_k <- build_model(p$embedding_dim, p$filters, p$kernel_size, p$dropout)
    model_k |> compile(
      loss      = "binary_crossentropy",
      optimizer = optimizer_adam(learning_rate = 1e-3),
      metrics   = list("accuracy", metric_auc(name = "auc"))
    )

    cb_k <- list(
      callback_early_stopping(monitor = "val_loss", patience = 5,
                              restore_best_weights = TRUE, verbose = 0),
      callback_reduce_lr_on_plateau(monitor = "val_loss", factor = 0.5,
                                    patience = 3, min_lr = 1e-6, verbose = 0)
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
    auc_k     <- unlist(history_k$metrics$val_auc)[best_ep]

    fold_info[[k]] <- data.frame(
      fold = k, val_AUC = round(auc_k, 4),
      val_loss = round(min(unlist(history_k$metrics$val_loss)), 4),
      epochs_run = length(history_k$metrics$loss), best_epoch = best_ep
    )
    oof_list[[k]] <- data.frame(fold = k, y_true = y_vl, y_prob = val_probs)

    rm(model_k, history_k, tokenizer_k, x_tr, x_vl)
    k_clear_session()
  }

  oof_df <- bind_rows(oof_list)

  threshold_scan <- bind_rows(lapply(THRESHOLD_GRID, function(t) {
    m <- eval_metrics(oof_df$y_true, oof_df$y_prob, threshold = t)
    data.frame(threshold = t, F1 = m$F1, precision = m$precision,
               recall = m$recall, specificity = m$specificity)
  }))
  best_row       <- threshold_scan[which.max(threshold_scan$F1), ]
  combo_threshold <- best_row$threshold

  fold_scored <- lapply(seq_len(K_FOLDS), function(k) {
    fold_oof <- oof_df[oof_df$fold == k, ]
    m_k <- eval_metrics(fold_oof$y_true, fold_oof$y_prob, threshold = combo_threshold)
    cbind(fold_info[[k]],
          val_F1   = round(m_k$F1, 4),
          val_prec = round(m_k$precision, 4),
          val_rec  = round(m_k$recall, 4),
          val_spec = round(m_k$specificity, 4))
  })
  fold_df <- bind_rows(fold_scored)

  message("  Selected threshold = ", combo_threshold,
          "  |  CV F1 = ", round(mean(fold_df$val_F1), 3),
          " +/- ", round(sd(fold_df$val_F1), 3),
          "  |  CV AUC = ", round(mean(fold_df$val_AUC), 3),
          " +/- ", round(sd(fold_df$val_AUC), 3))

  combo_summary[[i]] <- data.frame(
    combo               = i,
    embedding_dim       = p$embedding_dim,
    filters              = p$filters,
    kernel_size          = p$kernel_size,
    dropout              = p$dropout,
    Selected_Threshold   = combo_threshold,
    CV_F1_mean           = round(mean(fold_df$val_F1), 4),
    CV_F1_sd             = round(sd(fold_df$val_F1), 4),
    CV_AUC_mean          = round(mean(fold_df$val_AUC), 4),
    CV_AUC_sd            = round(sd(fold_df$val_AUC), 4),
    CV_Prec_mean         = round(mean(fold_df$val_prec), 4),
    CV_Rec_mean          = round(mean(fold_df$val_rec), 4),
    CV_Spec_mean         = round(mean(fold_df$val_spec), 4)
  )
}

results <- bind_rows(combo_summary) |> arrange(desc(CV_F1_mean))


# =============================================================================
# SECTION 6 — Results
# =============================================================================

message("\n", strrep("=", 70))
message("HYPERPARAMETER SEARCH RESULTS — ", toupper(DATA_SOURCE),
        " corpus (ranked by CV F1)")
message("(5-fold CV, leakage-safe per-fold tokenizer; 20% test reserved, untouched)")
message(strrep("=", 70))
print(results, row.names = FALSE)

best <- results[1, ]
message("\n>>> WINNER (", DATA_SOURCE, "):")
message("  embedding_dim = ", best$embedding_dim)
message("  filters       = ", best$filters)
message("  kernel_size   = ", best$kernel_size)
message("  dropout       = ", best$dropout)
message("  CV F1         = ", best$CV_F1_mean, " +/- ", best$CV_F1_sd)
message("  CV AUC        = ", best$CV_AUC_mean, " +/- ", best$CV_AUC_sd)

out_dir <- here::here(paste0("output/experiments/hyperparameter_search_cv_", DATA_SOURCE))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(results, file.path(out_dir, "results_table.csv"), row.names = FALSE)
message("\nResults saved to: ", out_dir)
message("Run this script again with DATA_SOURCE set to the OTHER corpus")
message("to check whether the winning combination is consistent across both.")
