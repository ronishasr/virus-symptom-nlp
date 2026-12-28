# CNN seed-robustness check -- mirrors the 3-seed ensembling already done for
# BERT (bert/run_bert_cv_optimization.py) so both architectures get the same
# stress-test before the CNN-vs-BERT comparison is treated as final. Does NOT
# modify or replace R/run_cnn_cv.R (the primary Run3 CNN result, which uses
# exactly ONE seed per fold) -- this is a separate, secondary check answering
# the same question already asked of BERT: is CNN's F1 a stable number, or a
# lucky single-seed draw?
#
# Same config as the primary run (VOCAB_SIZE, MAX_LEN=400, BATCH_SIZE,
# MIN_EPOCH_FLOOR, PATIENCE, architecture) -- only difference is 3 independent
# selection+refit fits per (label_condition, outer_fold) instead of 1, then
# ensembled exactly like BERT's optimization script: mean of the 3 seeds'
# inner_val probs -> threshold selected on that mean -> applied to the mean
# of the 3 seeds' outer_test probs. Per-seed results are ALSO kept (not just
# the ensemble), same as BERT's bert_cv_diagnostics.csv vs
# bert_ensemble_diagnostics.csv distinction.
#
# Refit models are NOT saved (this is a diagnostic run, not artifact-
# producing) -- 30 fits would be a lot of disk space for no downstream use.
#
# Run once in RStudio:
#   source("R/run_cnn_cv_seedcheck.R")
# Runs locally on CPU/GPU, no GPU handoff needed -- CNN training is fast
# (the primary run's 20 fits -- 10 selection + 10 refit -- finish in minutes
# on this machine). This script does 3x that: 60 fits total (30 selection +
# 30 refit), so expect roughly 3x the wall-clock time.
#
# Output: output/Run5_CNN_SeedCheck/
#   cnn_cv_diagnostics.csv       -- one row per (condition, fold, seed) = 30 rows
#   cnn_ensemble_diagnostics.csv -- one row per (condition, fold) ensemble = 10 rows
#   cnn_loss_curves.csv
#   cnn_oof_predictions.csv          -- per-seed outer_test predictions, 3600 rows
#   cnn_ensemble_oof_predictions.csv -- ensembled outer_test predictions, 1200 rows
#   cnn_run_metadata.json

library(keras)
library(tensorflow)
library(readr)
library(dplyr)
library(tibble)
library(here)
library(jsonlite)

VOCAB_SIZE <- 5000L
MAX_LEN <- 400L  # matches the primary run (R/run_cnn_cv.R) -- same config,
                 # only the seed-count changes, so this is a fair comparison
BATCH_SIZE <- 16L
SELECTION_MAX_EPOCHS <- 30L
PATIENCE <- 3L
MIN_EPOCH_FLOOR <- 8L  # same floor as the primary run, same rationale
K <- 5L
N_SEEDS <- 3L

OUT_DIR <- here::here("output", "Run5_CNN_SeedCheck")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

# Disjoint from the primary run's 11xx/12xx/13xx/14xx seed ranges so
# provenance stays unambiguous if both scripts' logs are ever compared.
SEED_SELECTION_BASE <- list(gold = 5100L, regex = 5200L)
SEED_REFIT_BASE      <- list(gold = 5300L, regex = 5400L)

get_seed <- function(stage, label_condition, outer_fold, seed_idx) {
  base <- (if (stage == "selection") SEED_SELECTION_BASE else SEED_REFIT_BASE)[[label_condition]]
  base + (outer_fold - 1) * (N_SEEDS + 1) + seed_idx  # +1 spacing keeps fold blocks non-overlapping; seed_idx is 0-indexed
}

compute_metrics <- function(y_true, y_pred) {
  tp <- sum(y_true == 1 & y_pred == 1)
  fp <- sum(y_true == 0 & y_pred == 1)
  tn <- sum(y_true == 0 & y_pred == 0)
  fn <- sum(y_true == 1 & y_pred == 0)
  precision <- if ((tp + fp) > 0) tp / (tp + fp) else 0
  recall <- if ((tp + fn) > 0) tp / (tp + fn) else 0
  specificity <- if ((tn + fp) > 0) tn / (tn + fp) else 0
  list(
    TP = tp, FP = fp, FN = fn, TN = tn,
    accuracy = round((tp + tn) / (tp + tn + fp + fn), 4),
    precision = round(precision, 4),
    recall = round(recall, 4),
    specificity = round(specificity, 4),
    f1 = round(if ((precision + recall) > 0) 2 * precision * recall / (precision + recall) else 0, 4)
  )
}

compute_class_weights <- function(y) {
  n <- length(y); n1 <- sum(y == 1); n0 <- n - n1
  list(w0 = n / (2 * n0), w1 = n / (2 * n1))
}

# Candidate thresholds = every unique predicted probability, plus 0.5
# explicitly. Selects the threshold maximizing F1 against Gold; ties broken
# by the candidate closest to 0.5. Identical rule to the primary run.
select_threshold <- function(probs, y_true_gold) {
  candidates <- sort(unique(c(probs, 0.5)))
  f1s <- vapply(candidates, function(th) {
    pred <- as.integer(probs > th)
    compute_metrics(y_true_gold, pred)$f1
  }, numeric(1))
  best_f1 <- max(f1s)
  tied <- candidates[f1s == best_f1]
  list(threshold = tied[which.min(abs(tied - 0.5))], f1 = best_f1)
}

get_tf_device <- function() {
  has_gpu <- tryCatch(length(tensorflow::tf$config$list_physical_devices("GPU")) > 0, error = function(e) FALSE)
  if (isTRUE(has_gpu)) "GPU" else "CPU"
}

build_cnn <- function(vocab_size, max_length) {
  model <- keras_model_sequential() %>%
    layer_embedding(vocab_size, 64, input_length = max_length) %>%
    layer_dropout(0.5) %>%
    layer_conv_1d(filters = 64, kernel_size = 3, activation = "relu") %>%
    layer_global_max_pooling_1d() %>%
    layer_dense(64, activation = "relu") %>%
    layer_dropout(0.5) %>%
    layer_dense(1, activation = "sigmoid")
  model %>% compile(optimizer = "adam", loss = "binary_crossentropy", metrics = c("accuracy"))
  model
}

to_seq_with <- function(tok, texts) pad_sequences(texts_to_sequences(tok, texts), maxlen = MAX_LEN)

# Manual epoch-by-epoch training loop with the MIN_EPOCH_FLOOR-gated early
# stop -- identical logic to the primary run (R keras doesn't support
# start_from_epoch). Returns the trained model, its best-epoch weights
# already restored, plus the selection bookkeeping needed by the caller.
train_selection <- function(x_train, y_train, x_val, y_val_gold, cw, seed) {
  set.seed(seed); tensorflow::set_random_seed(seed)
  model <- build_cnn(VOCAB_SIZE, MAX_LEN)

  val_loss_history <- numeric(0); train_loss_history <- numeric(0)
  best_val_loss <- Inf; best_epoch <- NA_integer_; best_weights <- NULL
  epochs_since_improvement <- 0L

  for (ep in seq_len(SELECTION_MAX_EPOCHS)) {
    history_ep <- model %>% fit(
      x_train, y_train, epochs = 1L, batch_size = BATCH_SIZE, verbose = 0,
      validation_data = list(x_val, y_val_gold),
      class_weight = list("0" = cw$w0, "1" = cw$w1)
    )
    val_loss_ep <- history_ep$metrics$val_loss[1]
    train_loss_history <- c(train_loss_history, history_ep$metrics$loss[1])
    val_loss_history <- c(val_loss_history, val_loss_ep)

    if (val_loss_ep < best_val_loss) {
      best_val_loss <- val_loss_ep; best_epoch <- ep
      best_weights <- keras::get_weights(model); epochs_since_improvement <- 0L
    } else {
      epochs_since_improvement <- epochs_since_improvement + 1L
    }
    if (ep >= MIN_EPOCH_FLOOR && epochs_since_improvement >= PATIENCE) break
  }
  keras::set_weights(model, best_weights)

  list(
    model = model, best_epoch = best_epoch, stopping_epoch = length(val_loss_history),
    min_val_loss = best_val_loss,
    train_loss_history = train_loss_history, val_loss_history = val_loss_history
  )
}

# ============================================================================
# LOAD DATA + SHARED NESTED-CV ASSIGNMENT -- identical to the primary run
# ============================================================================

cat("Loading datasets and shared nested-CV assignment...\n")

gold <- read_csv(here::here("data", "CoV_Fever_GoldenLabels.csv"), col_types = cols(.default = "c")) %>%
  mutate(pmid = as.character(pmid), gold_label = as.integer(Fever_MainText_Gold)) %>%
  filter(!is.na(abstract), !is.na(gold_label)) %>%
  select(pmid, abstract, gold_label)

regex <- read_csv(here::here("data", "CoV_Fever_RegexLabels_600.csv"), col_types = cols(.default = "c")) %>%
  mutate(pmid = as.character(pmid), regex_label = as.integer(Fever_MainText_Regex)) %>%
  filter(!is.na(regex_label)) %>%
  select(pmid, regex_label)

full_data <- gold %>% inner_join(regex, by = "pmid")
stopifnot(nrow(full_data) == 600)

nested <- read_csv(here::here("data", "fever_nested_cv_assignment.csv"), show_col_types = FALSE) %>%
  mutate(pmid = as.character(pmid))
stopifnot(nrow(nested) == 5 * 600, setequal(nested$pmid, full_data$pmid))

own_label_col <- function(label_condition) if (label_condition == "gold") "gold_label" else "regex_label"

# ============================================================================
# MAIN LOOP -- both label conditions, 5 outer folds, 3 seeds each
# ============================================================================

cv_log <- list(); ensemble_log <- list()
loss_curve_log <- list()
oof_log <- list(); ensemble_oof_log <- list()

for (label_condition in c("gold", "regex")) {
  own_col <- own_label_col(label_condition)
  cat("\n========== CNN SEED-CHECK:", toupper(label_condition), "labels -- 5 outer folds x", N_SEEDS, "seeds ==========\n")

  for (i in 1:K) {
    assign_i <- nested %>% filter(outer_fold == i)
    rows_i <- full_data %>% inner_join(assign_i, by = "pmid")
    stopifnot(nrow(rows_i) == 600)

    inner_train <- rows_i %>% filter(role == "inner_train")
    inner_val   <- rows_i %>% filter(role == "inner_val")
    outer_test  <- rows_i %>% filter(role == "outer_test")
    outer_train_pool <- rows_i %>% filter(role != "outer_test")

    seed_inner_val_probs <- list()   # seed_idx -> tibble(pmid, prob)
    seed_outer_test_probs <- list()  # seed_idx -> tibble(pmid, prob)

    for (seed_idx in 0:(N_SEEDS - 1)) {
      seed_sel <- get_seed("selection", label_condition, i, seed_idx)
      seed_refit <- get_seed("refit", label_condition, i, seed_idx)

      # ---------------- SELECTION FIT ----------------
      tok_sel <- text_tokenizer(num_words = VOCAB_SIZE, char_level = FALSE)
      fit_text_tokenizer(tok_sel, inner_train$abstract)
      x_inner_train <- to_seq_with(tok_sel, inner_train$abstract)
      y_inner_train_own <- inner_train[[own_col]]
      x_inner_val <- to_seq_with(tok_sel, inner_val$abstract)
      y_inner_val_gold <- inner_val$gold_label
      cw_sel <- compute_class_weights(y_inner_train_own)

      t0_sel <- Sys.time()
      sel <- train_selection(x_inner_train, y_inner_train_own, x_inner_val, y_inner_val_gold, cw_sel, seed_sel)
      elapsed_sel <- as.numeric(difftime(Sys.time(), t0_sel, units = "secs"))

      # Capture what's needed BEFORE discarding sel/its model below.
      selection_best_epoch <- sel$best_epoch
      selection_stopping_epoch <- sel$stopping_epoch
      selection_min_val_loss <- sel$min_val_loss

      inner_val_prob <- as.vector(sel$model %>% predict(x_inner_val, verbose = 0))
      seed_inner_val_probs[[as.character(seed_idx)]] <- tibble(pmid = inner_val$pmid, prob = inner_val_prob)

      thr_own <- select_threshold(inner_val_prob, y_inner_val_gold)

      loss_curve_log[[length(loss_curve_log) + 1]] <- tibble(
        arm = "CNN-SEEDCHECK", label_condition = label_condition, outer_fold = i, seed_idx = seed_idx, stage = "selection",
        epoch = seq_along(sel$train_loss_history),
        train_loss = sel$train_loss_history, val_loss = sel$val_loss_history
      )
      rm(sel, tok_sel, x_inner_train, x_inner_val)  # selection fit discarded, only its decisions survive

      # ---------------- FINAL REFIT ----------------
      # Fresh model/tokenizer, full outer_train_pool, own label, exactly
      # selection_best_epoch epochs, no early stopping -- same rule as the
      # primary run.
      tok_refit <- text_tokenizer(num_words = VOCAB_SIZE, char_level = FALSE)
      fit_text_tokenizer(tok_refit, outer_train_pool$abstract)
      x_refit <- to_seq_with(tok_refit, outer_train_pool$abstract)
      y_refit_own <- outer_train_pool[[own_col]]
      cw_refit <- compute_class_weights(y_refit_own)

      set.seed(seed_refit); tensorflow::set_random_seed(seed_refit)
      model_refit <- build_cnn(VOCAB_SIZE, MAX_LEN)
      t0_refit <- Sys.time()
      history_refit <- model_refit %>% fit(
        x_refit, y_refit_own, epochs = selection_best_epoch, batch_size = BATCH_SIZE, verbose = 0,
        class_weight = list("0" = cw_refit$w0, "1" = cw_refit$w1)
      )
      elapsed_refit <- as.numeric(difftime(Sys.time(), t0_refit, units = "secs"))

      loss_curve_log[[length(loss_curve_log) + 1]] <- tibble(
        arm = "CNN-SEEDCHECK", label_condition = label_condition, outer_fold = i, seed_idx = seed_idx, stage = "refit",
        epoch = seq_along(history_refit$metrics$loss),
        train_loss = history_refit$metrics$loss, val_loss = NA_real_
      )

      # ---------------- OUTER EVAL (per-seed, own threshold) ----------------
      x_outer_test <- to_seq_with(tok_refit, outer_test$abstract)
      y_outer_test_gold <- outer_test$gold_label
      outer_test_prob <- as.vector(model_refit %>% predict(x_outer_test, verbose = 0))
      seed_outer_test_probs[[as.character(seed_idx)]] <- tibble(pmid = outer_test$pmid, prob = outer_test_prob)

      pred_seed <- as.integer(outer_test_prob > thr_own$threshold)
      m_seed <- compute_metrics(y_outer_test_gold, pred_seed)

      cat("  [", toupper(label_condition), "] outer_fold", i, "seed", seed_idx,
          "- selection_best_epoch:", selection_best_epoch, " selected_threshold:", round(thr_own$threshold, 3),
          " | outer-test f1:", m_seed$f1, "\n")

      cv_log[[length(cv_log) + 1]] <- tibble(
        arm = "CNN-SEEDCHECK", label_condition = label_condition, outer_fold = i, seed_idx = seed_idx,
        selection_seed = seed_sel, refit_seed = seed_refit,
        selection_best_epoch = selection_best_epoch, selection_stopping_epoch = selection_stopping_epoch,
        selection_min_gold_val_loss = round(selection_min_val_loss, 4),
        selected_threshold = round(thr_own$threshold, 4), threshold_selection_gold_val_f1 = thr_own$f1,
        accuracy = m_seed$accuracy, precision = m_seed$precision, recall = m_seed$recall,
        specificity = m_seed$specificity, f1 = m_seed$f1,
        TP = m_seed$TP, FP = m_seed$FP, TN = m_seed$TN, FN = m_seed$FN,
        elapsed_seconds_selection = round(elapsed_sel, 1), elapsed_seconds_refit = round(elapsed_refit, 1),
        device = get_tf_device()
      )

      oof_log[[length(oof_log) + 1]] <- tibble(
        pmid = outer_test$pmid, label_condition = label_condition, outer_fold = i, seed_idx = seed_idx,
        gold_label = y_outer_test_gold, pred_prob = round(outer_test_prob, 4),
        pred_label = pred_seed, threshold_used = round(thr_own$threshold, 4)
      )

      rm(model_refit, tok_refit, x_refit)
      keras::k_clear_session()  # this script runs 3x as many fits in one sitting as the
      # primary run (60 vs. 20) -- clearing the TF graph/session after each seed keeps
      # memory from creeping up over the longer run, same effect as the process restart
      # between runs that the primary script gets implicitly by being invoked separately
    }

    # ---------------- ENSEMBLE: mean of 3 seeds' probs, same rule as BERT ----------------
    ens_val <- bind_rows(seed_inner_val_probs) %>%
      group_by(pmid) %>% summarise(prob = mean(prob), .groups = "drop") %>%
      left_join(inner_val %>% select(pmid, gold_label), by = "pmid")
    ens_thr <- select_threshold(ens_val$prob, ens_val$gold_label)

    ens_test <- bind_rows(seed_outer_test_probs) %>%
      group_by(pmid) %>% summarise(prob = mean(prob), .groups = "drop") %>%
      left_join(outer_test %>% select(pmid, gold_label), by = "pmid")
    ens_pred <- as.integer(ens_test$prob > ens_thr$threshold)
    m_ens <- compute_metrics(ens_test$gold_label, ens_pred)

    cat("  [", toupper(label_condition), "] outer_fold", i, "- 3-seed ENSEMBLE outer-test f1:", m_ens$f1, "\n")

    ensemble_log[[length(ensemble_log) + 1]] <- tibble(
      arm = "CNN-SEEDCHECK-ENSEMBLE", label_condition = label_condition, outer_fold = i, n_seeds = N_SEEDS,
      ensemble_threshold = round(ens_thr$threshold, 4), ensemble_inner_val_f1 = round(ens_thr$f1, 4),
      accuracy = m_ens$accuracy, precision = m_ens$precision, recall = m_ens$recall,
      specificity = m_ens$specificity, f1 = m_ens$f1,
      TP = m_ens$TP, FP = m_ens$FP, TN = m_ens$TN, FN = m_ens$FN
    )
    ensemble_oof_log[[length(ensemble_oof_log) + 1]] <- tibble(
      pmid = ens_test$pmid, label_condition = label_condition, outer_fold = i,
      gold_label = ens_test$gold_label, pred_prob = round(ens_test$prob, 4),
      pred_label = ens_pred, threshold_used = round(ens_thr$threshold, 4)
    )
  }
}

# ============================================================================
# SAVE
# ============================================================================

cnn_cv_diagnostics <- bind_rows(cv_log)
write_csv(cnn_cv_diagnostics, file.path(OUT_DIR, "cnn_cv_diagnostics.csv"))
cat("\n✓ Saved cnn_cv_diagnostics.csv (", nrow(cnn_cv_diagnostics), "rows )\n")

cnn_ensemble_diagnostics <- bind_rows(ensemble_log)
write_csv(cnn_ensemble_diagnostics, file.path(OUT_DIR, "cnn_ensemble_diagnostics.csv"))
cat("✓ Saved cnn_ensemble_diagnostics.csv (", nrow(cnn_ensemble_diagnostics), "rows )\n")

cnn_loss_curves <- bind_rows(loss_curve_log)
write_csv(cnn_loss_curves, file.path(OUT_DIR, "cnn_loss_curves.csv"))
cat("✓ Saved cnn_loss_curves.csv (", nrow(cnn_loss_curves), "rows )\n")

cnn_oof_predictions <- bind_rows(oof_log)
stopifnot(nrow(cnn_oof_predictions) == 3600)  # 600 papers x 2 conditions x 3 seeds
write_csv(cnn_oof_predictions, file.path(OUT_DIR, "cnn_oof_predictions.csv"))
cat("✓ Saved cnn_oof_predictions.csv (", nrow(cnn_oof_predictions), "rows )\n")

cnn_ensemble_oof_predictions <- bind_rows(ensemble_oof_log)
stopifnot(nrow(cnn_ensemble_oof_predictions) == 1200)  # 600 papers x 2 conditions
write_csv(cnn_ensemble_oof_predictions, file.path(OUT_DIR, "cnn_ensemble_oof_predictions.csv"))
cat("✓ Saved cnn_ensemble_oof_predictions.csv (", nrow(cnn_ensemble_oof_predictions), "rows )\n")

run_metadata <- list(
  r_version = as.character(getRversion()),
  keras_version = as.character(utils::packageVersion("keras")),
  tensorflow_version = as.character(utils::packageVersion("tensorflow")),
  device = get_tf_device(),
  vocab_size = VOCAB_SIZE, max_len = MAX_LEN, batch_size = BATCH_SIZE,
  selection_max_epochs_ceiling = SELECTION_MAX_EPOCHS, early_stopping_patience = PATIENCE,
  min_epoch_floor = MIN_EPOCH_FLOOR, k_outer_folds = K, n_seeds = N_SEEDS,
  ensemble_rule = "mean of 3 seeds' inner_val probs -> threshold selected on that mean -> applied to mean of 3 seeds' outer_test probs (same rule as bert/run_bert_cv_optimization.py)",
  run_timestamp = as.character(Sys.time())
)
jsonlite::write_json(run_metadata, file.path(OUT_DIR, "cnn_run_metadata.json"), auto_unbox = TRUE, pretty = TRUE)
cat("✓ Saved cnn_run_metadata.json\n")

cat("\n✓ CNN seed-check complete: 30 fits (3 seeds x 2 conditions x 5 folds), no models saved.\n")
cat("  Compare against R/run_cnn_cv.R's single-seed Run3 result and BERT's seed variability the same way.\n")
