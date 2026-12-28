# CNN arm of the nested-CV gold-vs-regex comparison. See the approved plan:
#
# Per (label_condition in {gold, regex}, outer_fold in 1..5):
#
#   1. SELECTION FIT -- trains on 384 inner_train papers using the
#      condition's OWN label; early-stops against 96 inner_val papers,
#      ALWAYS scored with Gold labels regardless of training label; then
#      sweeps decision thresholds against those same inner_val Gold
#      predictions. Discarded after extracting selection_best_epoch and
#      selected_threshold -- not saved.
#
#   2. FINAL REFIT -- a freh model (new random init, fresh tokenizer, fresh
#      class weights) trained on all 480 outer-training papers (inner_train
#      + inner_val combined) using the condition's own label, for EXACTLY
#      selection_best_epoch epochs, no early stopping, no validation split.
#      This is the model that gets saved.
#
#   3. OUTER EVAL -- the refit model scores the untouched 120-paper
#      outer_test fold exactly once, blind, always against Gold. Scored both
#      at the selected threshold (primary) and at a fixed 0.5 (sensitivity).
#
# 4 conditions x 5 outer folds x 2 fits (selection + refit) = 20 CNN model
# fits. Only the 10 refit models are saved as artifacts.

library(keras)
library(tensorflow)
library(readr)
library(dplyr)
library(tibble)
library(here)
library(jsonlite)

VOCAB_SIZE <- 5000L
MAX_LEN <- 400L  # matches Phase 1's own coverage-based choice (text_preprocessing.R):
                 # ~90-92% of PMC-sourced abstracts fit without truncation at this
                 # length. The prior value here (150) had no documented rationale and
                 # was verified to truncate ~91% of the 600 golden abstracts -- far more
                 # aggressive than BERT's 512-token limit (13.3% truncated on the same
                 # papers), an unintended handicap on the CNN side of the comparison.
BATCH_SIZE <- 16L
SELECTION_MAX_EPOCHS <- 30L
PATIENCE <- 3L
MIN_EPOCH_FLOOR <- 8L  # early stopping cannot trigger before this many epochs --
                        # added after observing 2/5 Gold folds early-stop at epoch
                        # 1-2, while val_loss was still noise near ln(2) (~0.693),
                        # before the model had any real chance to start learning.
                        # Raised from an initial 5 -> 8 after a floor of 5 still
                        # wasn't enough for one fold (val_loss still flat/noisy at
                        # epoch 5); every fold that DID learn successfully needed
                        # 8-14 epochs before loss moved meaningfully, so 8 is the
                        # earliest point supported by the data actually observed.
K <- 5L

# Distinct, documented seed ranges per stage x label condition -- deterministic,
# not tuned, recorded in cnn_run_metadata.json below.
SEEDS_SELECTION <- list(gold = 1100L + 1:5, regex = 1200L + 1:5)
SEEDS_REFIT      <- list(gold = 1300L + 1:5, regex = 1400L + 1:5)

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

# Candidate thresholds = every unique predicted probability on inner_val,
# plus 0.5 explicitly (not a fixed grid). Selects the threshold maximizing
# F1 against Gold; ties broken by the candidate closest to 0.5.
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

# ============================================================================
# LOAD DATA + SHARED NESTED-CV ASSIGNMENT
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

dir.create(here::here("output", "models", "cnn", "gold"), recursive = TRUE, showWarnings = FALSE)
dir.create(here::here("output", "models", "cnn", "regex"), recursive = TRUE, showWarnings = FALSE)

to_seq_with <- function(tok, texts) {
  pad_sequences(
    texts_to_sequences(tok, texts),
    maxlen = MAX_LEN,
    padding = "post",
    truncating = "post"
  )
}

# ============================================================================
# MAIN LOOP -- both label conditions, 5 outer folds each
# ============================================================================

cv_log <- list()
loss_curve_log <- list()
oof_log <- list()

own_label_col <- function(label_condition) if (label_condition == "gold") "gold_label" else "regex_label"

for (label_condition in c("gold", "regex")) {
  own_col <- own_label_col(label_condition)
  cat("\n========== CNN ARM:", toupper(label_condition), "labels -- 5 outer folds (selection + refit) ==========\n")

  for (i in 1:K) {
    assign_i <- nested %>% filter(outer_fold == i)
    rows_i <- full_data %>% inner_join(assign_i, by = "pmid")
    stopifnot(nrow(rows_i) == 600)

    inner_train <- rows_i %>% filter(role == "inner_train")
    inner_val   <- rows_i %>% filter(role == "inner_val")
    outer_test  <- rows_i %>% filter(role == "outer_test")
    outer_train_pool <- rows_i %>% filter(role != "outer_test")
    stopifnot(nrow(inner_train) + nrow(inner_val) == nrow(outer_train_pool))

    # ---------------- SELECTION FIT ----------------
    seed_sel <- SEEDS_SELECTION[[label_condition]][i]

    tok_sel <- text_tokenizer(num_words = VOCAB_SIZE, char_level = FALSE)
    fit_text_tokenizer(tok_sel, inner_train$abstract)

    x_inner_train <- to_seq_with(tok_sel, inner_train$abstract)
    y_inner_train_own <- inner_train[[own_col]]
    x_inner_val <- to_seq_with(tok_sel, inner_val$abstract)
    y_inner_val_gold <- inner_val$gold_label

    cw_sel <- compute_class_weights(y_inner_train_own)

    set.seed(seed_sel)
    tensorflow::set_random_seed(seed_sel)
    model_sel <- build_cnn(VOCAB_SIZE, MAX_LEN)
    t0_sel <- Sys.time()

    # Manual epoch-by-epoch loop, not callback_early_stopping() -- this R
    # keras package doesn't support start_from_epoch (checked: errors with
    # "unused argument"), so the MIN_EPOCH_FLOOR is enforced by hand here.
    # best_val_loss/best_epoch tracking runs from epoch 1 as normal; only the
    # STOPPING decision is gated on having completed at least MIN_EPOCH_FLOOR
    # epochs, so a genuinely-best early epoch can still be selected -- it
    # just can't end training before the model had a fair chance to improve.
    val_loss_history <- numeric(0)
    train_loss_history <- numeric(0)
    best_val_loss <- Inf
    best_epoch <- NA_integer_
    best_weights <- NULL
    epochs_since_improvement <- 0L

    for (ep in seq_len(SELECTION_MAX_EPOCHS)) {
      history_ep <- model_sel %>% fit(
        x_inner_train, y_inner_train_own, epochs = 1L, batch_size = BATCH_SIZE, verbose = 0,
        validation_data = list(x_inner_val, y_inner_val_gold),
        class_weight = list("0" = cw_sel$w0, "1" = cw_sel$w1)
      )
      val_loss_ep <- history_ep$metrics$val_loss[1]
      train_loss_history <- c(train_loss_history, history_ep$metrics$loss[1])
      val_loss_history <- c(val_loss_history, val_loss_ep)

      if (val_loss_ep < best_val_loss) {
        best_val_loss <- val_loss_ep
        best_epoch <- ep
        best_weights <- keras::get_weights(model_sel)
        epochs_since_improvement <- 0L
      } else {
        epochs_since_improvement <- epochs_since_improvement + 1L
      }

      if (ep >= MIN_EPOCH_FLOOR && epochs_since_improvement >= PATIENCE) break
    }

    keras::set_weights(model_sel, best_weights)  # restore_best_weights equivalent
    elapsed_sel <- as.numeric(difftime(Sys.time(), t0_sel, units = "secs"))

    selection_best_epoch <- best_epoch
    selection_stopping_epoch <- length(val_loss_history)
    selection_min_gold_val_loss <- best_val_loss
    history_sel <- list(metrics = list(loss = train_loss_history, val_loss = val_loss_history))  # for the loss-curve log below

    inner_val_prob <- as.vector(model_sel %>% predict(x_inner_val, verbose = 0))
    thr <- select_threshold(inner_val_prob, y_inner_val_gold)
    selected_threshold <- thr$threshold
    threshold_selection_gold_val_f1 <- thr$f1

    loss_curve_log[[length(loss_curve_log) + 1]] <- tibble(
      arm = "CNN", label_condition = label_condition, outer_fold = i, stage = "selection",
      epoch = seq_along(history_sel$metrics$loss),
      train_loss = history_sel$metrics$loss, val_loss = history_sel$metrics$val_loss
    )

    rm(model_sel, tok_sel)  # selection fit is discarded, only its epoch/threshold decisions survive

    # ---------------- FINAL REFIT ----------------
    seed_refit <- SEEDS_REFIT[[label_condition]][i]

    tok_refit <- text_tokenizer(num_words = VOCAB_SIZE, char_level = FALSE)
    fit_text_tokenizer(tok_refit, outer_train_pool$abstract)

    x_refit <- to_seq_with(tok_refit, outer_train_pool$abstract)
    y_refit_own <- outer_train_pool[[own_col]]
    cw_refit <- compute_class_weights(y_refit_own)

    set.seed(seed_refit)
    tensorflow::set_random_seed(seed_refit)
    model_refit <- build_cnn(VOCAB_SIZE, MAX_LEN)
    t0_refit <- Sys.time()
    history_refit <- model_refit %>% fit(
      x_refit, y_refit_own, epochs = selection_best_epoch, batch_size = BATCH_SIZE, verbose = 0,
      class_weight = list("0" = cw_refit$w0, "1" = cw_refit$w1)
    )
    elapsed_refit <- as.numeric(difftime(Sys.time(), t0_refit, units = "secs"))

    loss_curve_log[[length(loss_curve_log) + 1]] <- tibble(
      arm = "CNN", label_condition = label_condition, outer_fold = i, stage = "refit",
      epoch = seq_along(history_refit$metrics$loss),
      train_loss = history_refit$metrics$loss, val_loss = NA_real_
    )

    # ---------------- OUTER EVAL (blind, once) ----------------
    x_outer_test <- to_seq_with(tok_refit, outer_test$abstract)
    y_outer_test_gold <- outer_test$gold_label

    outer_test_prob <- as.vector(model_refit %>% predict(x_outer_test, verbose = 0))
    pred_selected <- as.integer(outer_test_prob > selected_threshold)
    pred_at_05 <- as.integer(outer_test_prob > 0.5)

    m_sel <- compute_metrics(y_outer_test_gold, pred_selected)
    m_05  <- compute_metrics(y_outer_test_gold, pred_at_05)

    cat("  [", toupper(label_condition), "] outer_fold", i,
        "- selection_best_epoch:", selection_best_epoch, " selected_threshold:", round(selected_threshold, 3),
        " | outer-test f1:", m_sel$f1, " (f1 @0.5:", m_05$f1, ")\n")

    cv_log[[length(cv_log) + 1]] <- tibble(
      arm = "CNN", label_condition = label_condition, outer_fold = i,
      selection_n_train = nrow(inner_train), selection_n_val = nrow(inner_val), refit_n_train = nrow(outer_train_pool),
      selection_seed = seed_sel, refit_seed = seed_refit,
      selection_best_epoch = selection_best_epoch, selection_stopping_epoch = selection_stopping_epoch,
      selection_min_gold_val_loss = round(selection_min_gold_val_loss, 4),
      selected_threshold = round(selected_threshold, 4), threshold_selection_gold_val_f1 = threshold_selection_gold_val_f1,
      train_label_positive_count = sum(y_refit_own == 1),
      gold_val_positive_count = sum(y_inner_val_gold == 1),
      gold_test_positive_count = sum(y_outer_test_gold == 1),
      accuracy = m_sel$accuracy, precision = m_sel$precision, recall = m_sel$recall,
      specificity = m_sel$specificity, f1 = m_sel$f1,
      TP = m_sel$TP, FP = m_sel$FP, TN = m_sel$TN, FN = m_sel$FN,
      accuracy_at_05 = m_05$accuracy, precision_at_05 = m_05$precision, recall_at_05 = m_05$recall,
      specificity_at_05 = m_05$specificity, f1_at_05 = m_05$f1,
      elapsed_seconds_selection = round(elapsed_sel, 1), elapsed_seconds_refit = round(elapsed_refit, 1),
      device = get_tf_device(), vocab_size = VOCAB_SIZE, max_seq_len = MAX_LEN, batch_size = BATCH_SIZE
    )

    oof_log[[length(oof_log) + 1]] <- tibble(
      pmid = outer_test$pmid, label_condition = label_condition, outer_fold = i,
      gold_label = y_outer_test_gold,
      pred_prob = round(outer_test_prob, 4),
      pred_label = pred_selected, threshold_used = round(selected_threshold, 4),
      pred_label_at_05 = pred_at_05
    )

    save_model_tf(model_refit, here::here("output", "models", "cnn", label_condition, paste0("outer_fold_", i)))
    save_text_tokenizer(tok_refit, here::here("output", "models", "cnn", label_condition, paste0("outer_fold_", i, "_tokenizer")))
  }
}

# ============================================================================
# SAVE
# ============================================================================

cnn_cv_diagnostics <- bind_rows(cv_log)
write_csv(cnn_cv_diagnostics, here::here("output", "cnn_cv_diagnostics.csv"))
cat("\n✓ Saved output/cnn_cv_diagnostics.csv (", nrow(cnn_cv_diagnostics), "rows )\n")

cnn_loss_curves <- bind_rows(loss_curve_log)
write_csv(cnn_loss_curves, here::here("output", "cnn_loss_curves.csv"))
cat("✓ Saved output/cnn_loss_curves.csv (", nrow(cnn_loss_curves), "rows )\n")

cnn_oof_predictions <- bind_rows(oof_log)
stopifnot(
  nrow(cnn_oof_predictions) == 1200,  # 600 papers x 2 label conditions, each scored once per condition
  !anyDuplicated(cnn_oof_predictions %>% select(pmid, label_condition))
)
write_csv(cnn_oof_predictions, here::here("output", "cnn_oof_predictions.csv"))
cat("✓ Saved output/cnn_oof_predictions.csv (", nrow(cnn_oof_predictions), "rows )\n")

run_metadata <- list(
  r_version = as.character(getRversion()),
  keras_version = as.character(utils::packageVersion("keras")),
  tensorflow_version = as.character(utils::packageVersion("tensorflow")),
  tf_backend_version = as.character(tensorflow::tf_version()),
  device = get_tf_device(),
  seeds_selection = list(gold = SEEDS_SELECTION$gold, regex = SEEDS_SELECTION$regex),
  seeds_refit = list(gold = SEEDS_REFIT$gold, regex = SEEDS_REFIT$regex),
  vocab_size = VOCAB_SIZE, max_len = MAX_LEN, batch_size = BATCH_SIZE,
  selection_max_epochs_ceiling = SELECTION_MAX_EPOCHS, early_stopping_patience = PATIENCE,
  min_epoch_floor = MIN_EPOCH_FLOOR,
  k_outer_folds = K,
  threshold_selection_rule = "argmax F1 over unique inner_val probabilities + 0.5, ties -> closest to 0.5",
  refit_rule = "fresh model, trained on full 480-paper outer_train_pool for exactly selection_best_epoch epochs, no early stopping",
  run_timestamp = as.character(Sys.time())
)
jsonlite::write_json(run_metadata, here::here("output", "cnn_run_metadata.json"), auto_unbox = TRUE, pretty = TRUE)
cat("✓ Saved output/cnn_run_metadata.json\n")

cat("\n✓ CNN arm complete: 20 fits (10 selection + 10 refit) across 2 label conditions x 5 outer folds.\n")
cat("  10 refit models saved under output/models/cnn/{gold,regex}/outer_fold_{1..5}/\n")
