# Builds the shared nested-CV assignment: 5 outer folds (stratified on Gold),
# and within each outer rotation's 480-paper training pool, one stratified
# (on Gold) 80/20 inner split (384 inner_train / 96 inner_val). See the
#
# A paper's OUTER fold membership is fixed (assigned once). Its INNER role
# (inner_train vs inner_val) is rotation-specific: which 480 papers even form
# the pool changes each outer rotation, so a paper can be inner_val in one
# rotation's pool and inner_train in another's. Stored as one long table:
# outer_fold, pmid, role -- 5 x 600 = 3,000 rows. Every downstream script
# filters by outer_fold and role rather than juggling multiple files.
#
# Stratified on Gold only (not the Gold x Regex joint stratification used by
# the prior 10-fold design) -- final evaluation is always against Gold now,
# so Gold's own class balance is what has to hold up across folds and inner
# splits. Regex's balance is still verified (not stratified on) below, since
# Regex-trained conditions still need a non-degenerate class split in their
# own training data.

library(readr)
library(dplyr)
library(here)
library(jsonlite)
library(digest)

OUTER_SEED <- 42L
OUTER_K <- 5L
INNER_VAL_FRAC <- 0.2
INNER_SEED_BASE <- 1000L  # inner split seed for outer rotation i = INNER_SEED_BASE + i

golden <- read_csv(here::here("data", "CoV_Fever_GoldenLabels.csv"), col_types = cols(.default = "c")) %>%
  transmute(pmid = as.character(pmid), gold_label = as.integer(Fever_MainText_Gold))

regex <- read_csv(here::here("data", "CoV_Fever_RegexLabels_600.csv"), col_types = cols(.default = "c")) %>%
  transmute(pmid = as.character(pmid), regex_label = as.integer(Fever_MainText_Regex))

stopifnot(!anyDuplicated(golden$pmid), !anyDuplicated(regex$pmid), setequal(golden$pmid, regex$pmid))
# !anyDuplicated(pmid) proves pmids are unique -- it does NOT prove there are
# no near-duplicate texts (e.g. a preprint and its published version under a
# different pmid). Near-duplicates were not formally assessed for this
# corpus; noting the limitation rather than claiming it's ruled out.

labels <- golden %>% left_join(regex, by = "pmid")
stopifnot(nrow(labels) == 600, !anyNA(labels$gold_label), !anyNA(labels$regex_label))

stratified_k_split <- function(y, k, seed) {
  set.seed(seed)
  folds <- integer(length(y))
  for (cls in unique(y)) {
    idx <- sample(which(y == cls))
    folds[idx] <- rep(seq_len(k), length.out = length(idx))
  }
  folds
}

# --- OUTER: 5 folds, stratified on Gold ------------------------------------

labels$outer_fold <- stratified_k_split(labels$gold_label, OUTER_K, OUTER_SEED)

# --- INNER: per outer rotation, one stratified 80/20 split of that
# rotation's 480-paper pool -----------------------------------------------

assign_inner_roles <- function(pool_gold_label, seed, val_frac) {
  set.seed(seed)
  role <- character(length(pool_gold_label))
  for (cls in unique(pool_gold_label)) {
    idx <- which(pool_gold_label == cls)
    idx <- sample(idx)
    n_val <- round(length(idx) * val_frac)
    role[idx[seq_len(n_val)]] <- "inner_val"
    role[idx[-seq_len(n_val)]] <- "inner_train"
  }
  role
}

nested_rows <- vector("list", OUTER_K)
for (i in seq_len(OUTER_K)) {
  is_test <- labels$outer_fold == i
  pool <- labels[!is_test, ]
  pool$role <- assign_inner_roles(pool$gold_label, INNER_SEED_BASE + i, INNER_VAL_FRAC)

  test_rows <- labels[is_test, ] %>% mutate(role = "outer_test")

  nested_rows[[i]] <- bind_rows(
    test_rows %>% transmute(outer_fold = i, pmid, role),
    pool %>% transmute(outer_fold = i, pmid, role)
  )
}

nested_cv_assignment <- bind_rows(nested_rows) %>% arrange(outer_fold, pmid)

stopifnot(
  nrow(nested_cv_assignment) == OUTER_K * 600,
  all(nested_cv_assignment$role %in% c("outer_test", "inner_train", "inner_val"))
)
for (i in seq_len(OUTER_K)) {
  rows_i <- nested_cv_assignment %>% filter(outer_fold == i)
  stopifnot(
    !anyDuplicated(rows_i$pmid),
    sum(rows_i$role == "outer_test") == 120 || sum(rows_i$role == "outer_test") %in% c(119, 120, 121),
    sum(rows_i$role == "inner_train") %in% c(383, 384, 385),
    sum(rows_i$role == "inner_val") %in% c(95, 96, 97)
  )
}

# --- Verification: both Gold AND Regex classes present with reasonable
# counts in every outer_fold x role slice (Regex is trained on, so a
# degenerate/empty class there would break class-weight computation even
# though we didn't stratify on it directly). ---------------------------

class_check <- nested_cv_assignment %>%
  left_join(labels %>% select(pmid, gold_label, regex_label), by = "pmid") %>%
  group_by(outer_fold, role) %>%
  summarise(
    n = n(),
    gold_pos = sum(gold_label == 1), gold_neg = sum(gold_label == 0),
    regex_pos = sum(regex_label == 1), regex_neg = sum(regex_label == 0),
    .groups = "drop"
  ) %>%
  arrange(outer_fold, role)

cat("Per (outer_fold, role) class counts (Gold and Regex):\n")
print(class_check, n = Inf)

stopifnot(
  all(class_check$gold_pos > 0), all(class_check$gold_neg > 0),
  all(class_check$regex_pos > 0), all(class_check$regex_neg > 0)
)

min_gold_minority <- min(pmin(class_check$gold_pos, class_check$gold_neg))
min_regex_minority <- min(pmin(class_check$regex_pos, class_check$regex_neg))
cat("\nSmallest minority count across all (outer_fold, role) slices -- Gold:",
    min_gold_minority, " Regex:", min_regex_minority, "\n")

# --- Save --------------------------------------------------------------

out_path <- here::here("data", "fever_nested_cv_assignment.csv")
write_csv(nested_cv_assignment, out_path)

label_hash_payload <- labels %>%
  arrange(pmid) %>%
  transmute(payload = paste(pmid, gold_label, regex_label, sep = ",")) %>%
  pull(payload) %>%
  paste(collapse = "\n")
label_hash <- digest::digest(label_hash_payload, algo = "sha256", serialize = FALSE)

meta <- list(
  outer_seed = OUTER_SEED, outer_k = OUTER_K,
  inner_seed_base = INNER_SEED_BASE, inner_val_frac = INNER_VAL_FRAC,
  date_generated = as.character(Sys.time()),
  source_files = list(gold = "CoV_Fever_GoldenLabels.csv", regex = "CoV_Fever_RegexLabels_600.csv"),
  source_row_count = nrow(labels),
  source_pmid_label_hash = label_hash,
  outer_stratification = "Gold only",
  inner_stratification = "Gold only, per outer rotation's 480-paper pool",
  per_outer_fold_role_class_counts = class_check,
  min_minority_count = list(gold = min_gold_minority, regex = min_regex_minority)
)
meta_path <- here::here("data", "fever_nested_cv_assignment_meta.json")
jsonlite::write_json(meta, meta_path, auto_unbox = TRUE, pretty = TRUE)

cat("\nSaved", out_path, "(", nrow(nested_cv_assignment), "rows ) and", meta_path, "\n")
