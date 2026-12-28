# =============================================================================
# Text Preprocessing Pipeline — leakage-safe version
# =============================================================================
# Purpose:
#   1. Load the selected corpus.
#   2. Apply deterministic text cleaning only.
#   3. Save cleaned text + labels + identifiers.
#
# IMPORTANT:
#   The tokenizer is NOT fitted here. Vocabulary fitting, sequence conversion,
#   padding, and sequence-length diagnostics are performed after the 80/20 split
#   in model_train_evaluate_corrected.R so that held-out test text cannot
#   influence the learned representation.
#
# Input (two modes — set DATA_SOURCE below):
#   DATA_SOURCE = "manual"
#     output/CoV_Fever_TrainingData_v3.rds
#     output/sars_all.rds
#
#   DATA_SOURCE = "pmc"
#     output/pmc_sars_cov2/pmc_sars_dataset.rds
#
# Output:
#   manual -> output/preprocessed_maintext/cleaned_data.rds
#   pmc    -> output/preprocessed_pmc/cleaned_data.rds
#
#   preprocessing_meta.rds stores only fixed preprocessing settings. It does
#   not contain a fitted vocabulary.
# =============================================================================

library(dplyr)
library(stringr)
library(here)

# =============================================================================
# CONFIGURATION
# =============================================================================

DATA_SOURCE  <- "pmc"        # "manual" or "pmc"
TARGET_LABEL <- "Fever_MainText"

# Fixed representation choices. These are consumed later by the training script.
NUM_WORDS <- 5000
MAX_LEN   <- 400

TOKEN_FILTERS <- '!"#$%&()*+,./;<=>?@[\\]^_`{|}~\t\n'

# =============================================================================
# SECTION 1 — Load dataset
# =============================================================================

if (DATA_SOURCE == "pmc") {

  pmc_path <- here::here("output/pmc_sars_cov2/pmc_sars_dataset.rds")

  if (!file.exists(pmc_path))
    stop("PMC dataset not found. Run R/pmc_sars_cov2/fetch_label_sars.R first.")

  pmc_df <- readRDS(pmc_path)
  message("Loaded ", nrow(pmc_df), " papers from PMC auto-labeled dataset.")

  abs_df          <- pmc_df
  abs_df$pmid     <- abs_df$pmcid
  abs_df$abstract <- pmc_df$abstract
  abs_df$label    <- as.integer(pmc_df$Fever_MainText)
  TARGET_LABEL    <- "Fever_MainText"

  message("Data source  : PMC (auto-labeled)")
  message("Target label : Fever_MainText")

} else {

  data_path   <- here::here("output/CoV_Fever_TrainingData_v3.rds")
  corpus_path <- here::here("output/sars_all.rds")

  if (!file.exists(data_path))
    stop("CoV_Fever_TrainingData_v3.rds not found. Run automated_lit_retrieval.R first.")

  if (!file.exists(corpus_path))
    stop("sars_all.rds not found. Run automated_lit_retrieval.R first.")

  abs_df <- readRDS(data_path)
  message("Loaded ", nrow(abs_df), " papers from v3 dataset (manual annotation).")

  # v3 stores PubMed URLs — extract bare PMIDs for joining.
  abs_df$pmid <- sub(
    ".*pubmed\\.ncbi\\.nlm\\.nih\\.gov/([0-9]+).*",
    "\\1",
    abs_df$PubMed_URL
  )

  # Join abstract text back from the enriched corpus.
  corpus      <- readRDS(corpus_path)
  corpus$pmid <- as.character(corpus$pmid)

  abs_df <- abs_df |>
    left_join(corpus |> select(pmid, abstract), by = "pmid")

  n_with_text <- sum(!is.na(abs_df$abstract))
  message("Abstract text joined: ", n_with_text, " of ", nrow(abs_df), " papers have text.")

  if (n_with_text < nrow(abs_df)) {
    message(
      "WARNING: ", nrow(abs_df) - n_with_text,
      " papers have no abstract — they will be dropped after cleaning."
    )
  }

  # For Fever_MainText, keep only manually annotated records.
  if (TARGET_LABEL == "Fever_MainText") {
    abs_df <- abs_df |> filter(!is.na(Fever_MainText))
    message("Fever_MainText mode: ", nrow(abs_df), " annotated papers retained.")
  }

  abs_df$label <- as.integer(abs_df[[TARGET_LABEL]])
}

# =============================================================================
# SECTION 2 — Deterministic text cleaning
# =============================================================================
#   • Remove hyphens immediately before a line break, rejoining split words.
#   • Lowercase.
#   • Retain lowercase letters, digits, hyphens and whitespace.
#   • Collapse repeated whitespace.
#
# Hyphens are retained so biomedical compounds such as SARS-CoV-2, IL-6 and
# COVID-19 remain single lexical forms when the tokenizer is fitted later.
# =============================================================================

clean_abstract <- function(text) {
  if (is.na(text)) return(NA_character_)

  text |>
    str_remove_all("-\\n")             |>
    str_to_lower()                      |>
    str_remove_all("[^a-z0-9\\-\\s]") |>
    str_squish()
}

n_before_cleaning <- nrow(abs_df)

abs_df$Abstract_Clean <- vapply(
  abs_df$abstract,
  clean_abstract,
  FUN.VALUE = character(1)
)

abs_df <- abs_df |>
  filter(!is.na(Abstract_Clean), nchar(Abstract_Clean) > 0) |>
  filter(!is.na(label))

n_after_cleaning <- nrow(abs_df)

message("\n=== Dataset after cleaning ===")
message("Data source       : ", DATA_SOURCE)
message("Target label      : ", TARGET_LABEL)
message("Records entering  : ", n_before_cleaning)
message("Records retained  : ", n_after_cleaning)
message("Records removed   : ", n_before_cleaning - n_after_cleaning)
message(
  "Label = 1 (fever): ", sum(abs_df$label == 1),
  " (", round(mean(abs_df$label) * 100, 1), "%)"
)
message("Label = 0         : ", sum(abs_df$label == 0))

# =============================================================================
# SECTION 3 — Save leakage-safe cleaned corpus
# =============================================================================

out_dir <- here::here(
  if (DATA_SOURCE == "pmc") "output/preprocessed_pmc"
  else                       "output/preprocessed_maintext"
)

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cleaned_data <- data.frame(
  text  = abs_df$Abstract_Clean,
  label = as.integer(abs_df$label),
  pmid  = as.character(abs_df$pmid),
  stringsAsFactors = FALSE
)

saveRDS(cleaned_data, file.path(out_dir, "cleaned_data.rds"))

saveRDS(
  list(
    TARGET_LABEL  = TARGET_LABEL,
    DATA_SOURCE   = DATA_SOURCE,
    NUM_WORDS     = NUM_WORDS,
    MAX_LEN       = MAX_LEN,
    TOKEN_FILTERS = TOKEN_FILTERS,
    N_BEFORE      = n_before_cleaning,
    N_AFTER       = n_after_cleaning
  ),
  file.path(out_dir, "preprocessing_meta.rds")
)

# Optional transparent audit table for attrition and class composition.
audit_table <- data.frame(
  measure = c(
    "records_entering_cleaning",
    "records_retained_after_cleaning",
    "records_removed",
    "positive_cases",
    "negative_cases",
    "positive_percent"
  ),
  value = c(
    n_before_cleaning,
    n_after_cleaning,
    n_before_cleaning - n_after_cleaning,
    sum(abs_df$label == 1),
    sum(abs_df$label == 0),
    round(mean(abs_df$label) * 100, 1)
  )
)

write.csv(
  audit_table,
  file.path(out_dir, "preprocessing_audit.csv"),
  row.names = FALSE
)

message("\n=== Preprocessing complete ===")
message("Output: ", out_dir)
message("  cleaned_data.rds        — cleaned abstracts, labels, identifiers")
message("  preprocessing_meta.rds  — fixed representation settings only")
message("  preprocessing_audit.csv — attrition and class composition")
message("\nNext: run model_train_evaluate_corrected.R")
