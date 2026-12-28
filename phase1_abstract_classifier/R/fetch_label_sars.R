# =============================================================================
# PMC SARS-CoV-2 — PubMed Fetch + PMC Auto-Labeling
# =============================================================================
# Adapted from automated_lit_retrieval.R — same search logic, same MeSH terms,
# same two-cohort design. One change: replaces the Shiny annotation app with
# automated Fever_MainText labeling from PMC full text.
#
# What is the same as automated_lit_retrieval.R:
#   - parse_pubmed_xml()     — PubMed XML parser (MeSH, language, abstract)
#   - fetch_symptom_papers() — PubMed search with MeSH terms + PMC availability
#   - Two-cohort design      — fever cohort (positive) + other symptoms (negative)
#   - Language filter        — English only
#   - MeSH re-fetch block    — attaches mesh_terms to every paper
#
# What is different:
#   - No Shiny annotation app (replaced by PMC full-text auto-labeling)
#   - Filters to pmc_available == TRUE before full-text fetch
#   - Fever_MainText assigned automatically: grepl("\\bfevers?\\b", full_text)
#   - Fever regex updated: \bfever\b → \bfevers?\b (supervisor confirmed)
#   - Output: output/pmc_sars_cov2/ (not output/pilot_results/)
#
# Output: output/pmc_sars_cov2/
#   pmc_sars_dataset.rds   — abstracts + full_text_chars + auto-labels
#   pmc_sars_labeled.csv   — same in CSV for inspection in Excel
#   fetch_log.txt          — per-paper PMC fetch status
#   dataset_summary.txt    — counts, fever rate, co-occurrence table
#
# Run order:
#   1. This script                         → output/pmc_sars_cov2/
#   2. text_preprocessing.R  (DATA_SOURCE = "pmc")
#   3. model_train_evaluate.R
# =============================================================================

library(rentrez)
library(xml2)
library(dplyr)
library(stringr)
library(here)

# API key — same variable as automated_lit_retrieval.R
rentrez::set_entrez_key(Sys.getenv("NCBI_API_KEY"))

# Output folder
out_dir <- here::here("output/pmc_sars_cov2")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)


# =============================================================================
# STEP 1 — PubMed XML parser
# Copied exactly from automated_lit_retrieval.R — no changes
# =============================================================================

parse_pubmed_xml <- function(xml_raw) {

  doc      <- read_xml(xml_raw)
  articles <- xml_find_all(doc, "//PubmedArticle")

  records <- lapply(articles, function(article) {

    pmid  <- xml_text(xml_find_first(article, ".//PMID"))
    title <- xml_text(xml_find_first(article, ".//ArticleTitle"))

    abstract_nodes <- xml_find_all(article, ".//AbstractText")
    abstract       <- paste(xml_text(abstract_nodes), collapse = " ")

    year <- xml_text(xml_find_first(article, ".//PubDate/Year"))
    if (is.na(year) || year == "") {
      year <- xml_text(xml_find_first(article, ".//MedlineDate"))
      year <- substr(year, 1, 4)
    }

    language <- xml_text(xml_find_first(article, ".//Language"))

    mesh_nodes <- xml_find_all(article, ".//MeshHeading/DescriptorName")
    mesh_terms <- if (length(mesh_nodes) > 0) {
      paste(xml_text(mesh_nodes), collapse = "|")
    } else {
      NA_character_
    }

    data.frame(pmid, title, abstract, year, language, mesh_terms,
               stringsAsFactors = FALSE)
  })

  bind_rows(records)
}


# =============================================================================
# STEP 2 — PubMed search with MeSH terms + PMC availability check
# Copied exactly from automated_lit_retrieval.R — no changes
# =============================================================================

fetch_symptom_papers <- function(virus,
                                 symptoms,
                                 max_results = 500,
                                 use_mesh    = TRUE) {

  if (use_mesh) {
    symptom_terms <- paste0('"', tools::toTitleCase(symptoms), '"[MeSH Terms]',
                            collapse = " OR ")
  } else {
    symptom_terms <- paste0('"', symptoms, '"[Title/Abstract]',
                            collapse = " OR ")
  }

  query <- paste0(
    '"', virus, '"[Title/Abstract]',
    " AND (", symptom_terms, ")",
    " AND hasabstract[text]",
    " AND English[Language]"
  )

  message("Query: ", query)

  search_result <- entrez_search(
    db          = "pubmed",
    term        = query,
    retmax      = max_results,
    use_history = TRUE
  )

  message(search_result$count, " total hits. Fetching up to ", max_results, "...")

  if (search_result$count == 0) {
    message("No results found.")
    return(NULL)
  }

  ids     <- search_result$ids
  batches <- split(ids, ceiling(seq_along(ids) / 200))

  records_list <- lapply(batches, function(batch) {
    Sys.sleep(0.4)
    entrez_fetch(db = "pubmed", id = batch, rettype = "abstract", retmode = "xml")
  })

  parsed <- lapply(records_list, parse_pubmed_xml)
  df     <- bind_rows(parsed)

  df$virus            <- virus
  df$symptoms_queried <- paste(symptoms, collapse = "|")
  df$query_date       <- as.character(Sys.Date())

  # PMC availability check (same as automated_lit_retrieval.R)
  message("Checking PMC availability for ", nrow(df), " papers...")

  pmc_results <- lapply(seq_along(df$pmid), function(i) {
    Sys.sleep(0.15)
    pmid  <- df$pmid[i]
    links <- tryCatch(
      entrez_link(dbfrom = "pubmed", db = "pmc", id = pmid),
      error = function(e) NULL
    )
    pmc_available <- !is.null(links) && length(links$links$pubmed_pmc) > 0
    if (i %% 50 == 0) message("  Checked ", i, "/", nrow(df))
    data.frame(pmid, pmc_available, stringsAsFactors = FALSE)
  })

  pmc_df <- bind_rows(pmc_results)
  df     <- left_join(df, pmc_df, by = "pmid")
  df$pmc_available <- ifelse(is.na(df$pmc_available), FALSE, df$pmc_available)

  message("PMC available: ", sum(df$pmc_available), " of ", nrow(df))
  return(df)
}


# =============================================================================
# STEP 3 — Fetch both cohorts (same as automated_lit_retrieval.R)
# =============================================================================

message("\n", strrep("=", 60))
message("STEP 3: Fetching papers from PubMed")
message(strrep("=", 60))

# Cohort 1: fever MeSH → natural fever=1 source
sars_fever <- fetch_symptom_papers(
  virus       = "SARS-CoV-2",
  symptoms    = "fever",
  max_results = 1000,
  use_mesh    = TRUE
)

# Cohort 2: other symptoms → natural fever=0 source
# Increased from 500 → 1500: first run gave only 142 negatives (78% fever=1)
# Need ~450+ negatives to reach ~55-60% fever=1 balance
# Also switched use_mesh = TRUE where possible for better precision
sars_nonfever <- fetch_symptom_papers(
  virus       = "SARS-CoV-2",
  symptoms    = c("cough", "dyspnea", "anosmia", "fatigue"),
  max_results = 1500,
  use_mesh    = FALSE
)

# Combine + deduplicate
sars_all <- bind_rows(sars_fever, sars_nonfever) |>
  distinct(pmid, .keep_all = TRUE)
message("\nCombined unique papers: ", nrow(sars_all))


# =============================================================================
# STEP 4 — Auto-assign Fever_Abstract + MeSH re-fetch + language filter
# Same as automated_lit_retrieval.R — only regex updated to \bfevers?\b
# =============================================================================

# Fever_Abstract: fever OR fevers in abstract text
# Updated from \bfever\b → \bfevers?\b (supervisor confirmed fevers counts)
sars_all <- sars_all |>
  mutate(
    Fever_Abstract = as.integer(
      str_detect(str_to_lower(abstract), "\\bfevers?\\b")
    )
  )

message("Fever_Abstract = 1: ", sum(sars_all$Fever_Abstract == 1))
message("Fever_Abstract = 0: ", sum(sars_all$Fever_Abstract == 0))

# MeSH re-fetch (same block as automated_lit_retrieval.R)
message("\nRe-fetching MeSH terms for ", nrow(sars_all), " papers...")

mesh_batches  <- split(sars_all$pmid,
                       ceiling(seq_along(sars_all$pmid) / 200))
mesh_enriched <- lapply(mesh_batches, function(batch) {
  Sys.sleep(0.4)
  raw <- entrez_fetch(db = "pubmed", id = batch,
                      rettype = "abstract", retmode = "xml")
  parse_pubmed_xml(raw) |> select(pmid, language, mesh_terms)
}) |> bind_rows()

sars_all <- sars_all |>
  select(-any_of(c("language", "mesh_terms"))) |>
  left_join(mesh_enriched, by = "pmid")

message("MeSH terms present for: ",
        sum(!is.na(sars_all$mesh_terms)), " papers")

# Language filter
n_before <- nrow(sars_all)
sars_all  <- sars_all |> filter(is.na(language) | language == "eng")
message("Non-English removed: ", n_before - nrow(sars_all),
        " (", nrow(sars_all), " remaining)")

# Recalculate Fever_Abstract after filter
sars_all <- sars_all |>
  mutate(Fever_Abstract = as.integer(
    str_detect(str_to_lower(abstract), "\\bfevers?\\b")
  ))


# =============================================================================
# STEP 5 — PMC full-text fetch + auto-label Fever_MainText
#
# This is the only new step vs automated_lit_retrieval.R.
# Replaces the Shiny annotation app.
#
# Only processes pmc_available == TRUE papers — guaranteed full-text access.
# For pmc_available == FALSE papers: Fever_MainText stays NA (excluded from
# model training in text_preprocessing.R).
#
# Fever_MainText = 1 if \bfevers?\b found anywhere in the full-text body.
# Also stores Fever_LexiconMatch (expanded: pyrexia/febrile/hyperthermia)
# for future experiments — not used as primary label.
# =============================================================================

message("\n", strrep("=", 60))
message("STEP 5: Fetching PMC full text + auto-labeling Fever_MainText")
message(strrep("=", 60))

pmc_papers <- sars_all |> filter(pmc_available == TRUE)
message("PMC-available papers to fetch: ", nrow(pmc_papers))
message("Papers without PMC access (Fever_MainText will be NA): ",
        sum(!sars_all$pmc_available))

# Helper: retry wrapper for transient network errors
# Windows SSL (schannel) occasionally drops connections mid-fetch.
# This wraps any expression: tries up to MAX_TRIES times, waiting
# RETRY_WAIT seconds between attempts. Returns NULL only if all tries fail.
MAX_TRIES  <- 3
RETRY_WAIT <- 2   # seconds between retries

with_retry <- function(expr, pmid = "") {
  for (attempt in seq_len(MAX_TRIES)) {
    result <- tryCatch(expr, error = function(e) e)
    if (!inherits(result, "error")) return(result)
    if (attempt < MAX_TRIES) {
      message("  [RETRY ", attempt, "/", MAX_TRIES - 1, "] PMID ", pmid,
              " — ", conditionMessage(result))
      Sys.sleep(RETRY_WAIT)
    } else {
      message("  [SKIP] PMID ", pmid, " — ", conditionMessage(result))
    }
  }
  NULL
}


# Helper: fetch one PMC paper and return full-text labels
fetch_fulltext_labels <- function(pmid_pubmed) {

  # Step A: get PMCID — retry on network error
  links <- with_retry(
    entrez_link(dbfrom = "pubmed", db = "pmc", id = pmid_pubmed),
    pmid = pmid_pubmed
  )
  if (is.null(links)) return(NULL)

  pmcids <- links$links$pubmed_pmc
  if (length(pmcids) == 0) return(NULL)
  pmcid <- pmcids[1]

  # Step B: fetch full text XML — retry on network error
  raw_xml <- with_retry(
    entrez_fetch(db = "pmc", id = pmcid, rettype = "xml", parsed = FALSE),
    pmid = pmid_pubmed
  )
  if (is.null(raw_xml)) return(NULL)

  # Step C: parse XML — no network call, no retry needed
  result <- tryCatch({
    doc        <- read_xml(raw_xml)
    body_nodes <- xml_find_all(doc, ".//body//p")
    full_text  <- trimws(paste(xml_text(body_nodes), collapse = " "))

    if (nchar(full_text) < 100) return(NULL)

    list(
      pmid               = pmid_pubmed,
      pmcid              = pmcid,
      full_text_chars    = nchar(full_text),
      Fever_MainText     = as.integer(grepl("\\bfevers?\\b",
                                            full_text, ignore.case = TRUE)),
      Fever_LexiconMatch = as.integer(grepl(
        "\\bfevers?\\b|\\bpyrexia\\b|\\bfebrile\\b|\\bhyperthermia\\b",
        full_text, ignore.case = TRUE))
    )
  }, error = function(e) {
    message("  [SKIP] PMID ", pmid_pubmed, " — XML parse error: ",
            conditionMessage(e))
    NULL
  })

  result
}

# Fetch loop with progress logging
log_path <- file.path(out_dir, "fetch_log.txt")
log_con  <- file(log_path, "w")
writeLines(paste("PMC fetch log —", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
           log_con)

fulltext_results <- vector("list", nrow(pmc_papers))
n_ok   <- 0L
n_skip <- 0L

for (i in seq_len(nrow(pmc_papers))) {

  res <- fetch_fulltext_labels(pmc_papers$pmid[i])

  if (!is.null(res)) {
    fulltext_results[[i]] <- res
    n_ok   <- n_ok + 1L
    writeLines(sprintf("[%4d/%d] PMID%-10s  OK   (PMCID %s)",
                       i, nrow(pmc_papers),
                       pmc_papers$pmid[i], res$pmcid), log_con)
  } else {
    n_skip <- n_skip + 1L
    writeLines(sprintf("[%4d/%d] PMID%-10s  SKIP",
                       i, nrow(pmc_papers), pmc_papers$pmid[i]), log_con)
  }

  if (i %% 100 == 0 || i == nrow(pmc_papers))
    message("  Progress: ", i, "/", nrow(pmc_papers),
            "  (", n_ok, " ok, ", n_skip, " skipped)")

  Sys.sleep(0.15)
}

close(log_con)
message("Full-text fetch complete: ", n_ok, " ok, ", n_skip, " skipped")

# Convert to data frame and join back
ft_df <- bind_rows(lapply(Filter(Negate(is.null), fulltext_results),
                           as.data.frame, stringsAsFactors = FALSE))

# Join Fever_MainText + pmcid + full_text_chars back onto sars_all
dataset <- sars_all |>
  left_join(ft_df, by = "pmid")

message("Fever_MainText labels assigned: ", sum(!is.na(dataset$Fever_MainText)))
message("Fever_MainText = NA (no PMC):   ", sum( is.na(dataset$Fever_MainText)))


# =============================================================================
# STEP 6 — Summary and save
# =============================================================================

message("\n", strrep("=", 60))
message("DATASET SUMMARY")
message(strrep("=", 60))

labeled <- dataset |> filter(!is.na(Fever_MainText))

n_total <- nrow(labeled)
n_pos   <- sum(labeled$Fever_MainText == 1)
n_neg   <- sum(labeled$Fever_MainText == 0)
pct_pos <- round(100 * n_pos / n_total, 1)

message("Total labeled papers  : ", n_total)
message("Fever_MainText = 1    : ", n_pos, " (", pct_pos, "%)")
message("Fever_MainText = 0    : ", n_neg)

message("\nCo-occurrence (Abstract vs MainText):")
print(table(Abstract = labeled$Fever_Abstract,
            MainText = labeled$Fever_MainText))

n_lex   <- sum(labeled$Fever_LexiconMatch == 1, na.rm = TRUE)
n_extra <- n_lex - n_pos
message("\nLexicon expanded (+ pyrexia/febrile/hyperthermia): ",
        n_lex, " total  (+", n_extra, " beyond fever/fevers alone)")

if (pct_pos > 75)
  message("\nNOTE: ", pct_pos, "% fever=1 — consider increasing sars_nonfever max_results.")
if (pct_pos < 30)
  message("\nNOTE: only ", pct_pos, "% fever=1 — consider increasing sars_fever max_results.")

# Save full dataset (all papers including NA Fever_MainText)
saveRDS(dataset, file.path(out_dir, "pmc_sars_dataset_full.rds"))

# Save labeled-only dataset (what text_preprocessing.R will use)
saveRDS(labeled, file.path(out_dir, "pmc_sars_dataset.rds"))

# CSV for inspection
write.csv(
  labeled |> select(pmid, pmcid, virus, year, title,
                    Fever_Abstract, Fever_MainText,
                    Fever_LexiconMatch, full_text_chars,
                    pmc_available, mesh_terms),
  file.path(out_dir, "pmc_sars_labeled.csv"),
  row.names = FALSE
)

# Summary text
summary_lines <- c(
  paste("PMC SARS-CoV-2 Dataset —", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
  "",
  paste("Total papers fetched  :", nrow(sars_all)),
  paste("PMC-available         :", sum(sars_all$pmc_available)),
  paste("Successfully labeled  :", n_total),
  paste("Fever_MainText = 1    :", n_pos, paste0("(", pct_pos, "%)")),
  paste("Fever_MainText = 0    :", n_neg),
  paste("Lexicon matches       :", n_lex,
        paste0("(+", n_extra, " beyond fever/fevers)")),
  "",
  "Co-occurrence (Abstract vs MainText):",
  capture.output(
    print(table(Abstract = labeled$Fever_Abstract,
                MainText = labeled$Fever_MainText))
  )
)
writeLines(summary_lines, file.path(out_dir, "dataset_summary.txt"))

message("\nSaved to: ", out_dir)
message("  pmc_sars_dataset.rds       — labeled papers (input to text_preprocessing.R)")
message("  pmc_sars_dataset_full.rds  — all papers including NA Fever_MainText")
message("  pmc_sars_labeled.csv       — open in Excel to inspect labels")
message("  fetch_log.txt              — per-paper fetch status")
message("  dataset_summary.txt        — counts and balance check")
message("\nNext: in text_preprocessing.R set DATA_SOURCE <- 'pmc' then run it.")
