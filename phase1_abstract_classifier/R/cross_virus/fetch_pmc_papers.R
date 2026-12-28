# =============================================================================
# Cross-Virus Dataset Builder — PMC Full-Text Auto-Labeling
# =============================================================================
# Purpose:
#   Fetch ~300-400 papers per coronavirus (MERS-CoV, HCoV-HKU1) from
#   PubMed Central (PMC). Since we search PMC directly, every result already
#   has full-text access — no manual annotation needed.
#
#   Scope restricted to betacoronavirus family (same genus as SARS-CoV-2):
#     MERS-CoV    — severe, zoonotic, 2012+       (expected fever ~30%)
#     HCoV-HKU1   — mild-moderate, endemic, 2005+ (expected fever ~30-50%)
#   Together with SARS-CoV-2, this covers the full coronavirus severity spectrum.
#
#   Fever_MainText label is assigned automatically:
#     grepl("\\bfevers?\\b", full_text, ignore.case = TRUE)
#
# Output: output/cross_virus/
#   cross_virus_dataset.rds   — abstracts + labels + virus column
#   cross_virus_stats.csv     — per-virus paper counts and fever rates
#
# Prerequisites:
#   - rentrez, xml2, dplyr, here packages installed
#   - NCBI API key set (faster fetching: 10 req/s vs 3 req/s)
#     Set with: Sys.setenv(ENTREZ_KEY = "your_key_here")
#     Or add to ~/.Renviron: ENTREZ_KEY=your_key_here
#
# Run order:
#   1. fetch_pmc_papers.R        ← this script
#   2. evaluate_cross_virus.R
# =============================================================================

library(rentrez)
library(xml2)
library(dplyr)
library(here)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Papers to fetch per virus (after filtering valid abstracts you will get
# roughly 70-80% of this number — tune up if needed)
TARGET_PER_VIRUS <- 400

# Pause between PMC fetches (seconds). 0.11 = ~9 req/s (safe with API key)
# Increase to 0.35 if you hit "too many requests" errors (no API key)
FETCH_PAUSE <- 0.11

# Set your NCBI API key in ~/.Renviron as: ENTREZ_KEY=your_key_here
# Then restart R. Get a free key at: https://www.ncbi.nlm.nih.gov/account/
api_key <- Sys.getenv("ENTREZ_KEY")
if (nchar(api_key) > 0) {
  set_entrez_key(api_key)
  message("NCBI API key loaded — using 10 req/s rate.")
} else {
  message("No ENTREZ_KEY found — using 3 req/s. Add key to ~/.Renviron to speed up.")
}

out_dir <- here::here("output/cross_virus")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)


# =============================================================================
# SECTION 1 — Virus search definitions
#
# IMPORTANT — queries use virus terms ONLY (no fever/pyrexia terms).
#
# Why: if we searched FOR fever we would bias toward fever-positive papers
# and get a ~80-90% positive dataset. That is not a real test.
#
# Instead: fetch general papers about each virus, then let the auto-labeler
# (Section 2) decide whether "fever/fevers" appears in the full text.
# This produces a natural positive/negative split — a genuine test of
# whether the SARS-CoV-2 model generalises to other virus literature.
#
# Each entry:
#   label : short name used as the virus column value
#   query : virus-only PMC search string
# =============================================================================

virus_queries <- list(

  # ── MERS-CoV ─────────────────────────────────────────────────────────────────
  # Betacoronavirus, severe respiratory illness, 2012+
  # Good PMC coverage, 32% fever rate confirmed in previous fetch
  list(
    label = "MERS-CoV",
    query = '"Middle East respiratory syndrome"[tiab] OR "MERS-CoV"[tiab]
             OR "MERS coronavirus"[tiab]'
  ),

  # ── HCoV-HKU1 ────────────────────────────────────────────────────────────────
  # Betacoronavirus (same genus as SARS-CoV-2 and MERS-CoV), discovered 2005.
  # Causes mild-moderate respiratory illness with fever.
  # Good PMC coverage (post-2005 = open access era).
  list(
    label = "HCoV-HKU1",
    query = '"HKU1"[tiab] OR "HCoV-HKU1"[tiab]
             OR "human coronavirus HKU1"[tiab]
             OR "coronavirus HKU1"[tiab]'
  )
)


# =============================================================================
# SECTION 2 — Helper: fetch and parse one PMC paper
#
# Returns a named list with:
#   pmcid, abstract, full_text_chars, Fever_MainText
# Returns NULL on any error (network, missing abstract, etc.)
# =============================================================================

parse_pmc_paper <- function(pmcid) {

  tryCatch({

    raw_xml <- entrez_fetch(db     = "pmc",
                            id     = pmcid,
                            rettype = "xml",
                            parsed  = FALSE)

    doc <- read_xml(raw_xml)

    # ── Abstract ──────────────────────────────────────────────────────────────
    abs_nodes <- xml_find_all(doc, ".//abstract//p")
    if (length(abs_nodes) == 0)
      abs_nodes <- xml_find_all(doc, ".//abstract")      # fallback: whole node

    abstract <- trimws(paste(xml_text(abs_nodes), collapse = " "))

    if (nchar(abstract) < 30) return(NULL)   # skip papers with no real abstract

    # ── Full text body ─────────────────────────────────────────────────────────
    body_nodes <- xml_find_all(doc, ".//body//p")
    full_text  <- paste(xml_text(body_nodes), collapse = " ")

    # ── Auto-label ─────────────────────────────────────────────────────────────
    has_fever <- as.integer(grepl("\\bfevers?\\b", full_text,
                                  ignore.case = TRUE))

    list(
      pmcid          = pmcid,
      abstract       = abstract,
      full_text_chars = nchar(full_text),
      Fever_MainText = has_fever
    )

  }, error = function(e) {
    message("  [SKIP] PMC", pmcid, " — ", conditionMessage(e))
    NULL
  })
}


# =============================================================================
# SECTION 3 — Search + fetch loop across all 4 viruses
# =============================================================================

all_results <- list()

for (v in virus_queries) {

  message("\n", strrep("=", 60))
  message(">>> Virus: ", v$label)
  message(strrep("=", 60))

  # Search PMC directly — results are guaranteed to have full text
  search_res <- entrez_search(
    db     = "pmc",
    term   = v$query,
    retmax = TARGET_PER_VIRUS,
    sort   = "relevance"
  )

  pmcids <- search_res$ids
  message("PMC search returned: ", length(pmcids), " papers")

  if (length(pmcids) == 0) {
    message("WARNING: No papers found for ", v$label, " — check query.")
    next
  }

  # Fetch each paper individually (PMC XML is one-paper-per-request)
  virus_papers <- vector("list", length(pmcids))

  for (i in seq_along(pmcids)) {

    if (i %% 50 == 0)
      message("  Fetched ", i, " / ", length(pmcids), " ...")

    virus_papers[[i]] <- parse_pmc_paper(pmcids[i])
    Sys.sleep(FETCH_PAUSE)
  }

  # Remove NULLs (failed / no abstract)
  virus_papers <- Filter(Negate(is.null), virus_papers)

  # Convert to data frame
  df_virus <- bind_rows(lapply(virus_papers, as.data.frame,
                               stringsAsFactors = FALSE))
  df_virus$virus <- v$label

  n_pos  <- sum(df_virus$Fever_MainText == 1)
  n_neg  <- sum(df_virus$Fever_MainText == 0)
  pct    <- round(100 * n_pos / nrow(df_virus), 1)

  message("Valid papers    : ", nrow(df_virus))
  message("Fever = 1       : ", n_pos, " (", pct, "%)")
  message("Fever = 0       : ", n_neg)

  all_results[[v$label]] <- df_virus
}


# =============================================================================
# SECTION 4 — Combine and save
# =============================================================================

combined_df <- bind_rows(all_results)

message("\n", strrep("=", 60))
message("COMBINED DATASET SUMMARY")
message(strrep("=", 60))
message("Total papers    : ", nrow(combined_df))
message("Total Fever = 1 : ", sum(combined_df$Fever_MainText == 1),
        " (", round(100 * mean(combined_df$Fever_MainText), 1), "%)")
message("Total Fever = 0 : ", sum(combined_df$Fever_MainText == 0))
message("")
message("Per-virus breakdown:")
print(
  combined_df |>
    group_by(virus) |>
    summarise(
      n_papers   = n(),
      n_fever_1  = sum(Fever_MainText == 1),
      n_fever_0  = sum(Fever_MainText == 0),
      fever_pct  = round(100 * mean(Fever_MainText), 1),
      .groups    = "drop"
    ),
  row.names = FALSE
)

# Save combined dataset
saveRDS(combined_df, file.path(out_dir, "cross_virus_dataset.rds"))

# Save stats CSV for quick inspection
stats_df <- combined_df |>
  group_by(virus) |>
  summarise(
    n_papers  = n(),
    n_fever_1 = sum(Fever_MainText == 1),
    n_fever_0 = sum(Fever_MainText == 0),
    fever_pct = round(100 * mean(Fever_MainText), 1),
    .groups   = "drop"
  )
write.csv(stats_df, file.path(out_dir, "cross_virus_stats.csv"),
          row.names = FALSE)

message("\nSaved to: ", out_dir)
message("  cross_virus_dataset.rds  — abstracts, labels, virus column")
message("  cross_virus_stats.csv    — per-virus summary")
message("\nNext step: run R/cross_virus/evaluate_cross_virus.R")
