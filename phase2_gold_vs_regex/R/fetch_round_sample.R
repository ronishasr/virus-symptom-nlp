# Fetches every remaining unsampled paper from CoV_Fever_TrainingData_v4.csv
# (i.e. everything not already in round 1) into one continuous annotation
# pool. Reuses any abstracts already fetched in the earlier round-2 file
# instead of re-fetching them.
#
# Run once in RStudio:
#   source("R/fetch_round_sample.R")
#
# annotation_app.R already treats every data/annotation_sample_*.csv as one
# combined, resumable queue, so after this you just keep annotating at
# whatever pace/batches suit you -- no more separate "round" files or
# re-running this script needed.
#
# Same PubMed fetch pattern as Tokenizer/R/pmc_sars_cov2/fetch_label_sars.R
# (rentrez + xml2), just fetching abstracts/titles rather than full text.

library(rentrez)
library(xml2)
library(dplyr)
library(readr)
library(here)

api_key <- Sys.getenv("NCBI_API_KEY")
if (nzchar(api_key)) rentrez::set_entrez_key(api_key)

parse_pubmed_xml <- function(xml_raw) {
  doc <- read_xml(xml_raw)
  articles <- xml_find_all(doc, "//PubmedArticle")
  records <- lapply(articles, function(article) {
    pmid  <- xml_text(xml_find_first(article, ".//PMID"))
    title <- xml_text(xml_find_first(article, ".//ArticleTitle"))
    abstract_nodes <- xml_find_all(article, ".//AbstractText")
    abstract <- paste(xml_text(abstract_nodes), collapse = " ")
    data.frame(pmid, title, abstract, stringsAsFactors = FALSE)
  })
  bind_rows(records)
}

fetch_abstracts <- function(pmids, batch_size = 200) {
  batches <- split(pmids, ceiling(seq_along(pmids) / batch_size))
  results <- lapply(seq_along(batches), function(i) {
    message("  Fetching batch ", i, "/", length(batches),
            " (", length(batches[[i]]), " papers)...")
    Sys.sleep(0.4)
    raw <- entrez_fetch(db = "pubmed", id = batches[[i]],
                         rettype = "abstract", retmode = "xml")
    parse_pubmed_xml(raw)
  })
  bind_rows(results) %>% filter(nchar(trimws(abstract)) > 0)
}

cat("Loading v4 reference dataset...\n")
v4 <- read_csv(here::here("data", "CoV_Fever_TrainingData_v4.csv"), col_types = cols(.default = "c"))
round1 <- read_csv(here::here("data", "annotation_sample_150.csv"), col_types = cols(.default = "c"))

old_round2_path <- here::here("data", "annotation_sample_round2_200.csv")
already_fetched <- if (file.exists(old_round2_path)) {
  read_csv(old_round2_path, col_types = cols(.default = "c"))
} else {
  tibble()
}
cat("Reusing", nrow(already_fetched), "already-fetched papers.\n")

excluded_pmids   <- union(round1$pmid, already_fetched$pmid)
remaining_pmids  <- setdiff(v4$pmid, excluded_pmids)
cat("Papers left to fetch from PubMed:", length(remaining_pmids), "\n")

cat("Fetching (this will take a few minutes)...\n")
fetched <- fetch_abstracts(remaining_pmids) %>%
  left_join(v4 %>% select(pmid, Fever_MainText), by = "pmid")
cat("Successfully fetched:", nrow(fetched), "/", length(remaining_pmids),
    "(some PMIDs may lack an indexed abstract)\n")

pool <- bind_rows(already_fetched, fetched) %>%
  distinct(pmid, .keep_all = TRUE) %>%
  select(pmid, title, abstract, Fever_MainText)

out_path <- here::here("data", "annotation_sample_pool.csv")
write_csv(pool, out_path)
cat("\n✓ Wrote", nrow(pool), "papers to", out_path, "\n")

if (file.exists(old_round2_path)) {
  file.remove(old_round2_path)
  cat("✓ Removed old", basename(old_round2_path), "(merged into the pool file above)\n")
}

cat("\nCombined with round 1 (150, done), your total annotation queue is now",
    150 + nrow(pool), "papers.\n",
    "Annotate at your own pace via annotation_app.R -- no need to run this again.\n")
