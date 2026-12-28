# Re-downloads the abstract text for the 600 annotated papers.
#
# This repository ships the gold annotations, the regex labels and the PubMed
# IDs, but NOT the abstract text itself: the abstracts are the publishers'
# copyright and are not ours to redistribute. Run this once to rebuild the
# full data/CoV_Fever_GoldenLabels.csv that the modelling scripts expect.
#
#   source("R/rehydrate_abstracts.R")
#
# An NCBI API key raises the rate limit from 3 to 10 requests/second. It is
# optional. Put it in your .Renviron as:  NCBI_API_KEY=your_key_here
#
# The fetch and parse functions below are unchanged from R/fetch_round_sample.R,
# which was used to build the annotation pool in the first place.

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

labels <- read_csv(here::here("data", "CoV_Fever_GoldenLabels_notext.csv"),
                   col_types = cols(.default = "c"))
cat("Loaded", nrow(labels), "annotated papers (labels only).\n")

fetched <- fetch_abstracts(labels$pmid) %>% select(pmid, abstract)
cat("Retrieved abstracts for", nrow(fetched), "of", nrow(labels), "papers.\n")

rebuilt <- labels %>%
  left_join(fetched, by = "pmid") %>%
  select(pmid, pmcid, virus, year, title, abstract,
         Fever_MainText_Regex, Fever_MainText_Gold, error_type, round)

missing <- sum(is.na(rebuilt$abstract) | !nzchar(rebuilt$abstract))
if (missing > 0) {
  warning(missing, " paper(s) came back without an indexed abstract. ",
          "PubMed records change over time, so a small number of ",
          "differences from the original run are expected.")
}

out_path <- here::here("data", "CoV_Fever_GoldenLabels.csv")
write_csv(rebuilt, out_path)
cat("Wrote", nrow(rebuilt), "rows to", out_path, "\n")

# The regex-label file used by run_cnn_cv.R is the same 600 papers with the
# regex label only; rebuild it from what we just fetched.
write_csv(rebuilt %>% select(pmid, pmcid, virus, year, title, abstract,
                             Fever_MainText = Fever_MainText_Regex),
          here::here("data", "CoV_Fever_RegexLabels_600.csv"))
cat("Wrote data/CoV_Fever_RegexLabels_600.csv\n")
