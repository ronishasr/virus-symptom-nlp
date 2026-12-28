# =============================================================================
# Coronavirus Abstract Annotation Pipeline
# =============================================================================
# Steps:
#   1a. fetch_symptom_papers()   — query PubMed (fever cohort)
#   1b. fetch_symptom_papers()   — query PubMed (non-fever cohort for negatives)
#   1c. Combine + deduplicate both cohorts
#   2.  Auto-assign Fever_Abstract from abstract text (no manual annotation needed)
#   3.  Overlap check            — compare with existing 60-paper dataset
#   4.  Label import             — carry forward existing annotations
#   5.  annotate_papers()        — Shiny app for Fever_MainText (PMC papers only)
#   6.  Run block                — execute everything in order
# =============================================================================

library(rentrez)
library(xml2)
library(dplyr)
library(stringr)
library(shiny)
library(readxl)
library(here)          # project-root-relative paths (works regardless of working directory)

# API key loaded from ~/.Renviron (never hardcode keys in scripts)
# To set up: add the following line to ~/.Renviron and restart R:
#   NCBI_API_KEY=your_key_here
# Get a free key at: https://www.ncbi.nlm.nih.gov/account/
rentrez::set_entrez_key(Sys.getenv("NCBI_API_KEY"))


# -----------------------------------------------------------------------------
# STEP 1a — Helper: parse PubMed XML into a dataframe
# -----------------------------------------------------------------------------

parse_pubmed_xml <- function(xml_raw) {

  doc      <- read_xml(xml_raw)
  articles <- xml_find_all(doc, "//PubmedArticle")

  records <- lapply(articles, function(article) {

    pmid  <- xml_text(xml_find_first(article, ".//PMID"))
    title <- xml_text(xml_find_first(article, ".//ArticleTitle"))

    # Structured abstracts have multiple <AbstractText> sections — collapse them
    abstract_nodes <- xml_find_all(article, ".//AbstractText")
    abstract       <- paste(xml_text(abstract_nodes), collapse = " ")

    # Try standard year field first, fall back to MedlineDate
    year <- xml_text(xml_find_first(article, ".//PubDate/Year"))
    if (is.na(year) || year == "") {
      year <- xml_text(xml_find_first(article, ".//MedlineDate"))
      year <- substr(year, 1, 4)
    }

    # Language of publication (e.g. "eng", "chi", "fre")
    language <- xml_text(xml_find_first(article, ".//Language"))

    # MeSH terms — pipe-separated string of all assigned descriptors
    # e.g. "Fever|SARS-CoV-2|COVID-19|Humans|Adult"
    # Asterisk (*) in MeSH = major topic; captured here as plain text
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


# -----------------------------------------------------------------------------
# STEP 1b — Main fetch function (includes PMC check as Step 2)
# -----------------------------------------------------------------------------

fetch_symptom_papers <- function(virus,
                                 symptoms,
                                 max_results = 500,
                                 use_mesh    = TRUE) {

  # Build symptom query terms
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

  # Fetch in batches of 200 (NCBI hard limit per call)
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

  # ---------------------------------------------------------------------------
  # STEP 2 — PMC full-text availability check
  # NOTE: we only flag availability — link uses PMID directly (see Shiny app)
  # ---------------------------------------------------------------------------

  message("Checking PMC full-text availability for ", nrow(df), " papers...")

  pmc_results <- lapply(seq_along(df$pmid), function(i) {

    Sys.sleep(0.15)
    pmid <- df$pmid[i]

    links <- tryCatch({
      entrez_link(dbfrom = "pubmed", db = "pmc", id = pmid)
    }, error = function(e) NULL)

    pmc_available <- !is.null(links) && length(links$links$pubmed_pmc) > 0

    if (i %% 50 == 0) message("  Checked ", i, "/", nrow(df), " papers")

    data.frame(pmid, pmc_available, stringsAsFactors = FALSE)
  })

  pmc_df <- bind_rows(pmc_results)
  df     <- left_join(df, pmc_df, by = "pmid")

  # Replace any NA in pmc_available with FALSE
  # (NA occurs when entrez_link() fails silently — treat as not available)
  df$pmc_available <- ifelse(is.na(df$pmc_available), FALSE, df$pmc_available)

  message("Done. PMC full text available for ",
          sum(df$pmc_available), " of ", nrow(df), " papers.")

  return(df)
}


# -----------------------------------------------------------------------------
# STEP 3 — Overlap check + label import from existing dataset
# -----------------------------------------------------------------------------

import_existing_labels <- function(new_df,
                                   existing_path = here::here("data/CoV_Fever_TrainingData_v1.xlsx"),
                                   save_path     = here::here("output/pilot_results/annotations.csv")) {

  existing <- read_excel(existing_path, sheet = 1)

  # Extract PMIDs from PubMed URLs
  existing$pmid <- gsub("https://pubmed.ncbi.nlm.nih.gov/([0-9]+).*",
                        "\\1",
                        existing$PubMed_URL)

  message("Existing dataset: ", nrow(existing), " papers loaded.")

  # Check overlap
  overlap    <- new_df |> filter(pmid %in% existing$pmid)
  not_in_new <- existing$pmid[!existing$pmid %in% new_df$pmid]

  message(nrow(overlap), " of your original papers are in the new dataset.")
  message(length(not_in_new), " original papers are NOT in the new dataset.")

  if (length(not_in_new) > 0) {
    message("PMIDs not found in new dataset:")
    message(paste(not_in_new, collapse = "\n"))
  }

  # Import existing labels for overlapping papers
  # Carry forward BOTH Fever_Abstract and Fever_MainText from v1 dataset
  if (nrow(overlap) > 0) {

    imported_labels <- existing |>
      filter(pmid %in% overlap$pmid) |>
      transmute(
        pmid           = pmid,
        Fever_Abstract = Fever_Abstract,   # carry forward existing label
        Fever_MainText = Fever_MainText,
        annotated_at   = as.character(Sys.time()),
        skipped        = FALSE
      )

    # Write to annotations CSV — Shiny app will skip these automatically
    write.csv(imported_labels, save_path, row.names = FALSE)

    message(nrow(imported_labels), " labels imported from existing dataset.")
    message("These papers will be skipped automatically in the annotation app.")
  }

  return(list(overlap = overlap, not_in_new = not_in_new))
}


# -----------------------------------------------------------------------------
# STEP 4 — Shiny annotation app (Fever_MainText only, PMC papers only)
# -----------------------------------------------------------------------------

annotate_papers <- function(df,
                            save_path = here::here("output/pilot_results/annotations.csv"),
                            pmc_only  = FALSE) {

  # pmc_only = TRUE: restrict queue to PMC-available papers (guaranteed access)
  # Use pmc_only = TRUE when annotating new expanded corpus batches
  if (pmc_only) {
    n_before <- nrow(df)
    df       <- df |> filter(pmc_available == TRUE)
    message("PMC-only mode: ", nrow(df), " of ", n_before, " papers queued.")
  } else {
    message(nrow(df), " papers queued for Fever_MainText annotation.")
  }

  if (nrow(df) == 0) {
    message("No papers to annotate.")
    return(invisible(NULL))
  }

  # Resume support — skip already annotated papers
  if (file.exists(save_path)) {
    existing     <- read.csv(save_path, stringsAsFactors = FALSE)
    already_done <- as.character(existing$pmid)
    message("Resuming — ", length(already_done), " papers already annotated.")
  } else {
    already_done <- character(0)
  }

  to_annotate <- df |> filter(!pmid %in% already_done)

  if (nrow(to_annotate) == 0) {
    message("All papers already annotated.")
    return(invisible(NULL))
  }

  message(nrow(to_annotate), " papers remaining to annotate.")

  # ── UI ───────────────────────────────────────────────────────────────────────

  ui <- fluidPage(

    tags$head(tags$style(HTML("
      body {
        font-family: Georgia, serif;
        max-width: 860px;
        margin: 40px auto;
        padding: 0 20px;
        background-color: #f9f9f9;
      }
      .abstract-box {
        background: white;
        border-left: 4px solid #2c7bb6;
        padding: 20px 24px;
        margin: 20px 0;
        line-height: 1.7;
        font-size: 15px;
        border-radius: 2px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
      }
      .title-text { font-size: 18px; font-weight: bold; margin-bottom: 6px; }
      .meta-text  { color: #666; font-size: 13px; margin-bottom: 16px; }
      .label-section {
        background: white;
        padding: 20px 24px;
        border-radius: 4px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        margin-bottom: 16px;
      }
      .auto-label-box {
        background: #eef6fb;
        border-left: 4px solid #2c7bb6;
        padding: 10px 16px;
        margin-bottom: 16px;
        border-radius: 2px;
        font-size: 14px;
        color: #2c5f7a;
      }
      .progress-text { color: #666; font-size: 13px; margin-bottom: 20px; }
    "))),

    uiOutput("progress_ui"),
    uiOutput("paper_ui"),

    div(class = "label-section",

        # Show the auto-assigned Fever_Abstract label as read-only context
        uiOutput("auto_label_ui"),

        h4("Fever_MainText", style = "margin-top:0"),
        p("Does the full text contain the word fever/fevers? Open PubMed → follow links to full text → read it.",
          style = "color:#555; margin-bottom:10px"),
        radioButtons("fever_maintext", label = NULL,
                     choices  = list("1        — Yes, 'fever' found in full text"         = 1,
                                     "1_fevers — Yes, ONLY 'fevers' found (no 'fever')"   = "1_fevers",
                                     "0        — No, neither found"                        = 0),
                     selected = character(0),
                     inline   = FALSE),

        hr(),

        fluidRow(
          column(3, actionButton("btn_save", "Save & Next →",
                                 style = "background:#2c7bb6; color:white;
                                          width:100%; font-size:15px; padding:10px")),
          column(3, actionButton("btn_skip", "Skip (uncertain)",
                                 style = "background:#e8e8e8; width:100%;
                                          font-size:15px; padding:10px")),
          column(3, actionButton("btn_quit", "Save & Quit",
                                 style = "background:#c0392b; color:white;
                                          width:100%; font-size:15px; padding:10px"))
        )
    )
  )

  # ── Server ───────────────────────────────────────────────────────────────────

  server <- function(input, output, session) {

    current_idx <- reactiveVal(1)

    output$progress_ui <- renderUI({
      i     <- current_idx()
      total <- nrow(to_annotate)
      pct   <- round((i - 1) / total * 100)
      div(class = "progress-text",
          paste0("Fever_MainText annotation — Paper ", i, " of ", total,
                 "  (", pct, "% complete)"))
    })

    output$paper_ui <- renderUI({
      i <- current_idx()
      if (i > nrow(to_annotate)) return(NULL)

      paper <- to_annotate[i, ]

      access_note <- if (isTRUE(paper$pmc_available)) {
        tags$span(" (PMC full text available — click Free PMC Article on PubMed page)",
                  style = "color:#2a7a2a; font-size:12px")
      } else {
        tags$span(" (no PMC — follow publisher link from PubMed page)",
                  style = "color:#b36b00; font-size:12px")
      }

      pmc_link <- tagList(
        tags$a(
          href   = paste0("https://pubmed.ncbi.nlm.nih.gov/", paper$pmid, "/"),
          target = "_blank",
          "Open on PubMed ↗"
        ),
        access_note
      )

      div(class = "abstract-box",
          div(class = "title-text", paper$title),
          div(class = "meta-text",
              paste0("PMID: ", paper$pmid,
                     "  |  Year: ", paper$year,
                     "  |  Virus: ", paper$virus),
              tags$br(), pmc_link),
          p(paper$abstract))
    })

    # Show auto-assigned Fever_Abstract label as read-only info
    output$auto_label_ui <- renderUI({
      i <- current_idx()
      if (i > nrow(to_annotate)) return(NULL)
      paper <- to_annotate[i, ]
      fa    <- if (!is.null(paper$Fever_Abstract) && !is.na(paper$Fever_Abstract)) {
        ifelse(paper$Fever_Abstract == 1,
               "1 — Yes (word 'fever' found in abstract)",
               "0 — No (word 'fever' not found in abstract)")
      } else {
        "Not available"
      }
      div(class = "auto-label-box",
          tags$b("Fever_Abstract (auto-assigned): "), fa)
    })

    # Save & Next — only Fever_MainText saved here; Fever_Abstract is in main df
    observeEvent(input$btn_save, {

      if (is.null(input$fever_maintext) || input$fever_maintext == "") {
        showNotification("Please select a Fever_MainText label before saving.",
                         type = "warning")
        return()
      }

      i     <- current_idx()
      paper <- to_annotate[i, ]

      new_row <- data.frame(
        pmid              = paper$pmid,
        Fever_MainText    = as.integer(input$fever_maintext == "1" | input$fever_maintext == "1_fevers"),
        fevers_only       = input$fever_maintext == "1_fevers",
        annotated_at      = as.character(Sys.time()),
        skipped           = FALSE,
        stringsAsFactors  = FALSE
      )

      write.table(new_row, save_path,
                  sep = ",", append = file.exists(save_path),
                  col.names = !file.exists(save_path),
                  row.names = FALSE, quote = TRUE)

      updateRadioButtons(session, "fever_maintext", selected = character(0))
      current_idx(i + 1)
    })

    # Skip
    observeEvent(input$btn_skip, {
      i     <- current_idx()
      paper <- to_annotate[i, ]

      skip_row <- data.frame(
        pmid             = paper$pmid,
        Fever_MainText   = NA_integer_,
        fevers_only      = FALSE,
        annotated_at     = as.character(Sys.time()),
        skipped          = TRUE,
        stringsAsFactors = FALSE
      )

      write.table(skip_row, save_path,
                  sep = ",", append = file.exists(save_path),
                  col.names = !file.exists(save_path),
                  row.names = FALSE, quote = TRUE)

      updateRadioButtons(session, "fever_maintext", selected = character(0))
      current_idx(i + 1)
    })

    # Save & Quit
    observeEvent(input$btn_quit, {
      message("Annotation paused. Progress saved to: ", save_path)
      stopApp()
    })

    # Auto-close when all done
    observe({
      if (current_idx() > nrow(to_annotate)) {
        showNotification("All PMC papers annotated! Well done.",
                         type = "message", duration = 5)
        Sys.sleep(2)
        stopApp()
      }
    })
  }

  shinyApp(ui = ui, server = server)
}


# =============================================================================
# STEP 5 — Run the pipeline
# =============================================================================

# Make sure output folder exists
dir.create(here::here("output/pilot_results"), recursive = TRUE, showWarnings = FALSE)

# ── Fetch 1: fever cohort (positive class) ───────────────────────────────────
sars_fever <- fetch_symptom_papers(
  virus       = "SARS-CoV-2",
  symptoms    = "fever",
  max_results = 1000,
  use_mesh    = TRUE
)

# ── Fetch 2: non-fever cohort (negative class) ───────────────────────────────
# Papers about other symptoms → most will NOT mention fever → Fever_Abstract = 0
sars_nonfever <- fetch_symptom_papers(
  virus       = "SARS-CoV-2",
  symptoms    = c("cough", "dyspnea", "anosmia", "fatigue"),
  max_results = 500,
  use_mesh    = FALSE   # title/abstract search; not all are MeSH-indexed
)

# ── Combine + deduplicate ─────────────────────────────────────────────────────
sars_all <- bind_rows(sars_fever, sars_nonfever) |>
  distinct(pmid, .keep_all = TRUE)
message("Combined unique papers: ", nrow(sars_all))

# ── Auto-assign Fever_Abstract from abstract text ─────────────────────────────
# Definition: does the word 'fever' or 'fevers' appear in the abstract?
sars_all <- sars_all |>
  mutate(
    Fever_Abstract = as.integer(
      str_detect(str_to_lower(abstract), "\\bfevers?\\b")
    )
  )

# Inspect class balance — aim for a meaningful number of 0s
message("Fever_Abstract = 1 (positive): ", sum(sars_all$Fever_Abstract == 1))
message("Fever_Abstract = 0 (negative): ", sum(sars_all$Fever_Abstract == 0))
message("Positive rate: ",
        round(mean(sars_all$Fever_Abstract == 1) * 100, 1), "%")

# Spot-check: show 5 auto-labeled negatives to verify correctness
message("\n--- Spot-check: 5 auto-labeled negatives ---")
sars_all |>
  filter(Fever_Abstract == 0) |>
  slice_sample(n = min(5, sum(sars_all$Fever_Abstract == 0))) |>
  select(pmid, Fever_Abstract, abstract) |>
  mutate(abstract_preview = substr(abstract, 1, 120)) |>
  select(-abstract) |>
  print()

# ── Re-fetch MeSH terms + language for existing corpus ───────────────────────
# parse_pubmed_xml() now extracts language and mesh_terms, but sars_all was
# built before those fields were added. This block re-fetches the XML for the
# same PMIDs and attaches the missing columns — no new search, just metadata.
message("Re-fetching MeSH terms and language for ", nrow(sars_all), " papers...")

mesh_batches <- split(sars_all$pmid,
                      ceiling(seq_along(sars_all$pmid) / 200))

mesh_enriched <- lapply(mesh_batches, function(batch) {
  Sys.sleep(0.4)
  raw <- entrez_fetch(db      = "pubmed",
                      id      = batch,
                      rettype = "abstract",
                      retmode = "xml")
  parse_pubmed_xml(raw) |>
    select(pmid, language, mesh_terms)   # only the new fields needed
}) |> bind_rows()

# Attach language and mesh_terms; drop old versions if already present
sars_all <- sars_all |>
  select(-any_of(c("language", "mesh_terms"))) |>
  left_join(mesh_enriched, by = "pmid")

message("MeSH terms present for ",
        sum(!is.na(sars_all$mesh_terms)), " of ", nrow(sars_all), " papers.")

# ── Filter non-English papers ─────────────────────────────────────────────────
# Future fetches blocked at query level (AND English[Language])
# This cleans any non-English that slipped through in the current corpus
n_before  <- nrow(sars_all)
sars_all  <- sars_all |> filter(is.na(language) | language == "eng")
n_removed <- n_before - nrow(sars_all)
message("Non-English papers removed: ", n_removed, " (", nrow(sars_all), " remaining)")

# ── Recalculate Fever_Abstract after language filter (rows may have changed) ──
sars_all <- sars_all |>
  mutate(Fever_Abstract = as.integer(
    str_detect(str_to_lower(abstract), "\\bfevers?\\b")
  ))

# ── Save enriched corpus ──────────────────────────────────────────────────────
saveRDS(sars_all, here::here("output/sars_all.rds"))
message("Enriched corpus saved → output/sars_all.rds  (", nrow(sars_all), " papers)")

# ── Check overlap with existing dataset + import existing labels ───────────────
overlap_check <- import_existing_labels(sars_all)

# ── Launch annotation app — all papers, Fever_MainText only ──────────────────
annotate_papers(sars_all)

# =============================================================================
# STEP 6 — Build and export the final training dataset
# Run this block AFTER annotation is complete
# =============================================================================

build_training_dataset <- function(
    corpus_path      = here::here("output/sars_all.rds"),
    annotations_path = here::here("output/pilot_results/annotations.csv"),
    out_v2_rds       = here::here("output/CoV_Fever_TrainingData_v2.rds"),
    out_v2_csv       = here::here("output/CoV_Fever_TrainingData_v2.csv"),
    out_v3_rds       = here::here("output/CoV_Fever_TrainingData_v3.rds"),
    out_v3_csv       = here::here("output/CoV_Fever_TrainingData_v3.csv")
) {

  # ── Load corpus ──────────────────────────────────────────────────────────────
  corpus       <- readRDS(corpus_path)
  corpus$pmid  <- as.character(corpus$pmid)

  # ── Recover annotations from misaligned CSV ──────────────────────────────────
  # The Shiny app ran with an old 4-column version of annotate_papers() in memory.
  # When appended to the 5-column import file, every Shiny row shifted left:
  #   Fever_Abstract column  → holds the real Fever_MainText label (0/1/NA)
  #   Fever_MainText column  → holds the timestamp
  #   annotated_at column    → holds the skipped flag ("FALSE"/"TRUE")
  #   skipped column         → NA (no 5th field was written)
  ann_raw <- read.csv(annotations_path, stringsAsFactors = FALSE)

  # Rows from import_existing_labels() — correctly aligned, skipped column present
  ann_import <- ann_raw |>
    filter(!is.na(skipped)) |>
    transmute(pmid = as.character(pmid), Fever_MainText = as.integer(Fever_MainText), skipped)

  # Rows from Shiny app — shifted one column left
  ann_shiny <- ann_raw |>
    filter(is.na(skipped)) |>
    transmute(
      pmid           = as.character(pmid),
      Fever_MainText = as.integer(Fever_Abstract),  # real label is in this column
      skipped        = as.logical(annotated_at)     # real flag is in this column
    )

  ann_fixed <- bind_rows(ann_import, ann_shiny) |>
    filter(skipped == FALSE, !is.na(Fever_MainText))

  # ── Join corpus + recovered annotations ──────────────────────────────────────
  training_data <- corpus |>
    left_join(ann_fixed |> select(pmid, Fever_MainText), by = "pmid")

  # ── Summary ──────────────────────────────────────────────────────────────────
  ann_sub <- training_data |> filter(!is.na(Fever_MainText))
  message("──────────────────────────────────────────")
  message("Final dataset: ", nrow(training_data), " papers")
  message("")
  message("Fever_Abstract")
  message("  1 (fever in abstract): ", sum(training_data$Fever_Abstract == 1))
  message("  0 (no fever):          ", sum(training_data$Fever_Abstract == 0))
  message("")
  message("Fever_MainText (annotated subset)")
  message("  Annotated:             ", nrow(ann_sub))
  message("  1 (fever in fulltext): ", sum(ann_sub$Fever_MainText == 1))
  message("  0 (no fever):          ", sum(ann_sub$Fever_MainText == 0))
  message("")
  message("MeSH terms present for: ", sum(!is.na(training_data$mesh_terms)), " papers")
  message("──────────────────────────────────────────")

  # ── v2: full intermediate format (preserves all columns) ─────────────────────
  saveRDS(training_data, out_v2_rds)
  write.csv(training_data, out_v2_csv, row.names = FALSE)
  message("v2 saved → ", out_v2_csv)

  # ── v3: clean final format ───────────────────────────────────────────────────
  # Columns kept: Row_ID, Coronavirus_Type, Study_Year, Fever_Abstract,
  #               Fever_MainText, PubMed_URL, mesh_terms, pmc_available
  # Columns removed: pmid (replaced by URL), title, abstract, language,
  #                  symptoms_queried, query_date, fevers_only, virus (renamed)
  training_data_v3 <- training_data |>
    transmute(
      Row_ID           = row_number(),
      Coronavirus_Type = virus,
      Study_Year       = year,
      Fever_Abstract   = Fever_Abstract,
      Fever_MainText   = Fever_MainText,
      PubMed_URL       = paste0("https://pubmed.ncbi.nlm.nih.gov/", pmid, "/"),
      MeSH_Terms       = mesh_terms,
      PMC_Available    = pmc_available
    )

  saveRDS(training_data_v3, out_v3_rds)
  write.csv(training_data_v3, out_v3_csv, row.names = FALSE)
  message("v3 saved → ", out_v3_csv)

  return(invisible(list(v2 = training_data, v3 = training_data_v3)))
}

# Run it
result        <- build_training_dataset()
training_data <- result$v2   # full version
training_data_v3 <- result$v3   # clean final version
