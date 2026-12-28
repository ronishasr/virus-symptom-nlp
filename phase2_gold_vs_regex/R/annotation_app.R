library(shiny)
library(readr)
library(readxl)
library(writexl)
library(here)

`%+%` <- function(a, b) paste0(a, b)

# here::here() finds the project root by locating the .Rproj file, regardless
# of what R's current working directory happens to be. Plain relative paths
# like "output/fever_annotations.xlsx" silently resolve against the WRONG
# folder if the app is launched any way other than "open the .Rproj first".
annotation_file <- here::here("output", "fever_annotations.xlsx")

pubmed_url <- function(pmid) paste0("https://pubmed.ncbi.nlm.nih.gov/", pmid, "/")

# Loads the sample + existing annotations FRESH from disk. This must be called
# inside server(), not at the top of the script: the top level only runs once,
# the first time the R process starts the app — but if you just close the
# browser tab and reopen it while that same R process is still alive (e.g. via
# RStudio's "Run App"), Shiny starts a NEW session by calling server() again
# WITHOUT re-running the top-level code. If loading happened up here, every
# reconnect would silently reuse whatever the file looked like at that very
# first launch — including "0 annotations" — and the next save could overwrite
# real progress made in between. Loading here instead means every new session,
# and every full R restart, both re-read the current state of the file.
load_session_data <- function() {
  cat("Project root resolved to:", here::here(), "\n")

  # Picks up every annotation_sample_*.csv in data/ — round 1
  # (annotation_sample_150.csv), round 2 (annotation_sample_round2_200.csv)
  # so far, and any future rounds you add the same way, without needing to
  # touch this script again.
  sample_files <- Sys.glob(here::here("data", "annotation_sample_*.csv"))
  cat("Loading", length(sample_files), "sample file(s):", paste(basename(sample_files), collapse = ", "), "\n")
  data <- do.call(rbind, lapply(sample_files, read_csv, show_col_types = FALSE))
  data <- data[!duplicated(data$pmid), ]  # safety net if rounds ever overlap

  # We deliberately do NOT build direct PMC links from the local `pmcid`
  # column in CoV_Fever_TrainingData_v4.csv — it's corrupted: at least 34
  # pmcids are each reused across two different pmids (confirmed 2026-07-15,
  # e.g. pmcid 12864909 is stored for both PMID 32283980 and PMID 41530213,
  # two unrelated papers), so a link built from it can silently point at the
  # wrong article. Every paper links through PubMed by pmid instead — PubMed
  # itself shows a live, correct "Free full text in PMC" link when one
  # exists, which isn't vulnerable to this local data error.

  if (file.exists(annotation_file)) {
    existing <- read_excel(annotation_file)
    if (!"pmc_link_available" %in% names(existing)) existing$pmc_link_available <- NA
    annotated_pmids <- existing$pmid
    data <- data[!(data$pmid %in% annotated_pmids), ]
    cat("Found", nrow(existing), "existing annotations — resuming with", nrow(data), "papers left.\n")
  } else {
    existing <- data.frame()
    cat("No existing annotation file found at", annotation_file, "— starting fresh from paper 1.\n")
    cat("(If you expect to be resuming previous work, stop now and check you're in the right project folder!)\n")
  }

  list(data = data, existing = existing)
}

ui <- fluidPage(
  tags$head(tags$style(HTML("
    body { font-family: Arial, sans-serif; }
    .abstract-box {
      border: 1px solid #ccc;
      padding: 15px;
      background-color: #f9f9f9;
      border-radius: 5px;
      margin-bottom: 20px;
      max-height: 300px;
      overflow-y: auto;
    }
    .title-box {
      font-weight: bold;
      font-size: 16px;
      margin-bottom: 10px;
      color: #333;
    }
    .progress-box {
      font-size: 14px;
      color: #666;
      margin-bottom: 10px;
    }
    .control-section {
      background-color: #f0f0f0;
      padding: 15px;
      border-radius: 5px;
      margin-top: 20px;
    }
  "))),

  titlePanel("🔬 Fever Detection Annotation Tool"),

  sidebarLayout(
    sidebarPanel(
      width = 3,
      h3("Instructions"),
      p("Read the abstract, then click through to the full text link to check the main text. Does this paper report fever as a clinical finding in the main text?"),
      hr(),

      selectInput("label",
                  "Does main text report fever?",
                  c("-- Select --", "YES", "NO"),
                  selected = "-- Select --"),

      selectInput("error_type",
                  "Error type (if NO selected):",
                  c("-- N/A --", "none", "negation", "incidental", "contradiction", "unclear"),
                  selected = "-- N/A --"),

      textAreaInput("notes",
                    "Notes:",
                    placeholder = "Optional notes...",
                    rows = 3),

      actionButton("save_btn", "Save & Next", class = "btn-success btn-lg", width = "100%"),

      hr(),
      textOutput("progress_text"),
      tags$style(type = "text/css", "#progress_text { font-weight: bold; color: #007bff; }")
    ),

    mainPanel(
      width = 9,

      div(class = "progress-box",
          textOutput("paper_number")
      ),

      div(class = "title-box",
          textOutput("paper_title")
      ),

      div(class = "abstract-box",
          h4("Abstract:"),
          textOutput("paper_abstract")
      ),

      div(class = "abstract-box",
          h4("Main Text:"),
          uiOutput("fulltext_link")
      ),

      div(class = "abstract-box",
          h4("Status:"),
          textOutput("status_msg")
      )
    )
  )
)

server <- function(input, output, session) {
  session_data <- load_session_data()

  # Fixed once per session — the true sample size (e.g. 150). rv$data doesn't
  # shrink as you annotate (current_row just walks forward through it; rows
  # aren't removed), while rv$results grows with every save. Recomputing
  # "total_done + nrow(rv$data)" on every render double-counts each paper you
  # finish during the session — the sample size itself never changes, so it
  # shouldn't be recomputed from those two moving/fixed parts.
  total_papers <- nrow(session_data$data) + nrow(session_data$existing)

  rv <- reactiveValues(
    current_row = 1,
    data = session_data$data,
    results = session_data$existing
  )

  output$paper_number <- renderText({
    total_done <- nrow(rv$results)

    paste0(
      "Paper: ", total_done + 1, " / ", total_papers,
      " (", round((total_done / total_papers) * 100), "% complete)"
    )
  })

  output$progress_text <- renderText({
    total_done <- nrow(rv$results)

    paste0(
      "✓ ", total_done, " / ", total_papers, " annotated"
    )
  })

  output$paper_title <- renderText({
    if (rv$current_row <= nrow(rv$data)) {
      rv$data$title[rv$current_row]
    } else {
      "All papers annotated! 🎉"
    }
  })

  output$paper_abstract <- renderText({
    if (rv$current_row <= nrow(rv$data)) {
      text <- rv$data$abstract[rv$current_row]
      if (is.na(text)) "Abstract not available" else text
    } else {
      ""
    }
  })

  output$fulltext_link <- renderUI({
    if (rv$current_row <= nrow(rv$data)) {
      pmid <- rv$data$pmid[rv$current_row]
      tags$a(
        "📄 Open on PubMed →",
        href = pubmed_url(pmid), target = "_blank",
        class = "btn btn-primary",
        style = "margin-right: 10px;"
      )
    }
  })

  output$status_msg <- renderText({
    if (rv$current_row <= nrow(rv$data)) {
      "PMID: " %+% rv$data$pmid[rv$current_row]
    } else {
      paste(
        "✓ Annotation complete!",
        "\n✓ All results saved to: output/fever_annotations.xlsx",
        "\n\nNext: Run train_models.R to train CNN & PubMedBERT"
      )
    }
  })

  observeEvent(input$save_btn, {
    if (input$label == "-- Select --") {
      showNotification("Please select YES or NO", type = "warning")
      return()
    }

    if (rv$current_row <= nrow(rv$data)) {
      pmid <- rv$data$pmid[rv$current_row]
      title <- rv$data$title[rv$current_row]
      abstract <- rv$data$abstract[rv$current_row]

      new_row <- data.frame(
        pmid = pmid,
        title = title,
        abstract = abstract,
        annotation_label = input$label,
        error_type = input$error_type,
        notes = input$notes,
        # kept only so rbind() below doesn't break against earlier rows that
        # have this column (from before the corrupted pmcid link was
        # dropped) — no longer meaningful for new rows, since every paper now
        # links via PubMed regardless.
        pmc_link_available = NA,
        timestamp = Sys.time()
      )

      # Safety net: if this pmid was somehow already annotated (e.g. the resume
      # check above didn't find the file), overwrite that row instead of
      # appending a duplicate, so a mixed-up working directory can't silently
      # corrupt the golden labels with repeated rows for the same paper.
      if (nrow(rv$results) > 0 && pmid %in% rv$results$pmid) {
        rv$results <- rv$results[rv$results$pmid != pmid, ]
        showNotification(paste("PMID", pmid, "was already annotated — updated its existing row instead of duplicating it."), type = "warning")
      }
      rv$results <- rbind(rv$results, new_row)

      # Save to Excel
      if (ncol(rv$results) > 0) {
        write_xlsx(rv$results, annotation_file)
      }

      # Move to next
      rv$current_row <- rv$current_row + 1

      # Reset inputs
      updateSelectInput(session, "label", selected = "-- Select --")
      updateSelectInput(session, "error_type", selected = "-- N/A --")
      updateTextAreaInput(session, "notes", value = "")

      if (rv$current_row > nrow(rv$data)) {
        showNotification("✓ All annotations complete! File saved.", type = "message")
      }
    }
  })
}

shinyApp(ui, server)
