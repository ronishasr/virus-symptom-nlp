# Figure: UMAP projection of the learned word-embedding spaces of the two
# final Phase 1 Conv1D models, side by side.
# Section 3.1.5 "Learned Embedding Representation"
#
# Panel A - automatically labelled PMC corpus:
#   output/model_Fever_MainText_pmc/final_model/    (SavedModel; supplies the
#                                                      learned embedding weights)
#   output/model_Fever_MainText_pmc/tokenizer        (word -> token-index map)
# Panel B - manually labelled corpus:
#   output/model_Fever_MainText_manual/final_model/
#   output/model_Fever_MainText_manual/tokenizer
#
# Each panel is built independently: its own model, own tokenizer, own
# embedding matrix, own UMAP fit. The two panels are NOT a shared projection.
# representation_meta.rds is read for each and its tokenizer_fit_scope is
# printed as a verification that vocabulary construction used only that
# corpus's 80% train/validation partition, never its held-out test papers.
#
# This script does NOT read final_predictions.csv, cv_results.csv,
# threshold_scan_oof.csv, history_epoch_selection.rds or cleaned_data.rds --
# none of those contain the trained embedding matrix.
#
# Outputs:
#   output/visualizations/figure_umap_embedding_space.png
#   output/model_Fever_MainText_pmc/embedding_umap_coords.csv
#   output/model_Fever_MainText_pmc/embedding_nearest_neighbors_fever_terms.csv
#   output/model_Fever_MainText_manual/embedding_umap_coords.csv
#   output/model_Fever_MainText_manual/embedding_nearest_neighbors_fever_terms.csv

library(keras)
library(tensorflow)
library(dplyr)
library(ggplot2)

if (!requireNamespace("uwot", quietly = TRUE)) install.packages("uwot")
if (!requireNamespace("ggrepel", quietly = TRUE)) install.packages("ggrepel")
library(uwot)
library(ggrepel)

highlight_groups <- list(
  "Fever-related"          = c("fever", "fevers", "febrile", "pyrexia"),
  "Other symptoms"         = c("cough", "dyspnea", "fatigue", "breathlessness", "anosmia",
                                "chills", "temperature", "pneumonia"),
  "Severity"                = c("mild", "moderate", "severe", "critical", "hospitalized",
                                "hospital", "admission"),
  "Treatment/support"      = c("oxygen", "ventilation", "intubation", "icu",
                                "therapy", "mechanical"),
  "Virus terms"             = c("covid-19", "sars-cov-2", "coronavirus", "mers",
                                "covid", "sars", "infection"),
  "General research terms" = c("patients", "study", "results", "data", "methods")
)
fever_terms <- c("fever", "fevers", "febrile", "pyrexia")

# =============================================================================
# One corpus's embedding matrix, top-1,000 background, highlighted terms,
# UMAP fit, and fever-term nearest neighbours -- all self-contained so PMC
# and manual are never mixed into a shared projection.
# =============================================================================
build_embedding_panel <- function(out_dir, corpus_label) {

  message("\n=== ", corpus_label, " (", out_dir, ") ===")

  final_model     <- load_model_tf(file.path(out_dir, "final_model"), compile = FALSE)
  final_tokenizer <- load_text_tokenizer(file.path(out_dir, "tokenizer"))
  meta            <- readRDS(file.path(out_dir, "representation_meta.rds"))
  NUM_WORDS       <- meta$num_words

  message("tokenizer_fit_scope: ", meta$tokenizer_fit_scope)

  # Learned embedding weight matrix: VOCAB_SIZE x 64, row (Index + 1) holds
  # the vector for token Index (row 1 = padding/index 0, row 2 = OOV/index 1)
  embedding_matrix <- get_layer(final_model, name = "embedding")$get_weights()[[1]]
  message("Embedding matrix: ", nrow(embedding_matrix), " x ", ncol(embedding_matrix))

  # Full vocabulary restricted to indices the embedding layer has a trained
  # row for (0 = padding, 1 = OOV, 2..NUM_WORDS-1 = real words), in
  # descending-frequency order
  vocab_table <- data.frame(
    Word  = names(final_tokenizer$word_index),
    Index = as.integer(unlist(final_tokenizer$word_index)),
    stringsAsFactors = FALSE
  ) %>%
    filter(Index >= 2, Index <= NUM_WORDS - 1) %>%
    arrange(Index)

  top1000 <- vocab_table %>% slice_head(n = 1000)
  emb_top1000 <- embedding_matrix[top1000$Index + 1, , drop = FALSE]
  rownames(emb_top1000) <- top1000$Word

  # Highlighted terms, checked against THIS corpus's vocabulary only
  highlight_requested <- bind_rows(lapply(names(highlight_groups), function(g) {
    data.frame(Word = highlight_groups[[g]], Category = g, stringsAsFactors = FALSE)
  }))
  highlight_words <- highlight_requested %>% left_join(vocab_table, by = "Word")

  dropped <- highlight_words %>% filter(is.na(Index))
  if (nrow(dropped) > 0) {
    message("Dropped (absent from ", corpus_label, " vocabulary): ",
            paste(dropped$Word, collapse = ", "))
  }
  highlight_words <- highlight_words %>% filter(!is.na(Index))
  message("Highlighted terms retained: ", nrow(highlight_words),
          " (target range roughly 25-35)")

  # UMAP fit on the 1,000-word background; project any highlighted term
  # that fell outside that set into the same fitted space
  set.seed(42)
  um_model <- umap(
    emb_top1000,
    n_neighbors  = 15,
    min_dist     = 0.1,
    metric       = "cosine",
    n_components = 2,
    ret_model    = TRUE
  )

  background_coords <- data.frame(
    Word  = top1000$Word,
    UMAP1 = um_model$embedding[, 1],
    UMAP2 = um_model$embedding[, 2],
    stringsAsFactors = FALSE
  )

  in_background <- highlight_words %>% filter(Word %in% top1000$Word)
  out_of_sample <- highlight_words %>% filter(!Word %in% top1000$Word)

  highlight_coords_in <- in_background %>% left_join(background_coords, by = "Word")

  if (nrow(out_of_sample) > 0) {
    emb_out <- embedding_matrix[out_of_sample$Index + 1, , drop = FALSE]
    proj_out <- umap_transform(emb_out, um_model)
    highlight_coords_out <- out_of_sample %>%
      mutate(UMAP1 = proj_out[, 1], UMAP2 = proj_out[, 2])
  } else {
    highlight_coords_out <- highlight_words[0, ] %>% mutate(UMAP1 = numeric(0), UMAP2 = numeric(0))
  }

  highlight_coords <- bind_rows(highlight_coords_in, highlight_coords_out) %>%
    mutate(Category = factor(Category, levels = names(highlight_groups)))

  background_plot <- background_coords %>% filter(!Word %in% highlight_coords$Word)

  write.csv(
    bind_rows(
      background_coords %>% mutate(Highlighted = FALSE, Category = NA_character_),
      highlight_coords %>% select(Word, UMAP1, UMAP2, Category) %>%
        mutate(Highlighted = TRUE, Category = as.character(Category))
    ),
    file.path(out_dir, "embedding_umap_coords.csv"),
    row.names = FALSE
  )

  # Cosine-similarity nearest neighbours for the fever terms, in the
  # original 64-dimensional space (not the 2D UMAP projection)
  fever_terms_present <- intersect(fever_terms, vocab_table$Word)
  if (length(setdiff(fever_terms, fever_terms_present)) > 0) {
    message("Fever term(s) absent from ", corpus_label, " vocabulary: ",
            paste(setdiff(fever_terms, fever_terms_present), collapse = ", "))
  }

  emb_all <- embedding_matrix[vocab_table$Index + 1, , drop = FALSE]
  rownames(emb_all) <- vocab_table$Word
  emb_all_norm <- emb_all / sqrt(rowSums(emb_all^2))

  nearest_neighbors <- function(query_word, top_n = 10) {
    q <- emb_all_norm[query_word, ]
    sims <- as.vector(emb_all_norm %*% q)
    names(sims) <- rownames(emb_all_norm)
    sims <- sims[names(sims) != query_word]
    top <- sort(sims, decreasing = TRUE)[seq_len(top_n)]
    data.frame(
      query_term        = query_word,
      neighbor_rank      = seq_len(top_n),
      neighbor_word       = names(top),
      cosine_similarity  = round(unname(top), 4),
      stringsAsFactors = FALSE
    )
  }

  neighbor_results <- bind_rows(lapply(fever_terms_present, nearest_neighbors, top_n = 10))
  write.csv(
    neighbor_results,
    file.path(out_dir, "embedding_nearest_neighbors_fever_terms.csv"),
    row.names = FALSE
  )

  list(
    background = background_plot %>% mutate(Corpus = corpus_label),
    highlight  = highlight_coords %>% mutate(Corpus = corpus_label),
    neighbors  = neighbor_results %>% mutate(corpus = corpus_label)
  )
}

# =============================================================================
# Build both panels independently
# =============================================================================

panel_pmc    <- build_embedding_panel("output/model_Fever_MainText_pmc",    "Automatically labelled PMC")
panel_manual <- build_embedding_panel("output/model_Fever_MainText_manual", "Manually labelled")

panel_levels <- c("Automatically labelled PMC", "Manually labelled")
panel_labels <- c("(A) Automatically labelled PMC corpus", "(B) Manually labelled corpus")

background_all <- bind_rows(panel_pmc$background, panel_manual$background) %>%
  mutate(Corpus = factor(Corpus, levels = panel_levels, labels = panel_labels))
highlight_all <- bind_rows(panel_pmc$highlight, panel_manual$highlight) %>%
  mutate(Corpus = factor(Corpus, levels = panel_levels, labels = panel_labels))

message("\n=== Fever-term nearest neighbours (both corpora) ===")
print(bind_rows(panel_pmc$neighbors, panel_manual$neighbors))

# =============================================================================
# Plot: two independent panels, grey background vocabulary, highlighted
# terms labelled and grouped by category. Categories are annotations added
# after each panel's own projection; they play no part in the UMAP fit.
# =============================================================================

category_colors <- c(
  "Fever-related"          = "#2a78d6",
  "Other symptoms"         = "#eb6834",
  "Severity"                = "#1baf7a",
  "Treatment/support"      = "#eda100",
  "Virus terms"             = "#e87ba4",
  "General research terms" = "#4a3aa7"
)
category_shapes <- c(
  "Fever-related"          = 16,
  "Other symptoms"         = 17,
  "Severity"                = 15,
  "Treatment/support"      = 18,
  "Virus terms"             = 8,
  "General research terms" = 4
)

p <- ggplot() +
  geom_point(
    data = background_all, aes(x = UMAP1, y = UMAP2),
    color = "#c3c2b7", size = 1, alpha = 0.55
  ) +
  geom_point(
    data = highlight_all,
    aes(x = UMAP1, y = UMAP2, color = Category, shape = Category),
    size = 3.2, stroke = 1
  ) +
  geom_text_repel(
    data = highlight_all,
    aes(x = UMAP1, y = UMAP2, label = Word, color = Category),
    size = 3, fontface = "bold", show.legend = FALSE,
    max.overlaps = Inf, seed = 42, segment.size = 0.3, segment.color = "#898781"
  ) +
  facet_wrap(~ Corpus, scales = "free", nrow = 1) +
  scale_color_manual(values = category_colors, name = NULL) +
  scale_shape_manual(values = category_shapes, name = NULL) +
  labs(
    x = "UMAP dimension 1", y = "UMAP dimension 2",
    caption = paste0(
      "Grey points represent the broader vocabulary included in each projection, while selected fever-related, symptom,",
      "severity, treatment/support, virus and general research terms are highlighted. Each projection was generated\n",
      "independently from the corresponding final model and tokenizer. The plots are descriptive; positions and",
      "distances should not be compared directly between panels."
    )
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid = element_blank(),
    strip.background = element_rect(fill = "#f0efec", color = NA),
    strip.text = element_text(face = "bold", color = "#0b0b0b", size = 11),
    axis.text = element_blank(),
    axis.ticks = element_blank(),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    legend.position = "bottom",
    legend.text = element_text(size = 10),
    plot.caption = element_text(color = "#52514e", size = 9, hjust = 0.5, margin = margin(t = 10)),
    panel.spacing = unit(2, "lines")
  ) +
  guides(color = guide_legend(nrow = 2, override.aes = list(size = 3.5)))

print(p)

# Save figure
dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_umap_embedding_space.png",
  plot = p, width = 15, height = 7.5, dpi = 300, bg = "#fcfcfb"
)
