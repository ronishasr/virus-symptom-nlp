# Figure (3.1.1): Section-level fever prevalence and density, Phase 1 PMC
# SARS-CoV-2 corpus, restricted to Fever_MainText == 1 (n = 987), split into
# Abstract-visible fever (n = 582) vs Abstract-hidden fever (n = 405).
#
# Frozen source table, produced by the section-parsing audit (full-text
# re-fetched from PMC and canonicalised into Introduction/Methods/Results/
# Discussion/Conclusion/Other -- see quality report for integrity checks):
#   output/pmc_sars_cov2/phase1_section_fever_audit.csv
#
# Panel A: proportion of papers with >=1 fever/fevers mention in each
#          section, denominator = papers that actually contain that section
#          (tokens > 0), not the group total.
# Panel B: mean fever mentions per 1,000 section tokens, with 95% CI,
#          same denominator restriction.
#
# Output: output/visualizations/figure_section_fever_prevalence_density.png

library(readr)
library(dplyr)
library(ggplot2)

if (!requireNamespace("patchwork", quietly = TRUE)) install.packages("patchwork")
library(patchwork)

audit <- read_csv("output/pmc_sars_cov2/phase1_section_fever_audit.csv")

section_order <- c("Introduction", "Methods", "Results", "Discussion", "Conclusion", "Other")
group_order <- c("Abstract-visible fever", "Abstract-hidden fever")

audit <- audit %>%
  filter(tokens > 0) %>%  # only papers that actually contain this section
  mutate(
    section = factor(section, levels = section_order),
    group = factor(group, levels = group_order)
  )

group_colors <- c("Abstract-visible fever" = "#2a78d6", "Abstract-hidden fever" = "#eb6834")

# =============================================================================
# Panel A -- prevalence: proportion of (section-containing) papers with
# >=1 fever mention in that section
# =============================================================================

prevalence_df <- audit %>%
  group_by(group, section) %>%
  summarise(
    n_with_section = n(),
    n_with_fever = sum(fever_present),
    prop = n_with_fever / n_with_section,
    .groups = "drop"
  )

print(prevalence_df)

panel_a <- ggplot(prevalence_df, aes(x = section, y = prop, color = group, group = group)) +
  geom_line(linewidth = 1.1) +
  geom_point(size = 3) +
  scale_color_manual(values = group_colors, name = NULL) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, by = 0.2),
                      labels = scales::percent_format(accuracy = 1)) +
  labs(x = NULL, y = "Proportion of papers with ≥1 fever mention", tag = "A") +
  theme_minimal(base_size = 12) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#0b0b0b"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    legend.position = "top",
    plot.tag = element_text(face = "bold", size = 14)
  )

# =============================================================================
# Panel B -- density: mean fever mentions per 1,000 section tokens, 95% CI
# =============================================================================

density_df <- audit %>%
  group_by(group, section) %>%
  summarise(
    n = n(),
    mean_density = mean(density_per_1000),
    sd_density = sd(density_per_1000),
    se = sd_density / sqrt(n),
    ci_lower = pmax(0, mean_density - qt(0.975, df = n - 1) * se),
    ci_upper = mean_density + qt(0.975, df = n - 1) * se,
    .groups = "drop"
  )

print(density_df)

panel_b <- ggplot(density_df, aes(x = section, y = mean_density, color = group, group = group)) +
  geom_errorbar(aes(ymin = ci_lower, ymax = ci_upper), width = 0.12,
                position = position_dodge(width = 0.3), linewidth = 0.8) +
  geom_line(position = position_dodge(width = 0.3), linewidth = 1.1) +
  geom_point(position = position_dodge(width = 0.3), size = 3) +
  scale_color_manual(values = group_colors, name = NULL) +
  labs(x = NULL, y = "Mean fever mentions per 1,000 section tokens\n(95% CI)", tag = "B") +
  theme_minimal(base_size = 12) +
  theme(
    plot.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.background = element_rect(fill = "#fcfcfb", color = NA),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "#e1e0d9", linewidth = 0.4),
    axis.line = element_line(color = "#c3c2b7", linewidth = 0.4),
    axis.ticks = element_blank(),
    axis.text = element_text(color = "#0b0b0b"),
    axis.title = element_text(face = "bold", color = "#0b0b0b"),
    legend.position = "top",
    plot.tag = element_text(face = "bold", size = 14)
  )

# =============================================================================
# Combine
# =============================================================================

p <- panel_a + panel_b

print(p)

dir.create("output/visualizations", recursive = TRUE, showWarnings = FALSE)
ggsave(
  "output/visualizations/figure_section_fever_prevalence_density.png",
  plot = p, width = 13, height = 5.5, dpi = 300, bg = "#fcfcfb"
)
