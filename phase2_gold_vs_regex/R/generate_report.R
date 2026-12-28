# Generates the final HTML report for the nested-CV 2x2 comparison (CNN vs
# BiomedBERT, Gold vs Regex training labels, every condition evaluated
# against Gold). See the approved plan:
#
# Reads:
#   data/CoV_Fever_GoldenLabels.csv          -- annotation summary + error_type
#   output/model_comparison_results.xlsx     -- summary / bootstrap_comparisons /
#                                                baselines / oof_predictions sheets

library(readxl)
library(readr)
library(dplyr)
library(here)

`%+%` <- function(a, b) paste0(a, b)

cat("Generating comparison report...\n")

golden <- read_csv(here::here("data", "CoV_Fever_GoldenLabels.csv"), col_types = cols(.default = "c")) %>%
  mutate(pmid = as.character(pmid), Fever_MainText_Gold = as.integer(Fever_MainText_Gold))

results_path <- here::here("output", "model_comparison_results.xlsx")
summary_table <- read_excel(results_path, sheet = "summary")
bootstrap_table <- read_excel(results_path, sheet = "bootstrap_comparisons")
baselines_table <- read_excel(results_path, sheet = "baselines")
oof <- read_excel(results_path, sheet = "oof_predictions") %>% mutate(pmid = as.character(pmid))

n_total <- nrow(golden)
n_yes <- sum(golden$Fever_MainText_Gold == 1)
n_no <- sum(golden$Fever_MainText_Gold == 0)

error_breakdown <- golden %>%
  filter(error_type != "-- N/A --") %>%
  count(error_type, name = "count") %>%
  arrange(desc(count))

# Accuracy by error_type, ALL 4 conditions -- every condition is now scored
# against the same Gold answer key, so this comparison is meaningful for all
# of them (previously only the Gold-trained two made sense to show this way).
error_perf <- golden %>%
  select(pmid, error_type) %>%
  inner_join(oof, by = "pmid") %>%
  mutate(
    cnn_gold_correct = cnn_gold_pred_label == gold_label,
    cnn_regex_correct = cnn_regex_pred_label == gold_label,
    bert_gold_correct = bert_gold_pred_label == gold_label,
    bert_regex_correct = bert_regex_pred_label == gold_label
  ) %>%
  group_by(error_type) %>%
  summarise(
    n = n(),
    cnn_gold = round(mean(cnn_gold_correct), 3), cnn_regex = round(mean(cnn_regex_correct), 3),
    bert_gold = round(mean(bert_gold_correct), 3), bert_regex = round(mean(bert_regex_correct), 3),
    .groups = "drop"
  )

fmt_pct <- function(x) sprintf("%.3f", x)

html_report <- paste0("
<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <title>Fever Detection - CNN vs BiomedBERT, Gold vs Regex Training Labels (Nested CV)</title>
  <style>
    body {
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      max-width: 1000px;
      margin: 0 auto;
      padding: 20px;
      line-height: 1.6;
      color: #333;
      background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .container { background: white; padding: 40px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
    h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
    h2 { color: #34495e; margin-top: 30px; border-left: 4px solid #3498db; padding-left: 10px; }
    .summary-box { background: #ecf0f1; padding: 15px; border-radius: 5px; margin: 15px 0; border-left: 4px solid #3498db; }
    .note-box { background: #fef9e7; padding: 15px; border-radius: 5px; margin: 15px 0; border-left: 4px solid #f39c12; font-size: 14px; }
    table { width: 100%; border-collapse: collapse; margin: 20px 0; font-size: 14px; }
    th, td { padding: 10px; text-align: left; border-bottom: 1px solid #bdc3c7; }
    th { background: #3498db; color: white; font-weight: bold; }
    tr:hover { background: #f8f9fa; }
    .metric-box { display: inline-block; background: #3498db; color: white; padding: 20px; margin: 10px 10px 10px 0; border-radius: 5px; text-align: center; min-width: 150px; }
    .metric-value { font-size: 32px; font-weight: bold; }
    .metric-label { font-size: 14px; margin-top: 5px; }
    .sig-yes { color: #27ae60; font-weight: bold; }
    .sig-no { color: #7f8c8d; }
    .footer { margin-top: 40px; text-align: center; color: #7f8c8d; font-size: 12px; border-top: 1px solid #bdc3c7; padding-top: 20px; }
  </style>
</head>
<body>
  <div class='container'>
    <h1>Fever Detection in Coronavirus Literature</h1>
    <p><strong>Comparison Report</strong> — CNN vs. BiomedBERT, Gold vs. Regex training labels, nested 5-fold outer CV
    with an inner Gold-labelled holdout for model selection</p>

    <div class='note-box'>
      <strong>Methodology note:</strong> training label varies by condition (Gold or Regex), but model selection
      (epoch count, decision threshold) and final evaluation are always against Gold, for every condition —
      including Regex-trained models. This answers &quot;which architecture + training-label combination best
      predicts the true clinical answer&quot;, not &quot;can a model reproduce its own training label's rule&quot;.
    </div>

    <h2>Dataset</h2>
    <div class='summary-box'>
      <p>
        <strong>" %+% n_total %+% "</strong> manually annotated papers. 5 outer folds (~120 papers each), each
        held out exactly once as a blind test set, scored against Gold. Model selection (epoch count, decision
        threshold) uses a separate 96-paper inner-validation slice carved from the remaining 480 papers — the
        outer test fold is never touched by any selection decision.
      </p>
    </div>
    <div class='metric-box'><div class='metric-value'>" %+% n_total %+% "</div><div class='metric-label'>Total Papers</div></div>
    <div class='metric-box'><div class='metric-value'>" %+% n_yes %+% "</div><div class='metric-label'>Gold: Fever Present</div></div>
    <div class='metric-box'><div class='metric-value'>" %+% n_no %+% "</div><div class='metric-label'>Gold: Fever Absent</div></div>

    <h2>Model Comparison (2×2), Scored Against Gold</h2>
    <p>Primary result: pooled out-of-fold metrics over all 600 papers. Fold mean ± SD (5 outer folds) shown
    alongside as descriptive information only — not a formal confidence interval; see the bootstrap comparisons
    below for that.</p>
    <table>
      <tr>
        <th>Condition</th><th>Pooled Accuracy</th><th>Pooled F1</th>
        <th>Fold-mean F1 ± SD</th>
      </tr>
")

for (i in seq_len(nrow(summary_table))) {
  row <- summary_table[i, ]
  html_report <- paste0(html_report, "
      <tr>
        <td><strong>" %+% row$condition_label %+% "</strong></td>
        <td>" %+% fmt_pct(row$pooled_accuracy) %+% "</td>
        <td style='font-weight: bold; color: #27ae60;'>" %+% fmt_pct(row$pooled_f1) %+% "</td>
        <td>" %+% fmt_pct(row$fold_mean_f1) %+% " ± " %+% fmt_pct(row$fold_sd_f1) %+% "</td>
      </tr>
  ")
}

html_report <- paste0(html_report, "
    </table>

    <h2>Prespecified Comparisons — Paired Stratified Bootstrap (F1 differences)</h2>
    <p>10,000 resamples, pmids resampled with replacement stratified by Gold class, all 4 conditions' predictions
    kept together per resampled paper. Reporting the raw 95% CI-excludes-zero read alongside the Holm-adjusted
    call across these 5 comparisons — never just \"statistically significant\" on its own.</p>
    <table>
      <tr>
        <th>Comparison</th><th>F1 difference</th><th>95% CI</th>
        <th>CI excludes zero?</th><th>Holm-adjusted p</th><th>Holm-significant (α=0.05)?</th>
      </tr>
")

for (i in seq_len(nrow(bootstrap_table))) {
  row <- bootstrap_table[i, ]
  ci_class <- if (isTRUE(row$ci_excludes_zero)) "sig-yes" else "sig-no"
  holm_class <- if (isTRUE(row$holm_significant_at_05)) "sig-yes" else "sig-no"
  html_report <- paste0(html_report, "
      <tr>
        <td><strong>" %+% row$comparison %+% "</strong></td>
        <td>" %+% fmt_pct(row$point_estimate) %+% "</td>
        <td>[" %+% fmt_pct(row$ci_low) %+% ", " %+% fmt_pct(row$ci_high) %+% "]</td>
        <td class='" %+% ci_class %+% "'>" %+% ifelse(row$ci_excludes_zero, "Yes", "No") %+% "</td>
        <td>" %+% fmt_pct(row$p_value_holm) %+% "</td>
        <td class='" %+% holm_class %+% "'>" %+% ifelse(row$holm_significant_at_05, "Yes", "No") %+% "</td>
      </tr>
  ")
}

html_report <- paste0(html_report, "
    </table>

    <h2>Baselines (No Training), Scored Against Gold</h2>
    <p>Kept separate from the primary 2×2 — shows whether the trained models actually improve on the raw regex
    flag or a naive majority-class guess. The majority-class baseline is itself leakage-free: each outer fold's
    majority is computed from that fold's own 480-paper training pool only, never from all 600 papers.</p>
    <table>
      <tr><th>Baseline</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1</th></tr>
")

for (i in seq_len(nrow(baselines_table))) {
  row <- baselines_table[i, ]
  html_report <- paste0(html_report, "
      <tr>
        <td><strong>" %+% row$baseline %+% "</strong></td>
        <td>" %+% fmt_pct(row$pooled_accuracy) %+% "</td><td>" %+% fmt_pct(row$pooled_precision) %+% "</td>
        <td>" %+% fmt_pct(row$pooled_recall) %+% "</td><td>" %+% fmt_pct(row$pooled_specificity) %+% "</td>
        <td>" %+% fmt_pct(row$pooled_f1) %+% "</td>
      </tr>
  ")
}

html_report <- paste0(html_report, "
    </table>

    <h2>Label Error Analysis (from manual annotation)</h2>
    <p>Among the manually annotated papers, error categories where the regex label disagreed with the gold label:</p>
    <table>
      <tr><th>Error Type</th><th>Count</th></tr>
")

for (i in seq_len(nrow(error_breakdown))) {
  row <- error_breakdown[i, ]
  html_report <- paste0(html_report, "
      <tr><td>" %+% row$error_type %+% "</td><td>" %+% row$count %+% "</td></tr>
  ")
}

html_report <- paste0(html_report, "
    </table>

    <h2>Accuracy by Error Type — All 4 Conditions (vs. Gold)</h2>
    <table>
      <tr><th>Error Type</th><th>n</th><th>CNN×Gold</th><th>CNN×Regex</th><th>BERT×Gold</th><th>BERT×Regex</th></tr>
")

for (i in seq_len(nrow(error_perf))) {
  row <- error_perf[i, ]
  html_report <- paste0(html_report, "
      <tr><td>" %+% row$error_type %+% "</td><td>" %+% row$n %+% "</td>
      <td>" %+% row$cnn_gold %+% "</td><td>" %+% row$cnn_regex %+% "</td>
      <td>" %+% row$bert_gold %+% "</td><td>" %+% row$bert_regex %+% "</td></tr>
  ")
}

html_report <- paste0(html_report, "
    </table>

    <div class='footer'>
      <p>Report generated: " %+% format(Sys.time(), '%Y-%m-%d %H:%M:%S') %+% "</p>
      <p>Fever Detection Annotation Project — Master Thesis 2026</p>
    </div>
  </div>
</body>
</html>
")

writeLines(html_report, here::here("output", "fever_detection_partial_report.html"))
cat("✓ Report saved to: output/fever_detection_partial_report.html\n")

cat("\n========== REPORT SUMMARY ==========\n")
cat("Papers:", n_total, "| Gold fever present:", n_yes, "| Gold fever absent:", n_no, "\n")
cat("\nModel comparison (2x2, pooled vs Gold):\n")
print(summary_table %>% select(condition_label, pooled_f1, fold_mean_f1, fold_sd_f1))
cat("\nBootstrap comparisons:\n")
print(bootstrap_table %>% select(comparison, point_estimate, ci_low, ci_high, ci_excludes_zero, holm_significant_at_05))
cat("\n✓ Ready to present.\n")
