# Identifying reported symptoms of viral infection in scientific literature

Can a machine-learning model read a paper's **abstract** and tell you whether
fever is reported as a clinical finding in its **full text** — and is that
better than simply searching the full text for the word "fever"?

Short answer: at the level of a whole document, no. The keyword rule wins.
This repository contains the pipeline, the evaluation that establishes that,
and the cross-virus experiments that show where a trained model does help.

MSc thesis, Institute for Animal Genomics, University of Veterinary Medicine
Hannover (TiHo), 2026. R and Python.

---

## The problem

During an emerging outbreak, symptom information appears first in free-text
literature, in volumes too large to curate by hand. The usual automated
shortcut is keyword matching, which cannot distinguish a symptom that is
*mentioned* from one that is *reported as a finding in this study's patients*.
A paper may name fever while listing exclusion criteria, while citing someone
else's cohort, or while stating that fever was **absent**.

A model trained on keyword-derived labels inherits every one of those mistakes.
The question this thesis asks is how much that actually costs, and the answer
required building the keyword-free comparison that nobody had built.

## What was done

**Phase 1 — can the abstract predict the full text?**
2,067 SARS-CoV-2 papers retrieved from PubMed; 1,692 with a PMC full-text link;
1,591 successfully labelled by a regular expression applied to the full text.
Of those, 987 (62.0%) mention fever in the main text. Three shallow
architectures were compared under matched 5-fold cross-validation with a
leakage-safe per-fold tokeniser, then the winner was tuned over a 16-point grid.

**Phase 2 — were the labels the problem?**
600 of those papers were read and annotated by hand for whether fever is
reported as a clinical finding. A CNN and the domain-specific transformer
BiomedBERT were each trained on the manual labels and on the keyword labels —
four conditions — inside one shared nested cross-validation scaffold where
model selection and final scoring always use the manual labels, whatever the
model was trained on. This isolates the effect of label quality from the effect
of model capacity.

**Cross-virus transfer.** The frozen Phase 1 model was applied to MERS-CoV and
HCoV-HKU1 papers it had never seen, then compared against a model trained on
several coronaviruses and tested on the identical held-out papers.

---

## Results

### Nothing beat the keyword rule

![Pooled F1 of the four trained conditions against the untrained keyword rule](figures/phase2_f1_vs_baseline.png)

| Condition | Precision | Recall | Specificity | Pooled F1 |
|:---|---:|---:|---:|---:|
| CNN, manual labels | 0.762 | 0.940 | 0.407 | **0.842** |
| CNN, keyword labels | 0.751 | 0.955 | 0.362 | 0.841 |
| BiomedBERT, manual labels | 0.764 | 0.903 | 0.437 | 0.827 |
| BiomedBERT, keyword labels | 0.735 | 0.963 | 0.302 | 0.834 |
| *Keyword rule, untrained* | 0.789 | 0.940 | 0.493 | *0.858* |
| *Majority class* | 0.668 | 1.000 | 0.000 | *0.801* |

All five pre-specified contrasts had bootstrap confidence intervals spanning
zero, and no comparison survived Holm correction. Neither architecture nor
label source nor their interaction made a detectable difference. Note the
specificity column: every trained model says "fever" more readily than the
keyword rule does, and that is where the F1 goes.

**The honest reading.** When the task collapses to "does this term appear in
this document", a transparent rule is hard to beat, and 480 training papers are
not enough to learn anything the rule does not already encode. Reporting that
clearly was the point of the nested design — it was built so that a null result
would be interpretable rather than ambiguous.

### Where a trained model does earn its place

![Zero-shot versus multi-virus training on identical held-out papers](figures/cross_virus_transfer.png)

Applied cold to two unseen coronaviruses, the Phase 1 model collapsed to
F1 0.511 — it kept recall at 0.958 but specificity fell to 0.189, meaning it
called almost everything positive. Training on several coronaviruses and
testing on the *same* held-out papers raised F1 to 0.632, and specificity from
0.189 to 0.698, at a cost of 19 points of recall. Breadth of training data
helped where extra model capacity and cleaner labels did not.

### Phase 1 details

| | Manually labelled corpus | Auto-labelled PMC corpus |
|:---|---:|---:|
| Papers | 1,010 | 1,591 |
| Positive rate | 76.4% | 62.0% |
| Best architecture | Conv1D | Conv1D |
| Cross-validated F1 | 0.9074 ± 0.0152 | 0.8153 ± 0.0169 |
| Cross-validated AUC | 0.9097 ± 0.0218 | 0.8305 ± 0.0179 |
| Selected threshold | 0.44 | 0.39 |
| Held-out F1 | 0.8940 | 0.8345 |
| Held-out AUC | 0.9059 | 0.8537 |

Conv1D beat global average pooling by 0.0043 F1 and BiLSTM by 0.0156 on the
PMC corpus — margins smaller than the fold-to-fold standard deviation, so the
architecture was chosen on cost and stability rather than on a real difference.
The 16-point grid spanned 0.8924 to 0.9118, again a narrow band. A sequence
length of 400 tokens covers 93.3% of abstracts without truncation.

---

## How to run it

Each phase is a self-contained project; paths resolve through
[`here`](https://here.r-lib.org/), so open the phase folder as the working
directory and the scripts find their own inputs.

```r
install.packages(c("here", "readr", "dplyr", "tibble", "stringr", "ggplot2",
                   "rentrez", "xml2", "jsonlite", "readxl", "writexl",
                   "keras", "tensorflow"))
```

```bash
pip install transformers torch datasets scikit-learn pandas numpy
```

Set an NCBI API key in `.Renviron` as `NCBI_API_KEY=...` before any fetching
step. It is optional, and raises the rate limit from 3 to 10 requests/second.

### Phase 1

```r
source("R/fetch_label_sars.R")                  # PubMed + PMC retrieval and keyword labelling
source("R/text_preprocessing_corrected.R")      # cleaning; tokenisation deferred to each fold
source("R/experiments/architecture_comparison.R")
source("R/experiments/hyperparameter_search.R")
source("R/model_train_evaluate_corrected.R")    # final model, threshold scan, held-out scoring
source("R/cross_virus/fetch_pmc_papers.R")      # MERS-CoV and HCoV-HKU1
source("R/cross_virus/evaluate_cross_virus_final.R")
source("R/cross_virus/train_combined_final.R")
```

`docs/automated_lit_retrieval_walkthrough.Rmd` and
`docs/model_pipeline_walkthrough.Rmd` narrate the retrieval and modelling
pipelines step by step.

### Phase 2

```r
source("R/rehydrate_abstracts.R")       # re-downloads the abstract text — run this first
source("R/build_regex_dataset.R")
source("R/build_nested_cv_assignment.R")
source("R/run_cnn_cv.R")                # 20 CNN fits, CPU, a few minutes
```

```bash
python bert/run_bert_cv.py              # 20 transformer fits; needs a CUDA GPU
```

```r
source("R/build_comparison_report.R")   # merges both arms into output/model_comparison_results.xlsx
source("R/generate_report.R")
```

`R/annotation_app.R` is the Shiny app used to produce the manual labels.

### Figures

`R/figures/` holds the thesis figures. The two figures in this README are
regenerated independently, straight from the committed result files, by
`python3 figures/make_readme_figures.py` — it recomputes every value from the
stored per-paper predictions rather than reading any summary table.

---

## A note on the data

The annotations, the labels, the fold assignments and every result file here
are original work and are included in full.

**The abstract text is not.** Those abstracts belong to their publishers and
are not mine to redistribute, so `data/CoV_Fever_GoldenLabels_notext.csv`
ships the PubMed IDs, both labels and the disagreement codes, and
`R/rehydrate_abstracts.R` re-downloads the text from PubMed in about a minute.
PubMed records are revised over time, so a small number of differences from the
original run are expected. Full-text articles and the cached PMC XML are not in
this repository for the same reason.

`data/fever_nested_cv_assignment.csv` fixes the fold membership, so a rerun
reproduces the published splits exactly rather than redrawing them.

### The 600 annotated papers

Gold: 401 positive, 199 negative. Keyword rule: 478 positive, 122 negative.
The two agree on 475 papers (79.2%) and disagree on 125 — 101 where the rule
over-calls fever and 24 where it misses. Where the rule over-called, the reason
was recorded: 49 incidental mentions, 26 contradictions, 14 explicit negations,
and 105 papers in which the full text simply did not report fever as a finding.
Papers span 2020 to 2026. Single annotator, so there is no inter-annotator
agreement statistic — see the limitations below.

---

## Limitations

These are the things I would raise myself before a reviewer did.

- **One annotator.** All 600 gold labels are mine. There is no second reader
  and therefore no agreement statistic, so the label noise is unquantified.
  This is the single biggest weakness in the Phase 2 design.
- **A null result is not proof of absence.** With 480 training papers per fold
  and 125 disagreement cases, the study can rule out a large effect of label
  quality but not a small one. The confidence intervals are the honest summary.
- **One seed per condition in the primary run.** `R/run_cnn_cv_seedcheck.R` and
  `bert/run_bert_cv_optimization.py` are exploratory multi-seed and
  learning-rate sweeps run afterwards to test whether the primary result was an
  artefact of the recipe; they are secondary analyses, not the headline.
- **Truncation.** 80 of 600 abstracts (13.3%) exceed BiomedBERT's 512-token
  window. `bert/truncated_fever_position_audit.py` checks whether the relevant
  text fell outside the window.
- **The transformer arm ran on borrowed hardware.** No local GPU was available,
  so CNN folds ran on CPU and transformer folds on a separate CUDA machine.
  Both arms share the same fold assignment file, so the comparison holds, but
  the two arms were not run in one environment.
- **Phase 1 and Phase 2 use overlapping papers.** The 600 annotated papers are
  drawn from the Phase 1 corpus, so the two phases are not independent samples.

## Environment

Phase 1 and the CNN arm: R 4.5.1, Keras 2.16.1, TensorFlow 2.20.0, CPU.
Transformer arm: `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`,
transformers 4.57.6, torch 2.12.1+cu126, datasets 5.0.0, CUDA.
Exact settings and seeds are in `phase2_gold_vs_regex/output/*_run_metadata.json`.

## Licence

Code is MIT. The manual annotations and derived result files are CC BY 4.0.
Article text and full-text XML are not included and remain with their
publishers.

Supervised by Prof. Dr. Klaus Jung, Institute for Animal Genomics, TiHo
Hannover. Second examiner PD Dr. Verena Jung-Schroers. Thanks to Dr. Michael
Selle and Whitney Tam for discussion during the work.
