# Identifying reported symptoms of viral infection in scientific literature

Can a machine-learning model read a paper's **abstract** and tell you whether
fever is reported in its **full text** — and is that better than simply
searching the full text for the word "fever"?

For a whole document, no: the keyword rule wins. This repository holds the
pipeline, the evaluation that establishes that, and the cross-virus experiments
that show where a trained model does earn its place.

MSc thesis, *Development of a Machine Learning Pipeline for Identifying
Potential Disease Symptoms of Virus Infections from Scientific Literature*.
Institute of Animal Genomics, University of Veterinary Medicine Hannover
(TiHo), 2026. R and Python.

---

## Why this is harder than it looks

During an outbreak, symptom information appears first in free-text literature,
in volumes beyond manual curation. The usual shortcut is keyword matching,
which cannot tell a symptom that is *mentioned* from one that is *reported as a
finding in this study's patients*. A paper may name fever in its exclusion
criteria, while citing someone else's cohort, or while stating that fever was
**absent**. A model trained on keyword-derived labels inherits every one of
those errors.

The task also cannot be solved by reading abstracts alone. In **405 of 1,591
papers — one in four** — fever appears only in the full text and never in the
abstract. There is no word to match, so the model has to infer it from context.

Two kinds of label run through this work, and the distinction is the heart of it:

| | Question asked | How produced |
|:---|:---|:---|
| **Presence-based** | Does the word *fever* appear in the full text? | Regular expression, 1,591 papers |
| **Relevance-based** | Is fever a real finding in this study? | Read by hand, 600 papers |

## Four questions

**RQ1 — Can fever in the full text be predicted from the abstract alone?**
1,591 SARS-CoV-2 papers retrieved from PubMed by MeSH and symptom terms, labelled
by regular expression on the full text. Three architectures compared under
matched 5-fold cross-validation with a leakage-safe per-fold tokeniser, then the
winner tuned over a 16-point grid.

**RQ2 — Does it transfer to other coronaviruses?**
The frozen model applied to MERS-CoV and HCoV-HKU1 papers it had never seen,
then compared against a model trained on several coronaviruses and tested on the
identical held-out papers.

**RQ3 — Are cheap regex labels as good as hand-read ones?**
600 papers read and annotated by hand. A CNN and BiomedBERT each trained on the
manual labels and on the keyword labels — four conditions — inside one nested
cross-validation scaffold where selection and scoring always use the manual
labels, whatever the model was trained on. This separates label quality from
model capacity.

**RQ4 — Does a larger pretrained model help?**
Same 2 × 2 design: the lightweight CNN against domain-pretrained BiomedBERT.

---

## Results

### RQ1 — yes, well enough to screen the literature

| | Manually annotated corpus | Auto-labelled PMC corpus |
|:---|---:|---:|
| Papers | 1,010 | 1,591 |
| Positive rate | 76.4% | 62.0% |
| Best architecture | Conv1D | Conv1D |
| Cross-validated F1 | 0.9074 ± 0.0152 | 0.8153 ± 0.0169 |
| Selected threshold | 0.44 | 0.39 |
| Held-out F1 | 0.8940 | **0.8345** |
| Held-out AUC | 0.9059 | **0.8533** |

On the 317 held-out papers: precision 0.79, recall 0.88, specificity 0.62. The
model finds nearly nine in ten fever papers but correctly rejects only six in
ten of the rest. Good for screening a literature, not for a final decision.

Conv1D beat global average pooling by 0.0043 F1 and BiLSTM by 0.0156 on the PMC
corpus — both smaller than the fold-to-fold standard deviation, so the
architecture was chosen on cost and stability, not on a real difference. The
16-point grid spanned 0.8924 to 0.9118, another narrow band. A sequence length
of 400 tokens covers 93.3% of abstracts without truncation.

### RQ3 and RQ4 — nothing beat the keyword rule

![Study design: 600 papers, two label sources, two models, one shared evaluation](figures/phase2_study_design.png)


| Condition | Precision | Recall | Specificity | Pooled F1 |
|:---|---:|---:|---:|---:|
| CNN, manual labels | 0.762 | 0.940 | 0.407 | **0.842** |
| CNN, keyword labels | 0.751 | 0.955 | 0.362 | 0.841 |
| BiomedBERT, manual labels | 0.764 | 0.903 | 0.437 | 0.827 |
| BiomedBERT, keyword labels | 0.735 | 0.963 | 0.302 | 0.834 |
| *Keyword rule, untrained* | 0.789 | 0.940 | 0.493 | *0.858* |
| *Majority class* | 0.668 | 1.000 | 0.000 | *0.801* |

![Pooled F1 of the four trained conditions against the untrained keyword rule](figures/phase2_f1_vs_baseline.png)

![Pre-specified contrasts in pooled F1 with 95% bootstrap confidence intervals](phase2_gold_vs_regex/output/Visualizations/figure_prespecified_contrasts_forest.png)

Every interval crosses zero.

All five pre-specified contrasts had bootstrap confidence intervals spanning
zero, and none survived Holm correction. Best minus worst is 0.014. Neither
architecture nor label source nor their interaction made a detectable
difference, so the answer to RQ4 is no — a small CNN matched a domain-pretrained
transformer.

**Read that table with the last row in mind.** Predicting "fever" for every
paper scores 0.801, because two thirds of the corpus is positive. An F1 of 0.84
is therefore a smaller achievement than it appears, and this prevalence
dependence is the main reason the four conditions are so hard to separate.

**But the labels did change something.** Look at the specificity column rather
than F1. Trained on hand-read labels, BiomedBERT rejected 44% of non-fever
papers instead of 30%; the CNN went from 36% to 41%. Both became more cautious,
and both lost a little recall doing it. The two effects cancel in F1. So the
manual labels changed *how the models behave*, not *how well they score* — which
matters, because for screening work a user cares about the false-alarm rate, not
about F1.

### RQ2 — breadth of training data is what helps

![Zero-shot versus joint training on the same 154 held-out target-virus papers](phase1_abstract_classifier/output/visualizations/figure_zero_shot_vs_joint_comparison.png)

Applied cold to two unseen coronaviruses the model collapsed to F1 0.511: recall
stayed at 0.958 but specificity fell to 0.189, meaning it called almost
everything positive. Training on several coronaviruses and testing on the *same*
papers raised F1 to 0.632 and specificity to 0.698, costing 19 points of recall.

Of everything tried, broadening the training data is the only change that moved
performance. Extra model capacity did not, and cleaner labels did not.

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
step. Optional; it raises the rate limit from 3 to 10 requests/second.

### Phase 1 — RQ1 and RQ2

```r
source("R/fetch_label_sars.R")                  # PubMed + PMC retrieval, keyword labelling
source("R/text_preprocessing_corrected.R")      # cleaning; tokenisation deferred to each fold
source("R/experiments/architecture_comparison.R")
source("R/experiments/hyperparameter_search.R")
source("R/model_train_evaluate_corrected.R")    # final model, threshold scan, held-out scoring
source("R/cross_virus/fetch_pmc_papers.R")      # MERS-CoV and HCoV-HKU1
source("R/cross_virus/evaluate_cross_virus_final.R")
source("R/cross_virus/train_combined_final.R")
```

`docs/automated_lit_retrieval_walkthrough.Rmd` and
`docs/model_pipeline_walkthrough.Rmd` narrate retrieval and modelling step by step.

### Phase 2 — RQ3 and RQ4

```r
source("R/rehydrate_abstracts.R")       # re-downloads abstract text — run this first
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

Every figure here was produced by the scripts in each phase's `R/figures/`
folder, and the outputs they wrote are committed beside them under
`output/visualizations/`. Each script names its input file in its header, so any
figure traces back to the result table it came from and is regenerated by
sourcing that one script.

| Figure | Phase | Shows |
|:---|:---|:---|
| `figure3_abstract_maintext_cooccurrence` | 1 | Where fever appears: abstract, full text, both or neither |
| `figure_first_fever_section_405` | 1 | Which section first mentions fever, in the 405 abstract-hidden papers |
| `figure_section_fever_prevalence_density` | 1 | Section-level fever prevalence, abstract-visible vs abstract-hidden |
| `figure4_sequence_coverage` | 1 | Abstract coverage against candidate sequence lengths |
| `figure5_hyperparameter_search` | 1 | The 16-point grid |
| `figure_training_curves_epoch_selection` | 1 | Training and validation trajectories during epoch selection |
| `figure6_threshold_scan` | 1 | F1, precision and recall across the out-of-fold threshold scan |
| `figure_confusion_matrices` | 1 | Held-out confusion matrices, both corpora |
| `figure_umap_embedding_space` | 1 | UMAP projection of the two learned embedding spaces |
| `figure_zero_shot_vs_joint_comparison` | 1 | RQ2: zero-shot vs joint training, matched papers |
| `figure_gold_composition_by_abstract_regex_group` | 1 | Gold-label composition across the abstract × regex groups |
| `figure_publication_year_distribution` | 2 | Publication years of the 600 annotated papers |
| `figure_abstract_length_distribution` | 2 | Abstract lengths in tokens |
| `figure_abstract_length_and_truncation` | 2 | Which abstracts exceed BiomedBERT's 512-token window |
| `figure_prespecified_contrasts_forest` | 2 | RQ3 and RQ4: the five contrasts with bootstrap intervals |

One figure is not from those scripts: `figures/phase2_f1_vs_baseline.png`
compares the four trained conditions against the untrained keyword rule, a
comparison no thesis figure made. It is rebuilt by
`python3 figures/make_readme_figures.py`, which recomputes every bar from the
committed per-paper predictions.

---

## A note on the data

The annotations, labels, fold assignments and result files here are original
work and are included in full.

**The abstract text is not.** Those abstracts belong to their publishers, so
`data/CoV_Fever_GoldenLabels_notext.csv` ships the PubMed IDs, both labels and
the disagreement codes, and `R/rehydrate_abstracts.R` re-downloads the text in
about a minute. PubMed records are revised over time, so small differences from
the original run are expected. Full-text articles and cached PMC XML are not
here for the same reason.

`data/fever_nested_cv_assignment.csv` fixes fold membership, so a rerun
reproduces the published splits rather than redrawing them.

### The 600 annotated papers

Gold: 401 positive, 199 negative. Keyword rule: 478 positive, 122 negative. They
agree on 475 papers and **disagree on 21%** — 101 where the rule over-calls fever
and 24 where it misses. Where it over-called, the reason was recorded: 49
incidental mentions, 26 contradictions, 14 explicit negations, and 105 papers
whose full text simply did not report fever as a finding. Papers span 2020–2026.

---

## Limitations

- **One annotator.** All 600 gold labels are mine, so there is no
  inter-annotator agreement statistic and the label noise is unquantified. This
  is the largest single weakness in the Phase 2 design.
- **F1 depends on prevalence.** At 67% positives, the majority-class baseline
  already reaches 0.801. Scores here are not comparable to F1 figures from
  datasets with a different balance.
- **One seed per condition** in the primary run, so between-run variation was
  not measured. `R/run_cnn_cv_seedcheck.R` and `bert/run_bert_cv_optimization.py`
  are exploratory multi-seed and learning-rate sweeps run afterwards to test
  whether the primary result was an artefact of the recipe; they are secondary.
- **Narrow scope.** One symptom, one virus family, 600 hand-labelled papers.
- **A null result is not proof of absence.** With 480 training papers per fold
  and 125 disagreement cases, a large effect of label quality can be ruled out,
  a small one cannot. The confidence intervals are the honest summary.
- **Truncation.** 80 of 600 abstracts (13.3%) exceed BiomedBERT's 512-token
  window; `bert/truncated_fever_position_audit.py` checks whether the relevant
  text fell outside it.
- **Two machines.** No local GPU was available, so CNN folds ran on CPU and
  transformer folds on a separate CUDA machine. Both arms share the same fold
  assignment file, so the comparison holds, but they were not run in one
  environment.

## Where this would go next

A second annotator, to measure how reliable the gold labels are.
Prevalence-independent metrics, so results compare across datasets. Several
seeds per fold, to show stability. More symptoms and more virus families. And
beyond document classification, a model that reads each individual fever
mention rather than the whole abstract, which is the level at which a real
finding can be told from a negation.

## Environment

Phase 1 and the CNN arm: R 4.5.1, Keras 2.16.1, TensorFlow 2.20.0, CPU.
Transformer arm: `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`,
transformers 4.57.6, torch 2.12.1+cu126, datasets 5.0.0, CUDA. Exact settings
and seeds are in `phase2_gold_vs_regex/output/*_run_metadata.json`.

## Licence

Code is MIT. The manual annotations and derived result files are CC BY 4.0.
Article text and full-text XML are not included and remain with their publishers.

First examiner Prof. Dr. rer. nat. Klaus Jung, Institute for Animal Genomics.
Second examiner PD Dr. Verena Jung-Schroers, Department of Fish Diseases and
Fish Farming. Both University of Veterinary Medicine Hannover, Foundation.
Thanks to Dr. Michael Selle and Whitney Tam for discussion during the work.
