# Build a clean, numeric-labeled CSV from the raw annotation log —
# the same shape as the older CNN training CSVs (data/CoV_Fever_TrainingData_v4.csv):
# one row per paper, label as 0/1, ready to feed straight into a model.
#
# Re-run this any time after annotating more papers (round 2, round 3, ...) —
# it always rebuilds from the CURRENT state of output/fever_annotations.xlsx,
# so it never goes stale or needs a "round N" name.

library(readxl)
library(readr)
library(dplyr)
library(here)

annotations <- read_excel(here::here("output", "fever_annotations.xlsx"))
v4 <- read_csv(here::here("data", "CoV_Fever_TrainingData_v4.csv"), col_types = cols(.default = "c"))

golden <- annotations %>%
  mutate(pmid = as.character(pmid)) %>%
  left_join(
    v4 %>% select(pmid, pmcid, virus, year, Fever_MainText_Regex = Fever_MainText),
    by = "pmid"
  ) %>%
  mutate(
    Fever_MainText_Gold = ifelse(annotation_label == "YES", 1L, 0L),
    round = 1L
  ) %>%
  select(pmid, pmcid, virus, year, title, abstract,
         Fever_MainText_Regex, Fever_MainText_Gold, error_type, round)

out_path <- here::here("data", "CoV_Fever_GoldenLabels.csv")
write_csv(golden, out_path)

cat("Wrote", nrow(golden), "rows to", out_path, "\n")
cat("Label balance -> YES(1):", sum(golden$Fever_MainText_Gold == 1),
    " NO(0):", sum(golden$Fever_MainText_Gold == 0), "\n")

agreement <- golden %>% filter(Fever_MainText_Regex %in% c("0", "1"))
cat("Regex vs gold agreement:",
    sum(as.integer(agreement$Fever_MainText_Regex) == agreement$Fever_MainText_Gold),
    "/", nrow(agreement), "\n")
