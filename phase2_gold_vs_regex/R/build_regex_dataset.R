# Builds the regex-labels counterpart to CoV_Fever_GoldenLabels.csv: the exact
# same 600 papers (same pmids, same abstracts), but with Fever_MainText_Regex
# (from CoV_Fever_TrainingData_v4.csv) as the training label instead of the
# manually annotated Fever_MainText_Gold. v4 has no abstract text column, so
# the text always comes from the golden file -- v4 only supplies the regex
# label, joined by pmid.
#
# Verified once already (see plan) that golden's own Fever_MainText_Regex
# column already matches v4's Fever_MainText byte-for-byte for all 600 rows --
# this script re-derives it from v4 directly (rather than just renaming
# golden's existing column) and asserts that match, so a future change to
# either source file can't silently drift the two apart.

library(readr)
library(dplyr)
library(here)

golden <- read_csv(here::here("data", "CoV_Fever_GoldenLabels.csv"), col_types = cols(.default = "c")) %>%
  mutate(pmid = as.character(pmid))

v4 <- read_csv(here::here("data", "CoV_Fever_TrainingData_v4.csv"), col_types = cols(.default = "c")) %>%
  mutate(pmid = as.character(pmid))

stopifnot(
  !anyDuplicated(golden$pmid),
  !anyDuplicated(v4$pmid),
  nrow(golden) == 600
)

missing_from_v4 <- setdiff(golden$pmid, v4$pmid)
if (length(missing_from_v4) > 0) {
  stop(length(missing_from_v4), " golden pmids not found in CoV_Fever_TrainingData_v4.csv: ",
       paste(head(missing_from_v4, 10), collapse = ", "))
}

regex_labels <- golden %>%
  select(pmid, pmcid, virus, year, title, abstract, error_type, round) %>%
  left_join(v4 %>% select(pmid, Fever_MainText_Regex = Fever_MainText), by = "pmid")

stopifnot(
  nrow(regex_labels) == nrow(golden),
  !anyNA(regex_labels$Fever_MainText_Regex),
  !anyDuplicated(regex_labels$pmid)
)

# Cross-check against golden's own (pre-existing) Fever_MainText_Regex column --
# these two independently-joined values must agree for every row.
cross_check <- golden %>%
  select(pmid, Fever_MainText_Regex_golden = Fever_MainText_Regex) %>%
  left_join(regex_labels %>% select(pmid, Fever_MainText_Regex), by = "pmid")

mismatches <- cross_check %>% filter(Fever_MainText_Regex_golden != Fever_MainText_Regex)
if (nrow(mismatches) > 0) {
  stop(nrow(mismatches), " pmids where golden's stored Fever_MainText_Regex disagrees ",
       "with v4's current Fever_MainText -- investigate before proceeding: ",
       paste(head(mismatches$pmid, 10), collapse = ", "))
}

regex_labels <- regex_labels %>%
  mutate(Fever_MainText_Regex = as.integer(Fever_MainText_Regex)) %>%
  select(pmid, pmcid, virus, year, title, abstract, Fever_MainText_Regex, error_type, round)

out_path <- here::here("data", "CoV_Fever_RegexLabels_600.csv")
write_csv(regex_labels, out_path)

cat("Wrote", nrow(regex_labels), "rows to", out_path, "\n")
cat("Label balance -> YES(1):", sum(regex_labels$Fever_MainText_Regex == 1),
    " NO(0):", sum(regex_labels$Fever_MainText_Regex == 0), "\n")
cat("Cross-check against golden's own Fever_MainText_Regex column: 0 mismatches (verified above)\n")
