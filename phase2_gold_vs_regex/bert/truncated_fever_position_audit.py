# Truncated-abstract fever-position audit
#
# The BiomedBERT tokeniser truncates each abstract to 512 tokens ([CLS] + up
# to 510 content tokens + [SEP]; content token index >= 511 in the full,
# untruncated encoding is discarded). abstract_length_audit.csv records only
# whether an abstract was truncated at all, not whether the literal fever/
# fevers occurrences it contains survive that cut. This script locates every
# such occurrence at the token level and classifies each of the 80 truncated
# abstracts into one of four mutually exclusive groups.
#
# Input:
#   data/CoV_Fever_GoldenLabels.csv   (full original abstracts)
#   output/abstract_length_audit.csv  (identifies the 80 truncated papers)
#   output/bert_oof_predictions.csv   (secondary misclassification check)
# Output:
#   output/truncated_fever_position_audit.csv
#
# Run: py -3 bert/truncated_fever_position_audit.py   (from the project root)

import csv
import re
from collections import Counter
from transformers import AutoTokenizer

GOLDEN = "data/CoV_Fever_GoldenLabels.csv"
AUDIT = "output/abstract_length_audit.csv"
OOF = "output/bert_oof_predictions.csv"
OUT_CSV = "output/truncated_fever_position_audit.csv"

CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
MAX_LEN = 512
# Empirically confirmed against this tokenizer: in the full (untruncated)
# encoding, index 0 is [CLS], indices 1..510 are the 510 retained content
# tokens, and any content token at index >= 511 is truncated away.
LAST_RETAINED_INDEX = MAX_LEN - 2  # 510

FEVER_RE = re.compile(r"\bfevers?\b", re.IGNORECASE)


def main():
    print("Loading tokenizer:", CHECKPOINT)
    tok = AutoTokenizer.from_pretrained(CHECKPOINT)

    abstracts = {}
    with open(GOLDEN, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            abstracts[row["pmid"].strip()] = row["abstract"] or ""

    truncated_pmids = []
    audit_len = {}
    with open(AUDIT, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pmid = row["pmid"].strip()
            audit_len[pmid] = row["token_length"]
            if row["truncated"].strip().lower() == "true":
                truncated_pmids.append(pmid)
    print("Truncated papers in audit:", len(truncated_pmids))

    results = []
    n_with_fever = 0
    n_without_fever = 0

    for pmid in truncated_pmids:
        text = abstracts.get(pmid, "")
        matches = list(FEVER_RE.finditer(text))

        if not matches:
            n_without_fever += 1
            results.append({
                "pmid": pmid, "token_length": audit_len.get(pmid, ""),
                "n_fever_mentions": 0, "n_retained": 0, "n_truncated": 0,
                "category": "No fever mention"
            })
            continue

        n_with_fever += 1
        enc = tok(text, add_special_tokens=True, return_offsets_mapping=True, truncation=False)
        offsets = enc["offset_mapping"]

        n_retained = 0
        n_trunc = 0
        for m in matches:
            start = m.start()
            tok_idx = None
            for i, (s, e) in enumerate(offsets):
                if s == e == 0:
                    continue  # special token ([CLS]/[SEP])
                if s <= start < e:
                    tok_idx = i
                    break
            if tok_idx is None:
                candidates = [i for i, (s, e) in enumerate(offsets) if not (s == e == 0) and s >= start]
                tok_idx = candidates[0] if candidates else len(offsets) - 1

            if tok_idx <= LAST_RETAINED_INDEX:
                n_retained += 1
            else:
                n_trunc += 1

        if n_retained > 0 and n_trunc == 0:
            category = "Retained only"
        elif n_retained == 0 and n_trunc > 0:
            category = "Truncated only"
        else:
            category = "Retained + truncated"

        results.append({
            "pmid": pmid, "token_length": audit_len.get(pmid, ""),
            "n_fever_mentions": len(matches), "n_retained": n_retained, "n_truncated": n_trunc,
            "category": category
        })

    print("With fever/fevers mention:", n_with_fever)
    print("Without fever/fevers mention:", n_without_fever)
    cat_counts = Counter(r["category"] for r in results)
    print("Category counts:", dict(cat_counts))

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "pmid", "token_length", "n_fever_mentions", "n_retained", "n_truncated", "category"
        ])
        writer.writeheader()
        writer.writerows(results)
    print("Wrote:", OUT_CSV)

    # Secondary analysis: outcomes among "Truncated only" papers, both label
    # conditions. Do NOT read this as "truncation caused these errors" --
    # only that these errors occurred in papers where a fever mention was
    # excluded from BERT's input; the counterfactual is unknown.
    truncated_only_pmids = {r["pmid"] for r in results if r["category"] == "Truncated only"}

    with open(OOF, encoding="utf-8-sig", newline="") as f:
        oof_rows = list(csv.DictReader(f))

    print("\nSecondary check -- outcomes for the", len(truncated_only_pmids),
          "'Truncated only' paper(s):")
    for condition in ["gold", "regex"]:
        sub = [r for r in oof_rows
               if r["pmid"].strip() in truncated_only_pmids
               and r["label_condition"].strip().lower() == condition]
        n_mis = sum(1 for r in sub if r["pred_label"].strip() != r["gold_label"].strip())
        print(f"  BERT x {condition}: {n_mis} of {len(sub)} misclassified")


if __name__ == "__main__":
    main()
