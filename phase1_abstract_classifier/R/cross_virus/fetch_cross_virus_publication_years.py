# Backfill publication year for the cross-virus corpus.
#
# R/cross_virus/fetch_pmc_papers.R does not record publication year -- it
# only saves pmcid, abstract, full_text_chars, Fever_MainText, virus (see
# that script's Section 2 parse_pmc_paper() return value). This script
# looks up the year for each frozen PMCID via NCBI's esummary API instead
# of refetching anything, so it does not change any existing analysis.
#
# Input:  output/cross_virus/cross_virus_transfer_split.csv (the frozen
#         778-paper PMCID list: 395 MERS-CoV + 383 HCoV-HKU1)
# Output: output/cross_virus/cross_virus_pmc_years.csv
#
# Run: py -3 R/cross_virus/fetch_cross_virus_publication_years.py
#      (from the Tokenizer project root)

import csv
import json
import re
import time
import urllib.request
import urllib.parse

SRC = "output/cross_virus/cross_virus_transfer_split.csv"
OUT = "output/cross_virus/cross_virus_pmc_years.csv"
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
BATCH = 150


def main():
    with open(SRC, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    pmcids = sorted({r["pmcid"].strip() for r in rows})
    print("Unique PMCIDs:", len(pmcids))

    year_lookup = {}
    failed = []

    for i in range(0, len(pmcids), BATCH):
        batch = pmcids[i:i + BATCH]
        params = {"db": "pmc", "id": ",".join(batch), "retmode": "json"}
        url = BASE + "?" + urllib.parse.urlencode(params)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    data = json.load(resp)
                break
            except Exception as e:
                print("retry", attempt, e)
                time.sleep(2)
        else:
            failed.extend(batch)
            continue

        result = data.get("result", {})
        for uid in result.get("uids", []):
            rec = result.get(uid, {})
            pubdate = rec.get("pubdate", "") or rec.get("epubdate", "") or rec.get("sortdate", "")
            m = re.match(r"(\d{4})", pubdate.strip())
            year_lookup[uid] = m.group(1) if m else ""

        print(f"Batch {i // BATCH + 1}: {len(batch)} requested, "
              f"{len(result.get('uids', []))} returned")
        time.sleep(0.4)

    missing = [p for p in pmcids if p not in year_lookup or not year_lookup[p]]
    print("Resolved years:", sum(1 for v in year_lookup.values() if v))
    print("Missing/unresolved:", len(missing), missing[:10])

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pmcid", "year"])
        for p in pmcids:
            writer.writerow([p, year_lookup.get(p, "")])
    print("Wrote:", OUT)


if __name__ == "__main__":
    main()
