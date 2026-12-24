"""Correct the inverted PhishStorm labels in the Kaggle malicious URLs dataset.

The last 96,005 rows of malicious_phish.csv are the PhishStorm data. Rows 555186-603181 are its
phishing URLs, mostly labelled "benign" in the Kaggle file; rows 603182-651190 are its legitimate
URLs, all labelled "phishing". The inversion was reported by Lamichhane et al.
(doi: 10.5281/zenodo.23184584). Row numbers start at 0 and refer to the 651,191-row file.

Usage:  python label_correction.py malicious_phish.csv malicious_phish_corrected.csv
"""
FIRST, SECOND, END = 555186, 603182, 651191


def corrected(raw):
    """Return a copy of the dataset with corrected labels."""
    assert len(raw) == END, "unexpected file version"
    d = raw.copy()
    assert set(d.type.iloc[SECOND:]) == {"phishing"}, "unexpected row order"
    d.loc[FIRST:SECOND - 1, "type"] = "phishing"
    d.loc[SECOND:, "type"] = "benign"
    return d


if __name__ == "__main__":
    import sys
    import pandas as pd
    raw = pd.read_csv(sys.argv[1])
    fixed = corrected(raw)
    fixed.to_csv(sys.argv[2], index=False)
    print(f"{(raw.type != fixed.type).sum():,} of {len(raw):,} labels changed")
