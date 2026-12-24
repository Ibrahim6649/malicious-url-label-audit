"""Builds second_source.csv for model_comparison.py. No URL is opened; the list is read as text only.

Usage: python build_second_source.py malicious_phish.csv new_urls.csv <phishing-links-ACTIVE1.txt> <out.csv>
Every address (URL without scheme, "www" and final "/") is kept once; addresses in the Kaggle file or new_urls.csv are removed.
"""
import sys
import pandas as pd
P = r"(?i)^\s*(https?://)?(www\.)?"
kaggle, new, links, out = sys.argv[1:5]


def address(s):
    return s.astype(str).str.replace(P, "", regex=True).str.rstrip("/")


a = pd.Series([line.strip() for line in open(links, encoding="utf-8", errors="replace")])
a = a[a.str.startswith("http")]
a = a[~address(a).duplicated()]
known = set(address(pd.read_csv(kaggle).url)) | set(address(pd.read_csv(new, dtype=str, keep_default_na=False).url))
a = a[~address(a).isin(known)]
a.to_csv(out, index=False, header=["url"])
print(len(a), "URLs")
