"""Describes the new URLs and the corrected Kaggle file (addresses only; no URL is opened).

Usage: python new_url_statistics.py malicious_phish.csv new_urls.csv
Writes new_url_statistics.json: for each group, the number of URLs and registered domains, the share of URLs on the
ten most frequent domains, without a path ("no_path"), with a final "/" ("final_slash") and on a domain that also
occurs in the Kaggle file ("domain_in_kaggle").
"""
import json, os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from keras_experiments import registered_domain
from label_correction import corrected

PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
raw = corrected(pd.read_csv(sys.argv[1])).drop_duplicates("url")
new = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
year = new.first_seen.str[:4].map({"2026": "phishing_2026"}).fillna("phishing_2024_2025")
sets = {"kaggle": (raw.url.astype(str), raw.type), "new": (new.url, year.where(new.source == "openphish", "benign_" + new.source))}
out, known = {}, set()
for name, (url, group) in sets.items():
    a = url.str.replace(PREFIX, "", regex=True)
    t = pd.DataFrame(dict(group=group, domain=a.map(registered_domain), final_slash=a.str.endswith("/"),
                          no_path=~a.str.rstrip("/").str.contains(r"[/?#]")))
    if name == "kaggle":
        known = set(t.domain)
    for g, z in t.groupby("group"):
        n = z.domain.value_counts()
        out[f"{name}_{g}"] = dict(urls=len(z), domains=len(n), top10=float(n[:10].sum() / len(z)),
                                  no_path=float(z.no_path.mean()), final_slash=float(z.final_slash.mean()),
                                  **({"domain_in_kaggle": float(z.domain.isin(known).mean())} if name == "new" else {}))
json.dump(out, open("new_url_statistics.json", "w"), indent=1)
for k, v in out.items():
    print(k, v)
