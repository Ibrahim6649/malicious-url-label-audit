"""Audit of the Kaggle malicious URLs dataset before and after label correction.

Usage:  python dataset_audit.py malicious_phish.csv
Writes audit_corrected.json. Needs no external data.
"""
import json, os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from keras_experiments import registered_domain
from label_correction import FIRST, SECOND, corrected

PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
WORDS = r"(?i)paypal|login|signin|verify|webscr|ebayisapi|account|secure|update|banking"
raw = pd.read_csv(sys.argv[1])
raw["fixed"] = corrected(raw).type
raw["part"] = np.select([raw.index < FIRST, raw.index < SECOND], ["rest", "block1"], "block2")
raw["address"] = raw.url.str.replace(PREFIX, "", regex=True)
r = {"raw": {"original": raw.type.value_counts().to_dict(), "corrected": raw.fixed.value_counts().to_dict()},
     "changed_rows": int((raw.type != raw.fixed).sum()),
     "parts": pd.crosstab(raw.part, raw.type).to_dict("index"),
     "keyword_share": raw.url.str.contains(WORDS).groupby(raw.part).mean().to_dict(),
     "keyword_share_rest_by_class": raw[raw.part == "rest"].url.str.contains(WORDS).groupby(raw.type).mean().to_dict()}

n = raw.groupby("url").type.nunique()
d = raw[~raw.url.isin(n[n > 1].index)].drop_duplicates("url").reset_index(drop=True)
d["domain"] = d.address.map(registered_domain)
r["clean"] = {"rows": len(d), "original": d.type.value_counts().to_dict(), "corrected": d.fixed.value_counts().to_dict(),
              "transition": pd.crosstab(d.type, d.fixed).to_dict("index"), "changed": int((d.type != d.fixed).sum())}

# addresses (URLs without scheme and "www.") that carry more than one label
r["conflicts"] = {}
for col in ("type", "fixed"):
    m = d.groupby("address")[col].nunique()
    c = d[d.address.isin(m[m > 1].index)]
    r["conflicts"][col] = {"addresses": int((m > 1).sum()), "rows": len(c),
                           "addresses_with_a_row_in_blocks": int(c[c.part != "rest"].address.nunique())}
m = raw.groupby("url")
r["exact_url_conflicts"] = {c: int((m[c].nunique() > 1).sum()) for c in ("type", "fixed")}
r["repeated_addresses"] = int(len(d) - d.address.nunique())

# model trained only on the rows outside the two blocks
rest = d[d.part == "rest"]
vec = TfidfVectorizer(max_features=10000, analyzer="char", ngram_range=(3, 5), dtype=np.float32)
clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4, random_state=42).fit(vec.fit_transform(rest.address), rest.type)
r["outside_model"] = {}
seen, seen_dom = set(rest.address), set(rest.domain)
for part in ("block1", "block2"):
    for name, x in (("all", d[d.part == part]), ("new_domain", d[(d.part == part) & ~d.domain.isin(seen_dom)])):
        x = x[~x.address.isin(seen)]
        p = clf.predict(vec.transform(x.address))
        r["outside_model"][f"{part}_{name}"] = {"n": len(x), "predicted": {k: float(v) for k, v in pd.Series(p).value_counts(normalize=True).items()},
            "agree_original": float((p == x.type).mean()), "agree_corrected": float((p == x.fixed).mean())}

http = d.url.str.match(r"(?i)\s*https?://"); www = d.url.str.match(r"(?i)\s*(https?://)?www\.")
https = d.url.str.match(r"(?i)\s*https://")
x = np.c_[http, www, https].astype(int)
r["prefix"], r["prefix_only"], r["domains"], r["shared_domain"] = {}, {}, {}, []
for col in ("type", "fixed"):
    r["prefix"][col] = {t: {"http": float(http[d[col] == t].mean()), "www": float(www[d[col] == t].mean())} for t in sorted(d[col].unique())}
    r["domains"][col] = {t: {"urls": len(g), "domains": int(g.domain.nunique()), "top1": float(g.domain.value_counts(normalize=True).iloc[0]),
                             "top10": float(g.domain.value_counts(normalize=True).head(10).sum()), "top": g.domain.value_counts().head(3).to_dict()} for t, g in d.groupby(col)}
    q = []
    for seed in range(42, 47):
        tr, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=seed)
        t = d[col].values[te]
        p = DecisionTreeClassifier(random_state=0).fit(x[tr], d[col].values[tr]).predict(x[te])
        q.append([accuracy_score(t, p), f1_score(t, p, average="macro"), matthews_corrcoef(t, p), (t == "benign").mean()])
        if col == "type":
            r["shared_domain"].append(float(d.domain.iloc[te].isin(set(d.domain.iloc[tr])).mean()))
    r["prefix_only"][col] = dict(zip(["acc", "macro_f1", "mcc", "majority"], np.mean(q, 0).tolist()))
r["domains_total"] = int(d.domain.nunique())
r["multi_label_domains"] = {c: int((d.groupby("domain")[c].nunique() > 1).sum()) for c in ("type", "fixed")}
json.dump(r, open("audit_corrected.json", "w"), indent=1, default=int)
print(json.dumps(r, indent=1, default=int))
