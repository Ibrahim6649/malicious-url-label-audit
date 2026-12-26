"""Check of the 5% threshold: it is set on one half of the held-out benign domains and tested on the other half.

Usage: python threshold_check.py new_urls.csv second_source.csv   (in the folder with the c_*_recent_*.npz files)
"""
import glob, json, sys, zlib
import numpy as np
import pandas as pd
from keras_experiments import registered_domain
w = pd.concat([pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False),
               pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False).assign(source="second", first_seen="")], ignore_index=True)
dom = w.url.str.replace(r"(?i)^\s*(https?://)?(www\.)?", "", regex=True).map(registered_domain)
code = dom.map(lambda s: zlib.crc32(s.encode()))
ben = w.source.isin(["pages", "sites"]) & (code % 2 == 1)  # held-out benign URLs
part = (code // 2) % 2 == 0
sets = {"phishing_2026": (w.source == "openphish") & (w.first_seen >= "2026"), "phishing_second": w.source == "second"}
out = {}
for f in sorted(glob.glob("c_*_recent_*.npz")):
    _, m, form, _, seed = f[:-4].split("_")
    z = np.load(f)
    s = np.full(len(w), np.nan)
    s[z["index"]] = z["score"]
    for a, b in ((part, ~part), (~part, part)):  # both directions, averaged
        limit = np.quantile(s[(ben & a).values], 0.95)
        r = {g: float((s[q.values] > limit).mean()) for g, q in sets.items()}
        r["benign_other_half"] = float((s[(ben & b).values] > limit).mean())
        out.setdefault(f"{m}_{form}", []).append(r)
out = {m: {g: float(np.mean([r[g] for r in v])) for g in v[0]} for m, v in out.items()}
out["benign"] = [int((ben & part).sum()), int((ben & ~part).sum())]
json.dump(out, open("threshold_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
