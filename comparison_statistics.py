"""Paired comparison of HP-CNN with the other models on held-out new URLs.

Usage: python comparison_statistics.py new_urls.csv second_source.csv   (in the folder with the c_*.npz files)
Bootstrap: registered domains, not single URLs, are drawn with replacement (1,000 samples) for phishing and benign URLs,
because many URLs share a domain. In every sample the 5% threshold of each model is set again on the benign URLs.
Differences are averaged over the five seeds. Also: paired t-tests over the seeds with Holm correction.
"""
import glob, json, sys, zlib
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from keras_experiments import registered_domain
PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
SAMPLES, REF = 1000, ("hp", "hosts")
w = pd.concat([pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False),
               pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False).assign(source="second", first_seen="")], ignore_index=True)
dom = w.url.str.replace(PREFIX, "", regex=True).map(registered_domain)
half = dom.map(lambda s: zlib.crc32(s.encode()) % 2 == 0)
sets = {"phishing_2026": (w.source == "openphish") & (w.first_seen >= "2026"), "phishing_second": w.source == "second",
        "benign": w.source.isin(["pages", "sites"]) & ~half}
score, runs = {}, {}
for f in sorted(glob.glob("c_*_recent_*.npz")):
    _, m, form, _, seed = f[:-4].split("_")
    z = np.load(f)
    s = np.full(len(w), np.nan)
    s[z["index"]] = z["score"]
    score[(m, form), int(seed)] = {g: s[q.values] for g, q in sets.items()}
    runs[(m, form), int(seed)] = json.load(open(f[:-4] + ".json"))["new"]
models = sorted({k[0] for k in score} - {REF})
seeds = sorted({k[1] for k in score if all((m, k[1]) in score for m in models + [REF])})
rng = np.random.default_rng(42)
code = {g: pd.factorize(dom[q.values])[0] for g, q in sets.items()}
order = {k: np.argsort(-v["benign"], kind="stable") for k, v in score.items()}


def rate(k, g, wb, wp):  # weighted share of phishing URLs above the threshold that flags 5% of the weighted benign URLs
    o = order[k]
    c = np.cumsum(wb[o])
    limit = score[k]["benign"][o[min(np.searchsorted(c, 0.05 * c[-1]), len(o) - 1)]]
    return 100 * wp[score[k][g] > limit].sum() / wp.sum()


draws = {m: {"phishing_2026": [], "phishing_second": []} for m in models}
for _ in range(SAMPLES):
    x = {g: np.bincount(rng.integers(0, c.max() + 1, c.max() + 1), minlength=c.max() + 1)[c] for g, c in code.items()}
    for g in ("phishing_2026", "phishing_second"):
        r = {m: np.mean([rate((m, s), g, x["benign"], x[g]) for s in seeds]) for m in models + [REF]}
        for m in models:
            draws[m][g].append(r[REF] - r[m])
out = {"seeds": seeds, "samples": SAMPLES, "comparisons": {}}
for g in ("phishing_2026", "phishing_second"):
    for q in ("at_5_percent", "auc_benign"):
        p = {m: float(ttest_rel([runs[REF, s][g][q] for s in seeds], [runs[m, s][g][q] for s in seeds]).pvalue) for m in models}
        last = 0
        for i, m in enumerate(sorted(p, key=p.get)):  # Holm
            last = max(last, min(1, p[m] * (len(p) - i)))
            e = out["comparisons"].setdefault("_".join(m), {}).setdefault(g, {})
            e[q] = dict(difference=float(np.mean([runs[REF, s][g][q] - runs[m, s][g][q] for s in seeds])), p=p[m], p_holm=last,
                        wins=int(sum(runs[REF, s][g][q] > runs[m, s][g][q] for s in seeds)))
            if q == "at_5_percent":
                e[q]["interval"] = [float(v) for v in np.percentile(draws[m][g], [2.5, 97.5])]
out["domains"] = {g: int(c.max() + 1) for g, c in code.items()}
out["urls"] = {g: int(q.sum()) for g, q in sets.items()}
json.dump(out, open("comparison_statistics.json", "w"), indent=1)
print(json.dumps(out, indent=1))
