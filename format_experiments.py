"""Character-level CNN and format-robust pipelines on the Kaggle dataset and on new URLs.

Usage: python format_experiments.py malicious_phish.csv new_urls.csv <logreg|cnn> <random|domain> <pipeline> <seed> [original]
Cleaning, splits and seeds are those of corrected_experiments.py ("random" gives the same split as dedup and stripped).
Pipelines (applied to training and test URLs alike unless stated):
  raw        URLs as recorded
  bare       scheme and "www" removed (the "No prefix" setting)
  uniform    bare, and one final "/" removed
  hosts      uniform; training data also contain the host name alone, for benign and phishing hosts
             whose training URLs all have that label
  augment    raw; every training URL is rewritten at random with one of six prefixes and with or without a final "/"
With "original", the original labels are used for training. Writes f_<model>_<split>_<pipeline>_<seed>[_original].json:
test metrics against the corrected (and original) labels; "forms": results when 40,000 test URLs are rewritten in
12 forms (6 prefixes, with and without a final "/"); "new"/"new_no_slash": shares of new URLs flagged as malicious.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import keras_experiments as k
from label_correction import corrected

PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
FORMS = ["", "www.", "http://", "http://www.", "https://", "https://www."]
path, new, model_name, split, pipe, seed = *sys.argv[1:6], int(sys.argv[6])
original = "original" in sys.argv
out = f"f_{model_name}_{split}_{pipe}_{seed}{'_original' if original else ''}.json"
if os.path.exists(out):
    sys.exit()
start = time.time()
raw = pd.read_csv(path)
raw["fixed"] = corrected(raw).type
n = raw.groupby("url").type.nunique()
d = raw[~raw.url.isin(n[n > 1].index)].drop_duplicates("url").reset_index(drop=True)
del raw
code = {name: i for i, name in enumerate(k.LABELS)}
B, P = code["benign"], code["phishing"]
y_old, y = d.type.map(code).values, d.fixed.map(code).values
url, idx = d.url.astype(str), np.arange(len(d))
if split == "domain":
    g = url.str.replace(PREFIX, "", regex=True).map(k.registered_domain).values
    tv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(idx, y, g))
    a, _ = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tv, y[tv], g[tv]))
    tr = tv[a]
else:
    tv, te = train_test_split(idx, test_size=0.2, random_state=seed)
    tr, _ = train_test_split(tv, test_size=0.2, random_state=seed)
y_fit = (y_old if original else y)[tr]


def bare(s):
    return s.str.replace(PREFIX, "", regex=True)


def cut(s):
    return s.str.replace(r"/$", "", regex=True)


def add(s):
    """Adds a final "/" where it does not change the meaning: no query, fragment or file name at the end."""
    s = cut(s)
    ok = ~s.str.contains(r"[?#]") & ~s.str.contains(r"/[^/]*\.[^/]*$")
    return s.where(~ok, s + "/")


def prepare(s):
    return s if pipe in ("raw", "augment") else bare(s) if pipe == "bare" else cut(bare(s))


x_tr = prepare(url.iloc[tr])
if pipe == "augment":
    rng = np.random.default_rng(seed)
    b = bare(url.iloc[tr])
    b = pd.Series(np.where(rng.random(len(b)) < 0.5, cut(b), add(b)), index=b.index)
    x_tr = pd.Series(np.array(FORMS, dtype=object)[rng.integers(0, 6, len(b))], index=b.index) + b
if pipe == "hosts":
    h = pd.DataFrame(dict(host=x_tr.str.split(r"[/?#]", n=1, regex=True).str[0].values, y=y_fit))
    m = h.groupby("host").y.agg(["min", "max"])
    m = m[(m["min"] == m["max"]) & m["min"].isin([B, P])]
    m = m[~m.index.isin(set(x_tr))]
    x_tr = pd.concat([x_tr, pd.Series(m.index)], ignore_index=True)
    y_fit = np.r_[y_fit, m["min"].values]
record = dict(model=model_name, split=split, pipeline=pipe, seed=seed, train=len(x_tr), test=len(te))

if model_name == "logreg":
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    vec = TfidfVectorizer(max_features=10000, analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4, random_state=seed).fit(vec.fit_transform(x_tr), y_fit)
    prob = lambda s: clf.predict_proba(vec.transform(s))
else:
    import tensorflow as tf
    from tensorflow.keras import layers as L
    tf.keras.utils.set_random_seed(seed)
    WIDTH = 100

    def encode(s):  # printable ASCII characters 1-95, all others 96, padding 0
        a = np.array([u[:WIDTH].encode("ascii", "replace") for u in s], dtype=f"S{WIDTH}")
        a = a.view(np.uint8).reshape(-1, WIDTH)
        return np.where(a == 0, 0, np.where((a >= 32) & (a < 127), a - 31, 96)).astype(np.uint8)
    i = L.Input(shape=(WIDTH,), dtype="uint8")
    e = L.Embedding(97, 16)(i)
    h = L.Concatenate()([L.GlobalMaxPooling1D()(L.Conv1D(64, w, activation="relu")(e)) for w in (3, 4, 5, 6)])
    h = L.Dropout(0.5)(h)
    h = L.Dropout(0.5)(L.Dense(64, activation="relu")(h))
    net = tf.keras.Model(i, L.Dense(4, activation="softmax")(h))
    net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    record["parameters"] = net.count_params()
    log = tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: print(e + 1, f"{l['accuracy']:.4f} {time.time() - start:.0f}s", flush=True))
    net.fit(encode(x_tr), y_fit, epochs=int(os.environ.get("EPOCHS", 5)), batch_size=256, verbose=0, callbacks=[log])
    prob = lambda s: net.predict(encode(s), batch_size=2048, verbose=0)

test = url.iloc[te]
pred = prob(prepare(test)).argmax(1)
record["corrected_labels"] = k.metrics(y[te], pred)
record["original_labels"] = k.metrics(y_old[te], pred)
print(out, f"acc {record['corrected_labels']['acc']:.4f} phr {record['corrected_labels']['recall']['phishing']:.4f} {time.time() - start:.0f}s", flush=True)
part = np.sort(np.random.default_rng(seed).choice(len(te), 40000, replace=False))  # sample for the 12 forms
b, preds = bare(test.iloc[part]), {}
for prefix in FORMS:
    for slash, f in (("", cut), ("/", add)):
        s = prepare(prefix + f(b))
        key = pd.util.hash_pandas_object(s, index=False).sum()  # identical inputs are classified once
        if key not in preds:
            preds[key] = prob(s).argmax(1)
        preds[prefix, slash] = preds[key]
A = np.stack([preds[p, s] for p in FORMS for s in ("", "/")])
yt = y[te][part]
flag = A != B
record["forms"] = dict(
    same_class=float((A == A[0]).all(0).mean()), same_flag=float((flag == flag[0]).all(0).mean()),
    accuracy=[float((q == yt).mean()) for q in A],
    benign_flagged=[float(q[yt == B].mean()) for q in flag],
    malicious_flagged=[float(q[yt != B].mean()) for q in flag])
w = pd.read_csv(new, dtype=str, keep_default_na=False)
dom = bare(w.url).map(k.registered_domain)
groups = {"phishing_2026": (w.source == "openphish") & (w.first_seen >= "2026"),
          "phishing_2024_2025": (w.source == "openphish") & (w.first_seen < "2026"),
          "benign_pages": w.source == "pages", "benign_sites": w.source == "sites"}
groups = {g: np.flatnonzero(m) for g, m in groups.items()}
for name, s in (("new", w.url), ("new_no_slash", cut(w.url))):
    q = prob(prepare(s))
    bad = pd.Series((q.argmax(1) != B).astype(float))
    r = {g: dict(malicious=float(bad.iloc[i].mean()),
                 malicious_by_domain=float(bad.iloc[i].groupby(dom.iloc[i].values).mean().mean())) for g, i in groups.items()}
    ph = groups["phishing_2026"]
    for g in ("benign_pages", "benign_sites"):
        i = np.r_[ph, groups[g]]
        r[g]["auc"] = float(roc_auc_score(np.r_[np.ones(len(ph)), np.zeros(len(groups[g]))], 1 - q[i, B]))
    record[name] = r
record["seconds"] = time.time() - start
with open(out, "w") as f:
    json.dump(record, f)
print(out, {g: round(100 * v["malicious"], 1) for g, v in record["new"].items()}, "no slash",
      {g: round(100 * v["malicious"], 1) for g, v in record["new_no_slash"].items()},
      "same flag", round(record["forms"]["same_flag"], 3), f"{record['seconds']:.0f}s", flush=True)
