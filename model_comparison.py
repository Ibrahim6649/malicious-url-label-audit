"""HP-CNN compared with further deep learning models, with an ablation of its domain weighting and a second phishing source.

Usage: python model_comparison.py malicious_phish.csv new_urls.csv second_source.csv <model> <bare|hosts> <kaggle|recent> <seed>
Models: hp = HP-CNN; hpu = HP-CNN without domain weighting; cnn; logreg; lstm = convolution and bidirectional LSTM;
        trans = character-level transformer (two layers, four heads). lstm and trans read the first 160 characters.
Data, inputs and held-out URLs are those of proposed_model.py. second_source.csv (column "url") contains phishing URLs of
the Phishing.Database project whose addresses are not in the Kaggle file or new_urls.csv; they are used only for testing.
Writes c_<model>_<input>_<data>_<seed>.json, and .npz with the malicious score of every held-out URL.
"""
import json, os, sys, time, warnings, zlib
warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import keras_experiments as k
from label_correction import corrected

PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
path, new, second, model_name, form, data, seed = *sys.argv[1:7], int(sys.argv[7])
split, out = "random", f"c_{model_name}_{form}_{data}_{seed}.json"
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
y = d.fixed.map(code).values


def clean(s):
    s = s.astype(str).str.replace(PREFIX, "", regex=True)
    return s.str.replace(r"/$", "", regex=True) if form == "hosts" else s


url, idx = clean(d.url), np.arange(len(d))
if split == "domain":
    g = d.url.astype(str).str.replace(PREFIX, "", regex=True).map(k.registered_domain).values
    tv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(idx, y, g))
    a, _ = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tv, y[tv], g[tv]))
    tr = tv[a]
else:
    tv, te = train_test_split(idx, test_size=0.2, random_state=seed)
    tr, _ = train_test_split(tv, test_size=0.2, random_state=seed)
w = pd.concat([pd.read_csv(new, dtype=str, keep_default_na=False),
               pd.read_csv(second, dtype=str, keep_default_na=False).assign(source="second", first_seen="")], ignore_index=True)
w["text"] = clean(w.url)
w["dom"] = w.url.str.replace(PREFIX, "", regex=True).map(k.registered_domain)
half = w.dom.map(lambda s: zlib.crc32(s.encode()) % 2 == 0)  # fixed halves by registered domain
phish = w.source == "openphish"
early = phish & (w.first_seen < "2026")
dev = pd.concat([w[early].groupby("dom").head(5), w[w.source.isin(["pages", "sites"]) & half]])
held = {"phishing_2026": phish & ~early, "phishing_2026_new_domains": phish & ~early & ~w.dom.isin(set(w.dom[early])),
        "phishing_second": w.source == "second", "phishing_second_new_domains": (w.source == "second") & ~w.dom.isin(set(w.dom[phish])),
        "benign_pages": (w.source == "pages") & ~half, "benign_sites": (w.source == "sites") & ~half}
held = {g: np.flatnonzero(m) for g, m in held.items()}
x_tr, y_tr = url.iloc[tr].reset_index(drop=True), y[tr]
if data == "recent":
    x_tr = pd.concat([x_tr, dev.text], ignore_index=True)
    y_tr = np.r_[y_tr, np.where(dev.source == "openphish", P, B)]
if form == "hosts":
    h = pd.DataFrame(dict(host=x_tr.str.split(r"[/?#]", n=1, regex=True).str[0].values, y=y_tr))
    m = h.groupby("host").y.agg(["min", "max"])
    m = m[(m["min"] == m["max"]) & m["min"].isin([B, P])]
    m = m[~m.index.isin(set(x_tr))]
    x_tr = pd.concat([x_tr, pd.Series(m.index)], ignore_index=True)
    y_tr = np.r_[y_tr, m["min"].values]
record = dict(model=model_name, split=split, input=form, data=data, seed=seed, train=len(x_tr), development=len(dev),
              held_out={g: len(i) for g, i in held.items()})

if model_name == "logreg":
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    vec = TfidfVectorizer(max_features=10000, analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4, random_state=seed).fit(vec.fit_transform(x_tr), y_tr)
    prob = lambda s: clf.predict_proba(vec.transform(s))
else:
    import tensorflow as tf
    from tensorflow.keras import layers as L
    tf.keras.utils.set_random_seed(seed)

    def chars(s, width):  # printable ASCII characters 1-95, all others 96, padding 0
        a = np.array([u[:width].encode("ascii", "replace") for u in s], dtype=f"S{width}")
        a = a.view(np.uint8).reshape(-1, width)
        return np.where(a == 0, 0, np.where((a >= 32) & (a < 127), a - 31, 96)).astype(np.uint8)

    def convolve(e):
        return [L.GlobalMaxPooling1D()(L.Conv1D(64, v, activation="relu")(e)) for v in (3, 4, 5, 6)]
    weight = None
    if model_name in ("hp", "hpu"):
        def encode(s):
            q = s.str.extract(r"(?s)^([^/?#]*)(.*)$", expand=True).fillna("")
            return [chars(q[0].str[-60:], 60), chars(q[1], 100)]
        i = [L.Input(shape=(60,), dtype="uint8"), L.Input(shape=(100,), dtype="uint8")]
        h = L.Concatenate()(convolve(L.Embedding(97, 16)(i[0])) + convolve(L.Embedding(97, 16)(i[1])))
        if model_name == "hp":
            c = pd.DataFrame(dict(dom=x_tr.map(k.registered_domain).values, y=y_tr))
            weight = 1 / np.sqrt(c.groupby(["dom", "y"]).y.transform("size").values)
            weight = weight / pd.Series(weight).groupby(y_tr).transform("mean").values  # class totals stay unchanged
    elif model_name == "lstm":
        encode = lambda s: chars(s, 160)
        i = L.Input(shape=(160,), dtype="uint8")
        h = L.MaxPooling1D(4)(L.Conv1D(64, 5, padding="same", activation="relu")(L.Embedding(97, 16)(i)))
        h = L.Bidirectional(L.LSTM(64))(h)
    elif model_name == "trans":
        encode = lambda s: chars(s, 160)
        i = L.Input(shape=(160,), dtype="uint8")
        h = L.Conv1D(64, 4, strides=4)(L.Embedding(97, 16)(i))  # 40 tokens of four characters
        h = h + L.Embedding(40, 64)(tf.range(40))
        for _ in range(2):
            z = L.LayerNormalization()(h)
            h = L.Add()([h, L.MultiHeadAttention(4, 16)(z, z)])
            z = L.LayerNormalization()(h)
            h = L.Add()([h, L.Dense(64)(L.Dense(128, activation="gelu")(z))])
        h = L.GlobalAveragePooling1D()(L.LayerNormalization()(h))
    else:
        encode = lambda s: chars(s, 100)
        i = L.Input(shape=(100,), dtype="uint8")
        h = L.Concatenate()(convolve(L.Embedding(97, 16)(i)))
    h = L.Dropout(0.5)(h)
    h = L.Dropout(0.5)(L.Dense(64, activation="relu")(h))
    net = tf.keras.Model(i, L.Dense(4, activation="softmax")(h))
    net.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy", weighted_metrics=["accuracy"])
    record["parameters"] = net.count_params()
    log = tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: print(e + 1, f"{l['accuracy']:.4f} {time.time() - start:.0f}s", flush=True))
    net.fit(encode(x_tr), y_tr, sample_weight=weight, epochs=int(os.environ.get("EPOCHS", 5)), batch_size=256, verbose=0, callbacks=[log])
    prob = lambda s: net.predict(encode(s), batch_size=2048, verbose=0)

record["test"] = k.metrics(y[te], prob(url.iloc[te]).argmax(1))
t0 = time.time()
prob(url.iloc[te[:20000]])
record["ms_per_url"] = (time.time() - t0) / 20
ben = np.r_[held["benign_pages"], held["benign_sites"]]
for name, s in (("new", w.text), ("new_no_slash", w.text.str.replace(r"/$", "", regex=True))):
    if name == "new_no_slash" and form == "hosts":
        record[name] = record["new"]
        break
    keep = np.unique(np.concatenate(list(held.values())))
    q = np.full((len(w), 4), np.nan, np.float32)
    q[keep] = prob(s.iloc[keep])
    bad, r = 1 - q[:, B], {}
    for g, i in held.items():
        f = pd.Series((q[i].argmax(1) != B).astype(float))
        r[g] = dict(malicious=float(f.mean()), malicious_by_domain=float(f.groupby(w.dom.iloc[i].values).mean().mean()))
    if name == "new":
        np.savez_compressed(out[:-5], index=keep, score=bad[keep].astype(np.float32), flagged=q[keep].argmax(1) != B)
    limit = np.quantile(bad[ben], 0.95)  # threshold at which 5% of the held-out benign URLs are flagged
    for g in ("phishing_2026", "phishing_2026_new_domains", "phishing_second", "phishing_second_new_domains"):
        i = held[g]
        r[g]["at_5_percent"] = float((bad[i] > limit).mean())
        for b, j in (("pages", held["benign_pages"]), ("sites", held["benign_sites"]), ("benign", ben)):
            r[g][f"auc_{b}"] = float(roc_auc_score(np.r_[np.ones(len(i)), np.zeros(len(j))], np.r_[bad[i], bad[j]]))
    record[name] = r
record["seconds"] = time.time() - start
if os.environ.get("EPOCHS"):
    print(json.dumps(record["new"], indent=0))
    sys.exit()
with open(out, "w") as f:
    json.dump(record, f)
print(out, f"acc {record['test']['acc']:.4f}", {g: round(100 * v["malicious"], 1) for g, v in record["new"].items()},
      "auc", round(record["new"]["phishing_2026"]["auc_benign"], 3), "at5", round(record["new"]["phishing_2026"]["at_5_percent"], 3),
      "second", {q: round(v, 3) for q, v in record["new"]["phishing_second"].items() if q in ("malicious", "at_5_percent", "auc_benign")},
      f"{record['seconds']:.0f}s", flush=True)
