"""Tests models trained on the Kaggle dataset (original and corrected labels) on new URLs.

Usage: python new_url_test.py malicious_phish.csv new_urls.csv <word|char> <seed> [mlp]
Models are trained on the training part of the "No prefix" setting, exactly as in corrected_experiments.py.
Without "mlp": LogReg, NaiveBayes and (word only) LightGBM. With "mlp": the neural network.
Writes n_<features>_<seed>[_mlp].json: for each group of new URLs, the share classified as phishing ("phishing"),
as any malicious class ("malicious") and the latter with every registered domain weighted equally
("malicious_by_domain"); and the area under the ROC curve for phishing from 2026 against benign URLs ("auc").
"""
import json, os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import keras_experiments as k
from label_correction import corrected

PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
path, new, feats, seed, mlp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), "mlp" in sys.argv
out = f"n_{feats}_{seed}{'_mlp' if mlp else ''}.json"
if os.path.exists(out):
    sys.exit()
start = time.time()
raw = pd.read_csv(path)
raw["fixed"] = corrected(raw).type
n = raw.groupby("url").type.nunique()
d = raw[~raw.url.isin(n[n > 1].index)].drop_duplicates("url").reset_index(drop=True)
code = {name: i for i, name in enumerate(k.LABELS)}
Y = {"original": d.type.map(code).values, "corrected": d.fixed.map(code).values}
text = d.url.str.replace(PREFIX, "", regex=True)
tv, te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=seed)
tr, va = train_test_split(tv, test_size=0.2, random_state=seed)
w = pd.read_csv(new, dtype=str, keep_default_na=False)
bare = w.url.str.replace(PREFIX, "", regex=True)
dom = bare.map(k.registered_domain)
groups = {"phishing_2026": (w.source == "openphish") & (w.first_seen >= "2026"),
          "phishing_2024_2025": (w.source == "openphish") & (w.first_seen < "2026"),
          "benign_pages": w.source == "pages", "benign_sites": w.source == "sites"}
groups = {g: np.flatnonzero(m) for g, m in groups.items()}
kw = dict(analyzer="char", ngram_range=(3, 5), dtype=np.float32) if feats == "char" else {}
vec = TfidfVectorizer(max_features=10000, **kw)
x_tr, x_new = vec.fit_transform(text.iloc[tr]), vec.transform(bare)
del vec, raw, d
record = {g: len(i) for g, i in groups.items()}
B, P = code["benign"], code["phishing"]


def done(name, prob):
    pred = prob.argmax(1)
    bad = pd.Series((pred != B).astype(float))
    r = {g: dict(phishing=float((pred[i] == P).mean()), malicious=float(bad.iloc[i].mean()),
                 malicious_by_domain=float(bad.iloc[i].groupby(dom.iloc[i].values).mean().mean()))
         for g, i in groups.items()}
    ph = groups["phishing_2026"]
    for g in ("benign_pages", "benign_sites"):
        i = np.r_[ph, groups[g]]
        r[g]["auc"] = float(roc_auc_score(np.r_[np.ones(len(ph)), np.zeros(len(groups[g]))], 1 - prob[i, B]))
    record[name] = r
    print(out, name, {g: round(100 * r[g]["malicious"], 1) for g in groups},
          round(r["benign_pages"]["auc"], 3), round(r["benign_sites"]["auc"], 3), f"{time.time() - start:.0f}s", flush=True)


for lab, y in Y.items():
    if not mlp:
        done(f"LogReg_{lab}", SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4, random_state=seed)
             .fit(x_tr, y[tr]).predict_proba(x_new))
        done(f"NaiveBayes_{lab}", MultinomialNB().fit(x_tr, y[tr]).predict_proba(x_new))
        if feats == "word":
            import lightgbm as lgb
            done(f"LightGBM_{lab}", lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=63,
                 random_state=seed, n_jobs=1, verbose=-1).fit(x_tr.astype(np.float32), y[tr])
                 .predict_proba(x_new.astype(np.float32)))
    else:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        inputs = k.Input(shape=(x_tr.shape[1],), sparse=True)
        h = k.Dropout(0.5)(k.Dense(64, activation="relu")(inputs))
        h = k.Dropout(0.5)(k.Dense(32, activation="relu")(h))
        h = k.Dense(16, activation="relu")(h)
        model = k.Model(inputs, k.Dense(4, activation="softmax")(h))
        model.compile(optimizer=k.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(x_tr, y[tr], epochs=int(os.environ.get("EPOCHS", 10)), batch_size=k.BATCH, verbose=0)
        done(f"MLP_{lab}", model.predict(x_new, batch_size=1024, verbose=0))
with open(out, "w") as f:
    json.dump(record, f)
