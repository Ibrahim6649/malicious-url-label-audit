"""Repeated tests on the label-corrected dataset.

Usage:  python corrected_experiments.py malicious_phish.csv <mode> <word|char> <seed> [linear|original]
mode: dedup | stripped | domain, as in repeated_experiments.py. URLs, splits and seeds are the same
as there; only the labels differ. With "linear", only LogReg and the label tests are run.
Writes k_<mode>_<features>_<seed>.json with, for each model, metrics against the corrected labels.
With "original", an MLP is trained on the original labels and tested against both label sets.
LogReg_original_labels: trained on the original labels, tested against original and corrected ones.
flip (dedup only): share of test URLs flagged as malicious when only their prefix is changed.
"""
import fcntl, json, multiprocessing, os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
import keras_experiments as k
from label_correction import corrected

EPOCHS = int(os.environ.get("EPOCHS", 10))
PREFIX = r"(?i)^\s*(https?://)?(www\.)?"
path, mode, feats, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
linear, original = "linear" in sys.argv, "original" in sys.argv
out = f"k_{mode}_{feats}_{seed}{'_linear' if linear else '_original' if original else ''}.json"
if os.path.exists(out):
    sys.exit()
start = time.time()
tf.keras.utils.set_random_seed(seed)
raw = pd.read_csv(path)
raw["fixed"] = corrected(raw).type
n = raw.groupby("url").type.nunique()  # the same cleaning as before, based on the original labels
d = raw[~raw.url.isin(n[n > 1].index)].drop_duplicates("url").reset_index(drop=True)
code = {name: i for i, name in enumerate(k.LABELS)}
y_old, y = d.type.map(code).values, d.fixed.map(code).values
text = d.url if mode == "dedup" else d.url.str.replace(PREFIX, "", regex=True)
idx = np.arange(len(d))
if mode == "domain":
    g = text.map(k.registered_domain).values
    tv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(idx, y, g))
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tv, y[tv], g[tv]))
    tr, va = tv[a], tv[b]
else:
    tv, te = train_test_split(idx, test_size=0.2, random_state=seed)
    tr, va = train_test_split(tv, test_size=0.2, random_state=seed)


def features(q):
    """Runs in a separate process so that the memory used by the vectorizer is released."""
    kw = dict(analyzer="char", ngram_range=(3, 5), dtype=np.float32) if feats == "char" else {}
    vec = TfidfVectorizer(max_features=10000, **kw)
    x = [vec.fit_transform(text.iloc[tr]), vec.transform(text.iloc[va]), vec.transform(text.iloc[te])]
    if mode == "dedup":
        bare = text.iloc[te].str.replace(PREFIX, "", regex=True)
        x += [vec.transform("http://" + bare), vec.transform(bare)]
    for m in x:
        q.put((m.data, m.indices, m.indptr, m.shape))


with open("features.lock", "w") as lock:  # one vectorizer at a time
    fcntl.flock(lock, fcntl.LOCK_EX)
    ctx = multiprocessing.get_context("fork")
    q = ctx.Queue(1)
    child = ctx.Process(target=features, args=(q,))
    child.start()
    x = []
    for _ in range(5 if mode == "dedup" else 3):
        *parts, shape = q.get(timeout=3600)
        x.append(csr_matrix(tuple(parts), shape=shape))
    child.join()
x_tr, x_va, x_te = x[:3]
if mode == "dedup":
    with_http, without = x[3:]
record = dict(mode=mode, features=feats, seed=seed, epochs=EPOCHS, train=len(tr), val=len(va), test=len(te))


def done(name, predict, labels=y):
    p = predict(x_te)
    record[name] = m = k.metrics(labels[te], p)
    if mode == "dedup":
        ben, q1, q0 = code["benign"], predict(with_http), predict(without)
        m["flip"] = {lab: [float((q[y[te] == i] != ben).mean()) for q in (q1, q0)] for lab, i in code.items()}
        m["flip"]["changed"] = float((q1 != q0).mean())
    print(out, name, f"acc {m['acc']:.4f} mcc {m['mcc']:.4f} phr {m['recall']['phishing']:.4f} "
          f"{time.time() - start:.0f}s", flush=True)
    return p


def logreg(labels):
    return SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4, random_state=seed).fit(x_tr, labels[tr]).predict


if not original:
    done("LogReg", logreg(y))
if linear or (feats == "char" and not original):
    p = done("LogReg_original_labels", logreg(y_old), y_old)
    record["LogReg_original_labels"]["against_corrected"] = k.metrics(y[te], p)
if not linear and not original:
    done("NaiveBayes", MultinomialNB().fit(x_tr, y[tr]).predict)
    if feats == "word":
        import lightgbm as lgb
        g = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=63, random_state=seed,
                               n_jobs=1, verbose=-1).fit(x_tr.astype(np.float32), y[tr])
        done("LightGBM", lambda v: g.predict(v.astype(np.float32)))
if not linear:
    del raw, d
    y_fit = y_old if original else y
    inputs = k.Input(shape=(x_tr.shape[1],), sparse=True)
    h = k.Dropout(0.5)(k.Dense(64, activation="relu")(inputs))
    h = k.Dropout(0.5)(k.Dense(32, activation="relu")(h))
    h = k.Dense(16, activation="relu")(h)
    model = k.Model(inputs, k.Dense(4, activation="softmax")(h))
    model.compile(optimizer=k.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_tr, y_fit[tr], validation_data=(x_va, y_fit[va]), epochs=EPOCHS, batch_size=k.BATCH, verbose=0,
              callbacks=[k.Log()])
    predict = lambda v: model.predict(v, batch_size=1024, verbose=0).argmax(1)
    p = done("MLP_original_labels" if original else "MLP", predict, y_fit)
    if original:
        record["MLP_original_labels"]["against_corrected"] = k.metrics(y[te], p)
with open(out, "w") as f:
    json.dump(record, f)
