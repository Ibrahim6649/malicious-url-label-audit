"""The author's Keras model (model.py) under four evaluation settings.

Usage:  python keras_experiments.py malicious_phish.csv original [dedup stripped domain]
Needs:  tensorflow, numpy, scipy, pandas, scikit-learn
Writes: <setting>.json  (metrics, confusion matrices and per-epoch history)
Env:    EPOCHS (default 50)

Settings
  original  as model.py: duplicates kept, TF-IDF fitted on all URLs
  dedup     duplicates and conflicting labels removed, TF-IDF fitted on training data
  stripped  dedup, plus scheme (http/https) and "www." removed
  domain    stripped, plus each registered domain (approximate) kept in one partition
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, matthews_corrcoef
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

SEED, BATCH = 42, 32
EPOCHS = int(os.environ.get("EPOCHS", 50))
LABELS = ["benign", "defacement", "malware", "phishing"]


def registered_domain(url):
    """Approximate the registered domain from the host name."""
    parts = re.split(r"[/?#:]", url.lower())[0].split(".")
    if len(parts) > 1 and parts[-1].isdigit():  # IP address
        return ".".join(parts)
    k = 3 if len(parts) > 2 and len(parts[-1]) == 2 and len(parts[-2]) <= 3 else 2
    return ".".join(parts[-k:])


def to_sparse(x):
    coo = x.tocoo()
    indices = np.column_stack([coo.row, coo.col]).astype(np.int64)
    tensor = tf.SparseTensor(indices, coo.data.astype(np.float32), coo.shape)
    return tf.sparse.reorder(tensor)


def prepare(data, mode):
    d = data
    if mode != "original":
        n_labels = d.groupby("url").type.nunique()
        d = d[~d.url.isin(n_labels[n_labels > 1].index)]
        d = d.drop_duplicates("url").reset_index(drop=True)
    urls = d.url
    if mode in ("stripped", "domain"):
        urls = urls.str.replace(r"(?i)^\s*(https?://)?(www\.)?", "", regex=True)
    y = d.type.map({name: i for i, name in enumerate(LABELS)}).values
    idx = np.arange(len(d))
    if mode == "domain":
        groups = urls.map(registered_domain).values
        outer = GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
        train_val, test = next(outer.split(idx, y, groups))
        inner = GroupShuffleSplit(1, test_size=0.2, random_state=SEED)
        a, b = next(inner.split(train_val, y[train_val], groups[train_val]))
        train, val = train_val[a], train_val[b]
    else:
        train_val, test = train_test_split(idx, test_size=0.2, random_state=SEED)
        train, val = train_test_split(train_val, test_size=0.2, random_state=SEED)
    vec = TfidfVectorizer(max_features=10000)
    if mode == "original":
        x = vec.fit_transform(urls)
        parts = [x[train], x[val], x[test]]
    else:
        parts = [vec.fit_transform(urls.iloc[train]),
                 vec.transform(urls.iloc[val]), vec.transform(urls.iloc[test])]
    return parts, [y[train], y[val], y[test]], len(d)


def metrics(y_true, pred):
    r = classification_report(y_true, pred, target_names=LABELS, output_dict=True)
    return dict(acc=r["accuracy"], macro_f1=r["macro avg"]["f1-score"],
                mcc=matthews_corrcoef(y_true, pred),
                precision={c: r[c]["precision"] for c in LABELS},
                recall={c: r[c]["recall"] for c in LABELS},
                f1={c: r[c]["f1-score"] for c in LABELS},
                cm=confusion_matrix(y_true, pred).tolist())


class Log(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        print(f"epoch {epoch + 1} {time.time() - self.start:.0f}s "
              f"acc {logs['accuracy']:.4f} val_acc {logs['val_accuracy']:.4f}", flush=True)


def run(data, mode):
    tf.keras.utils.set_random_seed(SEED)
    (x_tr, x_va, x_te), (y_tr, y_va, y_te), total = prepare(data, mode)
    inputs = Input(shape=(x_tr.shape[1],), sparse=True)
    x = Dense(64, activation="relu")(inputs)
    x = Dropout(0.5)(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = Dense(16, activation="relu")(x)
    outputs = Dense(4, activation="softmax")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(0.001), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    test_tensor = to_sparse(x_te)
    history = model.fit(to_sparse(x_tr), y_tr, validation_data=(to_sparse(x_va), y_va),
                        epochs=EPOCHS, batch_size=BATCH, verbose=0, callbacks=[Log()])
    pred = model.predict(test_tensor, batch_size=1024, verbose=0).argmax(1)
    logreg = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4,
                           random_state=SEED).fit(x_tr, y_tr)
    record = dict(mode=mode, epochs=EPOCHS, total=total, train=len(y_tr),
                  val=len(y_va), test=len(y_te), params=model.count_params(),
                  history={k: [float(v) for v in s] for k, s in history.history.items()},
                  MLP=metrics(y_te, pred), LogReg=metrics(y_te, logreg.predict(x_te)))
    with open(f"{mode}.json", "w") as out:
        json.dump(record, out)
    print("done", mode, record["MLP"]["acc"], flush=True)


if __name__ == "__main__":
    frame = pd.read_csv(sys.argv[1])
    for setting in sys.argv[2:] or ["original", "dedup", "stripped", "domain"]:
        run(frame, setting)
