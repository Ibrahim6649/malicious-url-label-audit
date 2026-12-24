"""Repeated-seed experiments with additional baselines.

Usage:  python repeated_experiments.py malicious_phish.csv <mode> <word|char|char-mlp> <seed> [<seed> ...]
        mode: dedup | stripped | domain   (see keras_experiments.py, which must be in the same folder)
Each seed changes both the data split and the model initialisation.
word = word-level TF-IDF (as before): LogReg, NaiveBayes, LightGBM and the MLP.
char = character 3-5-gram TF-IDF: LogReg and NaiveBayes. char-mlp = the MLP on the same features.
All feature sets are limited to 10,000 features.
Writes <mode>_<features>_<seed>.json and skips runs that already exist.
"""
import json, os, sys, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import tensorflow as tf
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
import keras_experiments as k

EPOCHS = int(os.environ.get("EPOCHS", 10))


def word_vectorizer(**kw):
    return TfidfVectorizer(**kw)


def char_vectorizer(**kw):
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32, **kw)


def run(data, mode, feats, seed):
    out = f"{mode}_{feats}_{seed}.json"
    if os.path.exists(out):
        return
    start = time.time()
    k.SEED = seed
    k.TfidfVectorizer = char_vectorizer if feats != "word" else word_vectorizer
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    (x_tr, x_va, x_te), (y_tr, y_va, y_te), total = k.prepare(data, mode)
    record = dict(mode=mode, features=feats, seed=seed, epochs=EPOCHS, train=len(y_tr),
                  val=len(y_va), test=len(y_te))

    def done(name, pred):
        record[name] = k.metrics(y_te, pred)
        print(out, name, f"acc {record[name]['acc']:.4f} mcc {record[name]['mcc']:.4f} "
              f"{time.time() - start:.0f}s", flush=True)

    if feats != "char-mlp":
        done("LogReg", SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=15, tol=1e-4,
                                     random_state=seed).fit(x_tr, y_tr).predict(x_te))
        done("NaiveBayes", MultinomialNB().fit(x_tr, y_tr).predict(x_te))
    if feats == "word":  # too slow and memory-hungry on character features
        gbm = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=63,
                                 random_state=seed, n_jobs=1, verbose=-1)
        done("LightGBM", gbm.fit(x_tr.astype(np.float32), y_tr).predict(x_te.astype(np.float32)))

    if feats != "char":
        inputs = k.Input(shape=(x_tr.shape[1],), sparse=True)
        h = k.Dropout(0.5)(k.Dense(64, activation="relu")(inputs))
        h = k.Dropout(0.5)(k.Dense(32, activation="relu")(h))
        h = k.Dense(16, activation="relu")(h)
        model = k.Model(inputs, k.Dense(4, activation="softmax")(h))
        model.compile(optimizer=k.Adam(0.001), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        # SciPy matrices are passed directly to Keras, which converts one batch at a time (saves memory)
        model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=EPOCHS,
                  batch_size=k.BATCH, verbose=0, callbacks=[k.Log()])
        done("MLP", model.predict(x_te, batch_size=1024, verbose=0).argmax(1))
    with open(out, "w") as f:
        json.dump(record, f)


if __name__ == "__main__":
    frame = pd.read_csv(sys.argv[1])
    for s in sys.argv[4:]:
        run(frame, sys.argv[2], sys.argv[3], int(s))
