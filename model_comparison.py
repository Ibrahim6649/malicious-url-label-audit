"""HP-CNN compared with further deep learning models, with an ablation of its domain weighting and a second phishing source.

Usage: python model_comparison.py malicious_phish.csv new_urls.csv second_source.csv <model> <bare|hosts> <kaggle|recent> <seed>
Models: mlp = TF-IDF and multilayer perceptron as in new_url_test.py; hp = HP-CNN; hpu = HP-CNN without domain weighting; cnn; logreg; lstm = convolution and bidirectional LSTM;
        trans = character-level transformer (two layers, four heads). lstm and trans read the first 160 characters;
        urlnet = URLNet (Le et al., 2018), full version with character and word branches and the published layer sizes.
Data, inputs and held-out URLs are those of proposed_model.py. second_source.csv (column "url") contains phishing URLs of
the Phishing.Database project whose addresses are not in the Kaggle file or new_urls.csv; they are used only for testing.
Writes c_<model>_<input>_<data>_<seed>.json, and .npz with the malicious score of every held-out URL.
"""
import collections, fcntl, json, os, re, sys, time, warnings, zlib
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
elif model_name == "mlp":
    import tensorflow as tf
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    tf.keras.utils.set_random_seed(seed)
    with open("features.lock", "w") as lock:  # one process at a time: this step needs much memory
        fcntl.flock(lock, fcntl.LOCK_EX)
        total = collections.Counter()  # same terms as TfidfVectorizer(max_features=10000), counted in parts to save memory
        for part in range(0, len(x_tr), 60000):
            c = CountVectorizer(analyzer="char", ngram_range=(3, 5))
            m = np.asarray(c.fit_transform(x_tr.iloc[part:part + 60000]).sum(axis=0)).ravel()
            total.update(dict(zip(c.get_feature_names_out().tolist(), m.tolist())))
        terms = np.array(sorted(total), dtype=object)
        top = (-np.array([total[t] for t in terms])).argsort()[:10000]
        vec = TfidfVectorizer(vocabulary=sorted(terms[top]), analyzer="char", ngram_range=(3, 5), dtype=np.float32)
        del total, terms, c, m
        x = vec.fit_transform(x_tr)
    inputs = k.Input(shape=(x.shape[1],), sparse=True)
    h = k.Dropout(0.5)(k.Dense(64, activation="relu")(inputs))
    h = k.Dropout(0.5)(k.Dense(32, activation="relu")(h))
    net = k.Model(inputs, k.Dense(4, activation="softmax")(k.Dense(16, activation="relu")(h)))
    net.compile(optimizer=k.Adam(0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    record["parameters"] = net.count_params()
    log = tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: print(e + 1, f"{l['accuracy']:.4f} {time.time() - start:.0f}s", flush=True))
    net.fit(x, y_tr, epochs=int(os.environ.get("EPOCHS", 10)), batch_size=k.BATCH, verbose=0, callbacks=[log])
    prob = lambda s: net.predict(vec.transform(s), batch_size=1024, verbose=0)
elif model_name == "urlnet":
    # Published settings: 200 characters, 200 words of up to 20 characters, embeddings of 32 values, 256 filters each of
    # widths 3-6 per branch, dense layers 512 (per branch), 512, 256, 128. Special characters are words; words seen once
    # in training are unknown (id 1). Batches are
    # random; to save time, each is divided by length into four parts that are cut to their longest URL, and the gradients
    # are added before the update, which gives the same step as the complete batch.
    import tensorflow as tf
    from tensorflow.keras import layers as L
    tf.keras.utils.set_random_seed(seed)
    token = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9]")
    size = collections.Counter()
    for u in x_tr:
        size.update(token.findall(u[:2000])[:200])
    known = {q: j + 2 for j, q in enumerate(q for q, c in size.items() if c > 1)}
    del size

    def codes(a):
        a = a.view(np.uint8).reshape(len(a), -1)
        return np.where(a == 0, 0, np.where((a >= 32) & (a < 127), a - 31, 96)).astype(np.uint8)

    def encode(s):
        table, flat, count = {}, [], np.zeros(len(s), np.int32)
        for j, u in enumerate(s):
            t = [table.setdefault(q, len(table)) for q in token.findall(u[:2000])[:200]]
            flat.append(np.array(t, np.int32))
            count[j] = len(t)
        words = list(table)
        return dict(char=np.concatenate([codes(np.array([u[:200].encode("ascii", "replace") for u in s.iloc[j:j + 50000]], "S200")) for j in range(0, len(s), 50000)]),
                    length=np.array([min(len(u), 200) for u in s], np.int32), flat=np.concatenate(flat), count=count,
                    first=np.r_[0, np.cumsum(count)[:-1]], letters=codes(np.array([q[:20].encode("ascii", "replace") for q in words], "S20")),
                    word=np.array([known.get(q, 1) for q in words], np.int32))

    def batch(e, j):
        a, b = max(8, e["length"][j].max()), max(8, e["count"][j].max())
        pos = np.arange(b)[None] < e["count"][j][:, None]
        t = np.zeros(pos.shape, np.int32)
        t[pos] = np.concatenate([e["flat"][e["first"][i]:e["first"][i] + e["count"][i]] for i in j])
        return e["char"][j, :a].astype(np.int32), np.where(pos, e["word"][t], 0).astype(np.int32), (e["letters"][t] * pos[..., None]).astype(np.int32)

    masked = lambda q: tf.cast(q > 0, tf.float32)[..., None]
    i = [L.Input((None,), dtype="int32"), L.Input((None,), dtype="int32"), L.Input((None, 20), dtype="int32")]
    letters = L.Lambda(lambda q: tf.reduce_sum(q[0] * masked(q[1]), axis=2), output_shape=(None, 32))([L.Embedding(97, 32)(i[2]), i[2]])
    sides = []
    for e in (L.Embedding(97, 32)(i[0]), L.Add()([L.Embedding(len(known) + 2, 32)(i[1]), letters])):
        h = L.Concatenate()([L.GlobalMaxPooling1D()(L.Conv1D(256, v, activation="relu")(e)) for v in (3, 4, 5, 6)])
        sides.append(L.Dense(512, activation="relu")(L.Dropout(0.5)(h)))
    h = L.Concatenate()(sides)
    for v in (512, 256, 128):
        h = L.Dense(v, activation="relu")(h)
    net = tf.keras.Model(i, L.Dense(4, activation="softmax")(h))
    opt, loss = tf.keras.optimizers.Adam(0.001), tf.keras.losses.SparseCategoricalCrossentropy()
    record["parameters"] = net.count_params()
    shape = [tf.TensorSpec((None, None), tf.int32), tf.TensorSpec((None, None), tf.int32), tf.TensorSpec((None, None, 20), tf.int32)]

    total = [tf.Variable(tf.zeros_like(v), trainable=False) for v in net.trainable_variables]

    @tf.function(input_signature=shape + [tf.TensorSpec((None,), tf.int32), tf.TensorSpec((), tf.float32)])
    def part(c, q, m, t, share):
        with tf.GradientTape() as g:
            o = net([c, q, m], training=True)
            v = share * loss(t, o)
        for a, b in zip(total, g.gradient(v, net.trainable_variables)):
            a.scatter_add(b) if isinstance(b, tf.IndexedSlices) else a.assign_add(b)
        return tf.reduce_sum(tf.cast(tf.argmax(o, 1, tf.int32) == t, tf.int32))

    @tf.function
    def update():
        opt.apply_gradients(zip([tf.convert_to_tensor(a) for a in total], net.trainable_variables))
        for a in total:
            a.assign(tf.zeros_like(a))

    forward = tf.function(lambda c, q, m: net([c, q, m], training=False), input_signature=shape)
    def prob(s):
        s, r = pd.Series(np.asarray(s)), []
        for p in range(0, len(s), 100000):
            e = encode(s.iloc[p:p + 100000])
            order, q = np.argsort(e["length"], kind="stable"), np.zeros((len(e["length"]), 4), np.float32)
            for j in range(0, len(order), 1024):
                q[order[j:j + 1024]] = forward(*batch(e, order[j:j + 1024])).numpy()
            r.append(q)
        return np.concatenate(r)

    e, rng, limit = encode(x_tr), np.random.default_rng(seed), int(os.environ.get("STEPS", 0))
    for epoch in range(int(os.environ.get("EPOCHS", 5))):
        order, right = rng.permutation(len(y_tr)), 0
        jobs = [order[j:j + 256] for j in range(0, len(order), 256)]
        for n_step, j in enumerate(jobs[:limit or None]):
            for q in np.array_split(j[np.argsort(e["length"][j], kind="stable")], 4):
                right += int(part(*batch(e, q), y_tr[q].astype(np.int32), len(q) / len(j)))
            update()
            if limit and n_step % 50 == 0:
                print(n_step, len(jobs), record["parameters"], f"{time.time() - start:.0f}s", flush=True)
        print(epoch + 1, f"{right / len(order):.4f} {time.time() - start:.0f}s", flush=True)
        if os.environ.get("VAL"):
            print("test sample", (prob(url.iloc[te[:30000]]).argmax(1) == y[te[:30000]]).mean(), flush=True)
    del e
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
