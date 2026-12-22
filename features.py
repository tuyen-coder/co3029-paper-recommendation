import difflib
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from concepts import concepts

threadpool_limits(2)
tr = pd.read_csv("train.csv")
te = pd.read_csv("Test_fixed.csv")
d = pd.concat([tr, te], ignore_index=True)
t = d.title.map(html.unescape).str.lower()
y = tr.Label.to_numpy()
Y = np.c_[(y - 1) / 4, y > 1]
N = len(tr)


def gram(x):
    return np.asarray(x @ x.T, dtype="f")


def sparsegram(x):
    return (x @ x.T).toarray().astype("f")


def cat(x):
    return gram(pd.get_dummies(x, dtype="f").values)


venue = cat(d.venue)
meta = (
    venue * 0.32
    + cat(d.venue + d.doi.str[:7]) * 0.055
    + cat(d.venue + d.year.astype(str)) * 0.012
    + cat(d.authors.isna()) * 0.03
)
author = sparsegram(
    TfidfVectorizer(
        analyzer=lambda s: [i.strip().lower() for i in s.split(",") if i.strip()],
        use_idf=False,
    ).fit_transform(d.authors.fillna(""))
)
word = sparsegram(
    TfidfVectorizer(stop_words="english", use_idf=False, binary=True).fit_transform(t)
)
char = sparsegram(
    TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, use_idf=False
    ).fit_transform(t)
)
bow = CountVectorizer(stop_words="english", binary=True, min_df=4).fit_transform(t)
freq = sparsegram(bow) * 0.13
topics = [
    r"proceedings|conference|symposium|workshop|preface|foreword|invited talk",
    r"neural|deep learning|deep model|deep reinforcement|deep net|\bdnn|\bcnn|deep generative",
    r"probabili|stochastic|bayes|markov|randomi|statistical|monte carlo",
    r"answer.set|\basp\b|stable model|clingo|non.?monotonic|logic programma|logic program",
    r"expla|interpretab|counterfactual|justification|\bxai\b",
    r"learning|learned|trained|training|\bai\b|intelligence|classification|predicti|data mining|\bml\b",
    r"graph|network|ontology|ontologies|knowledge base|knowledge representation|semantic web",
    r"natural language|language model|\bllm|\bnlp|neuro.symbolic",
    r"planning|scheduling|search|robot|autonomous|driving|vehicle|traffic|detection|recognition",
    r"quantum|crypt|secur|privacy|communication|protocol|blockchain|homotopy|category theory|lambda.calcul|λ|topolog",
    r"\blogic[s]?\b|logical|reasoning|constraint|satisfia|rules|programming",
    r"argumentation|belief|revision|defeasible",
    r"synthesis|model check|verification|reachability|smt|automata",
]
H = np.column_stack([t.str.contains(p) for p in topics]).astype("f")
topic = gram(
    H * np.array([1.8, 1.5, 1.2, 1.25, 1.25, 1, 0.7, 0.9, 0.7, 0.85, 0.55, 0.5, 0.45])
)
base = meta + 0.1 * author
lex = 0.4 * word + 0.55 * char + 0.55 * freq


def emb(name):
    x = np.load(name + ".npy")
    return gram(normalize(x - x.mean(axis=0)))


mini = emb("all-MiniLM-L6-v2")


F = np.column_stack([t.str.contains(c) for c in concepts]).astype("f")
C = gram(F)
B = emb("bge")


cache = Path("s2_papers.json")
records = json.loads(cache.read_text())
db = {key.lower(): row for key, *row in records}
keys = [
    s.lower().split("/paper/")[-1]
    if "/paper/" in s
    else ("url:" if s.startswith("http") else "doi:") + s.lower()
    for s in d.doi
]
print("keys", len(set(keys)), len(set(keys) - db.keys()))


def clean(s):
    return re.sub(r"\W", "", html.unescape(s or "").lower())


abstract = []
X = np.zeros((len(t), 768), np.float32)
for i, key in enumerate(keys):
    title, ab, vec = db[key]
    if (
        difflib.SequenceMatcher(None, clean(title), clean(t[i]), autojunk=False).ratio()
        < 0.8
    ):
        ab = vec = None
    abstract.append(ab or "")
    if vec:
        X[i] = vec
available = np.any(X, axis=1)
print("matched", available.sum(), sum(map(bool, abstract)))
X = normalize(X)

xc = X.copy()
xc[available] -= X[available].mean(axis=0)
centered = gram(normalize(xc))
