import html
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import StandardScaler
from wordfreq import zipf_frequency

d = pd.concat(
    [pd.read_csv("train.csv"), pd.read_csv("Test_fixed.csv")], ignore_index=True
)
titles = d.title.map(html.unescape)
words = [
    [x for x in re.findall(r"[a-z]+", s.lower()) if x not in ENGLISH_STOP_WORDS]
    for s in titles
]
freq = Counter(x for w in words for x in w)


def summary(v):
    v = np.asarray(v or [0.0])
    return [v.min(), np.percentile(v, 25), v.mean(), v.std(), v.max()]


def features(s, w):
    z = [zipf_frequency(x, "en") for x in w]
    counts = [np.log1p(freq[x]) for x in w]
    lens = [len(x) for x in w]
    return [
        *summary(z),
        *summary(counts),
        *summary(lens),
        len(w),
        sum(v < 2 for v in z),
        sum(v < 3.3 for v in z),
        sum(v > 4 for v in z),
        sum(v < 1 for v in counts),
        sum(v < 2 for v in counts),
        sum(v > 3 for v in counts),
        len(re.findall("[^A-Za-z0-9 .]", s)),
        len(re.findall("[A-Z]{2,}", s)),
        len(re.findall(r"\d", s)),
        len(re.findall("[^\\x00-\\x7F]", s)),
        sum(c.isupper() for c in s) / len(s),
        int(":" in s),
        int("?" in s),
        len(s),
        len(s.split()),
        len(set(w)),
        len(s) / len(s.split()),
    ]


X = (
    StandardScaler()
    .fit_transform([features(s, w) for s, w in zip(titles, words)])
    .clip(-3, 3)
    .astype("f")
)
np.save("reading.npy", X)
