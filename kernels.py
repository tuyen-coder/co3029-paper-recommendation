"""Build the selection and reading-order similarity matrices."""

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler, normalize

from features import (
    B,
    C,
    F,
    H,
    author,
    base,
    cat,
    centered,
    d,
    gram,
    lex,
    mini,
    t,
    topic,
    venue,
)

joint = base + 0.65 * lex + 0.3 * mini + 1.3 * B + 0.36 * C
joint = joint + 0.022 * (C + venue) ** 2
# Conference listings are mostly ordered by venue and year. Sparse proximity
# information supplements title similarity and cannot cross venues.
ids = d.id.to_numpy(dtype="f")
dist = np.abs(ids[:, None] - ids)
local = venue * (np.exp(-dist / 2) + 0.4 * np.exp(-dist / 8))
event = cat(d.venue + d.doi.str[:7]) + 0.45 * cat(d.venue + d.year.astype(str))
style = gram(
    np.column_stack(
        [
            (t.str.len().values.clip(20, 110) - 60) / 30,
            t.str.contains(":"),
            t.str.contains(r"\?"),
            t.str.contains("tool|proceedings|workshop|conference"),
            d.authors.isna(),
            d.authors.fillna("").str.count(",").clip(upper=5) / 3,
        ]
    )
)

# Above-average cosine matches to the topic descriptions in anchors.py.
T = np.load("bge.npy")
A = np.load("anchors.npy")
sim = normalize(T - T.mean(0)) @ normalize(A - T.mean(0)).T
sim = (sim - sim.mean(0)) / sim.std(0)
positive = gram(np.maximum(sim - 1, 0)) / 6
without_local = (
    joint
    + 0.22 * style
    + 0.17 * event
    + 1
    + 0.24 * author
    + 0.8 * positive
    + 0.6 * lex
    + 0.25 * topic
)
metadata_kernel = without_local + 1.15 * local


def density(M):
    a = np.sort(M, axis=1)[:, :-1]
    return np.column_stack(
        [
            a.mean(1),
            a.std(1),
            a[:, -1],
            a[:, -10:].mean(1),
            a[:, -60:].mean(1),
            a[:, -300:].mean(1),
            a[:, 0],
            a[:, :50].mean(1),
        ]
    )


def text_kernel():
    from sklearn.preprocessing import StandardScaler

    title = np.load("qtitle.npy")
    anchors = np.load("qtopics.npy")
    bge = np.load("bge.npy")
    centered_title = normalize(title - title.mean(0))
    Q = gram(centered_title)
    s = centered_title @ normalize(anchors - title.mean(0)).T
    s = (s - s.mean(0)) / s.std(0)
    agreement = gram(np.maximum(0.5 * (s + sim) - 0.7, 0)) / 6
    R = np.load("reading.npy")
    readability = gram(R) / R.shape[1]
    raw = np.column_stack(
        [
            density(k)
            for k in [
                gram(bge),
                gram(title),
                mini,
                B,
                centered,
                Q,
                gram(normalize(sim)),
            ]
        ]
    )
    z = StandardScaler().fit_transform(raw).clip(-3, 3).astype("f")
    density_kernel = gram(z) / z.shape[1]
    # Remove within-venue ordering effects at LICS.
    lics = (d.venue == "lics").to_numpy("f")
    return (
        metadata_kernel
        + 0.7 * Q
        + 0.15 * agreement
        + 0.55 * readability
        + 0.5 * density_kernel
        - 1.15 * local * lics[:, None]
    )


def venue_kernel(base):
    # Let CAV learn its own adjustment for the topic features.
    features = np.column_stack(
        [F[:, [0, 1, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15]], H[:, [2, 5, 6, 7, 8, 9]]]
    )
    specific = gram(features * (d.venue == "cav").to_numpy("f")[:, None])
    lpn = (d.venue == "lpnmr").to_numpy("f")
    ctx = np.load("context.npy")
    similarities = [gram(normalize(x - x.mean(0))) for x in ctx]
    return (
        base
        + 0.7 * specific
        + 1.5 * local * gram(lpn[:, None])
        + 0.3 * author
        + 1.1 * similarities[0]
        + 0.5 * similarities[1]
    )


def theme_similarity(x):
    z = StandardScaler().fit_transform(x).clip(-3, 3)
    return gram(z) / z.shape[1]


def theme_kernel(kernel):
    logits = np.load("inferences.npy")
    assert logits.shape == (len(d), 10, 3) and np.isfinite(logits).all()
    themes = theme_similarity(softmax(logits, axis=2)[:, :, 1])
    raw = theme_similarity(logits.reshape(len(d), -1))
    edition = cat(d.venue + d.year.astype(str))
    flag = d.venue.isin(["cav", "kr"]).to_numpy("f")
    ids = d.id.to_numpy("f")
    near = edition * np.outer(flag, flag) * np.exp(-np.abs(ids[:, None] - ids) / 0.85)
    return kernel + (0.5 * themes + 0.2 * raw) + 3.5 * near


def kernels():
    context = venue_kernel(text_kernel())
    lpnmr = (d.venue == "lpnmr").values.astype("f")
    edition = cat(d.venue + d.year.astype(str)) * np.outer(lpnmr, lpnmr)
    prev = theme_kernel(context + 2 * edition)
    symposium = d.doi.str.lower().str.startswith("10.1109/cavs").to_numpy("f")
    select = prev + 3 * cat(d.year) * np.outer(symposium, symposium)
    layers = np.load("representations.npy")
    order = select.copy()
    for z in layers:
        order += 0.75 * gram(normalize(z - z.mean(0)))

    return {"select": select, "order": order}
