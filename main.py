"""Fit two kernel ridge regressions and evaluate the final recommendation policy."""

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.model_selection import GroupKFold, KFold

from features import N, Y, te, tr
from kernels import kernels

PENALTY = 13
FRACTION = 0.60


def fit(K, held_out):
    # Conditional residual identity for exact kernel ridge block deletion.
    H = K[:N, :N].astype(float)
    H.flat[:: N + 1] += PENALTY
    P = solve(H, np.eye(N), assume_a="pos")
    alpha = P @ Y
    predictions = []
    for j in held_out:
        predictions.append(Y[j] - solve(P[np.ix_(j, j)], alpha[j], assume_a="pos"))
    return K[N:, :N] @ alpha, predictions


def submission(test, fraction):
    order = np.argsort(-test[:, 0], kind="stable")[: round(fraction * len(te))]
    priority = np.zeros(len(te))
    priority[order] = np.linspace(10, 0.5, len(order)).round(4)
    sample = pd.read_csv("Submission.csv")
    out = sample[["id"]].merge(
        pd.DataFrame(dict(id=te.id, priority=priority)), on="id", validate="one_to_one"
    )
    assert out.id.equals(sample.id) and len(out) == 596
    assert out.priority.nunique() == len(order) + 1 and np.isfinite(out.priority).all()
    return out


def split_score(j, p, f):
    selected = np.argsort(-p[:, 0])[: round(f * len(j))]
    for half in [j[:298], j[298:]]:
        ix = j[selected]
        ix = ix[np.isin(ix, half)]
        q = np.average(Y[ix, 0], weights=1 / np.log2(np.arange(2, len(ix) + 2)))
        r = Y[ix, 1].sum() / Y[half, 1].sum()
        yield q, r, 2 * q * r / (q + r)


def plan():
    runs = []
    evaluations = []
    for protocol, keys in [("venue_year", ["venue", "year"]), ("venue", ["venue"])]:
        pools = tr.groupby(keys).indices
        for s in range(51000, 51100):
            rng = np.random.default_rng(s)
            j = np.concatenate(
                [
                    rng.choice(pools[key], n, replace=False)
                    for key, n in te.groupby(keys).size().items()
                ]
            )
            rng.shuffle(j)
            evaluations.append((protocol, s, j, [len(runs)]))
            runs.append(j)
    pool = np.flatnonzero(tr.id >= te.id.min())
    for s in range(52000, 52015):
        gkf = GroupKFold(6, shuffle=True, random_state=s)
        for h, (_, idx) in enumerate(
            gkf.split(pool, groups=tr.id.to_numpy()[pool] // 12)
        ):
            evaluations.append(("blocked", s, pool[idx], [len(runs)]))
            runs.append(pool[idx])
    eligible = np.flatnonzero(tr.venue != "iclp")
    pools = tr.groupby(["venue", "year"]).indices
    for s in range(53000, 53040):
        rng = np.random.default_rng(s + 1000)
        j = np.concatenate(
            [
                rng.choice(pools[key], n, replace=False)
                for key, n in te.groupby(["venue", "year"]).size().items()
            ]
        )
        rng.shuffle(j)
        evaluations.append(("crossfit", s, j, list(range(len(runs), len(runs) + 10))))
        runs.extend(
            eligible[q]
            for _, q in KFold(10, shuffle=True, random_state=s).split(eligible)
        )
    return runs, evaluations


def combined(p):
    # All selected papers get strictly higher scores than those excluded.
    sel = p["select"][:, 0]
    keep = np.argsort(-sel)[: round(FRACTION * len(sel))]
    rank = p["order"][:, 0].argsort().argsort().astype(float)
    rank[keep] += len(sel)
    return np.column_stack([rank, sel])


def main():
    runs, checks = plan()
    outputs = {}
    preds = {}

    for name, k in kernels().items():
        test, preds[name] = fit(k.astype(float), runs)
        direct = k[N:, :N] @ solve(k[:N, :N] + PENALTY * np.eye(N), Y, assume_a="pos")
        np.testing.assert_allclose(test, direct, atol=1e-8)
        outputs[name] = test
    submission(combined(outputs), FRACTION).to_csv("predictions.csv", index=False)
    rows = []
    for protocol, s, j, parts in checks:
        if len(parts) == 1:
            values = {k: v[parts[0]] for k, v in preds.items()}
        else:
            values = {}
            for k, v in preds.items():
                full = np.zeros_like(Y)
                for z in parts:
                    full[runs[z]] = v[z]
                values[k] = full[j]

        p = combined(values)
        if protocol == "blocked":
            ix = j[np.argsort(-p[:, 0])[: round(len(j) * FRACTION)]]
            q = np.average(Y[ix, 0], weights=1 / np.log2(np.arange(2, len(ix) + 2)))
            r = Y[ix, 1].sum() / Y[j, 1].sum()
            rows.append([protocol, s, parts[0], q, r, 2 * q * r / (q + r)])
        else:
            for h, metrics in enumerate(split_score(j, p, FRACTION)):
                rows.append([protocol, s, h, *metrics])
    df = pd.DataFrame(rows, columns=["protocol", "seed", "fold", "Q", "R", "score"])
    df.to_csv("validation.csv", index=False)
    print(df.groupby("protocol").score.agg(["count", "mean"]))


if __name__ == "__main__":
    main()
