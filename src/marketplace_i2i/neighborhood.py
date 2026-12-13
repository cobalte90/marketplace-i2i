"""Candidate generation from past behavior in one region and microcategory."""

import numpy as np
from scipy.sparse import csr_matrix

from marketplace_i2i.baseline_data import lookup
from marketplace_i2i.retrieval import HOUR_US


def neighbor_candidates(history, uu, t, active_ids):
    log = history[history["time"] <= t]
    us, a = np.unique(log["user"], return_inverse=True)
    ids, i = np.unique(log["item"], return_inverse=True)
    b, ok = lookup(us, uu)
    if not ok.all():
        raise ValueError("No matching segment history for a query buyer")
    age = (t - log["time"]) / HOUR_US
    kind = log["event"]
    shape = len(us), len(ids)

    def mat(w):
        x = csr_matrix((w.astype("f"), (a, i)), shape=shape)
        x.eliminate_zeros()
        return x

    v = mat(np.ones(len(i)))
    nnz = np.diff(v.indptr)
    v.data[:] = 1.0
    pop = np.bincount(v.indices, minlength=len(ids)).astype("f")
    idf = np.log((len(us) + 2) / (pop + 1)).astype("f") + 0.1
    action = 1.0 + 1.4 * (kind == 3) + 3.5 * (kind == 8)
    fresh = mat(np.exp(-age / 144) * action)
    fresh.data = np.log1p(fresh.data)
    focus = mat(np.exp(-age / 16) * np.sqrt(action))
    focus.data = np.log1p(focus.data)
    msg = mat((kind == 8) * np.exp(-age / 264))
    fav = mat((kind == 3) * np.exp(-age / 240))
    qmat = fresh[b] + 2 * focus[b]
    scale = 1 / (nnz.astype("f") + 12) ** 0.65
    out = []
    for par, q, x in [("wide", qmat, v), ("recent", focus[b], fresh)]:
        sim = (q.multiply(idf) @ x.T).tocsr()
        # Exclude the current buyer before propagating behavior of others.
        rr = np.repeat(np.arange(len(uu)), np.diff(sim.indptr))
        sim.data *= scale[sim.indices] * (b[rr] != sim.indices)
        sim.eliminate_zeros()
        for j in range(len(uu)):
            s = sim.data[sim.indptr[j] : sim.indptr[j + 1]]
            if len(s) > 400:
                s[s < np.partition(s, -400)[-400]] = 0
        sim.eliminate_zeros()
        sim.data **= 1.6
        sim = sim.multiply(1 / (1e-8 + np.asarray(sim.sum(axis=1)))).tocsr()
        for key, y in [("views", v), ("hot", fresh), ("msg", msg), ("fav", fav)]:
            result = sim @ y
            out.append((par + key, result.tocsr()))
    # Gather neighbor signals for cached candidates and highest scoring additional items.
    extra = []
    ban = msg[b]
    available = lookup(active_ids, ids)[1]
    for row in range(len(uu)):
        agg = {}
        for k, o in out:
            left, right = o.indptr[row : row + 2]
            idx = o.indices[left:right]
            v0 = o.data[left:right]
            arr = np.zeros(len(ids), "f")
            arr[idx] = v0
            agg[k] = arr
        agg["pop"] = pop
        for k in ("wide", "recent"):
            agg[k + "norm"] = agg[k + "hot"] / (5 + pop) ** 0.55
            agg[k + "norm_msg"] = agg[k + "msg"] / (5 + pop) ** 0.3
            agg[k + "ctr"] = (agg[k + "msg"] + 0.001) / (agg[k + "views"] + 0.02)
        merit = (
            agg["widehot"]
            + agg["recenthot"]
            + 4 * (agg["widemsg"] + agg["recentmsg"])
            + agg["widefav"]
        ) / (pop + 4) ** 0.33
        eligible = available.copy()
        eligible[ban[row].indices] = False
        merit[~eligible] = 0
        top = np.argpartition(-merit, min(128, len(merit) - 1))[:128]
        top = top[merit[top] > 0]
        top = top[np.lexsort((ids[top], -merit[top]))]
        agg["merit"] = merit
        extra.append((ids[top], np.column_stack([v[top] for v in agg.values()])))
    return extra, list(agg)
