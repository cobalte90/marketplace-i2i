"""Visible buyer actions, listing activity and geographic preferences."""

import numpy as np

from marketplace_i2i.baseline_data import lookup


def buyer_signals(hist, ids, loc, seg, cutoff):
    # Build item-level statistics once per shopping intent, shared across anchors.
    item = hist["item"]
    sec = (cutoff - hist["time"]) / 1e6
    if np.any(sec < 0):
        raise ValueError("History crosses the feature cutoff")
    typ = hist["event"]
    geo = hist["location"]
    same = hist["segment"] == seg
    pos, match = lookup(ids, item)
    dwell = np.maximum(0, sec - np.r_[sec[1:], 0])
    before = np.r_[1e7, dwell[:-1]]
    sv = typ == 1
    fav = typ == 3
    msg = typ == 8
    n = len(ids)
    last = len(sec) - 1

    def z(x):
        return np.full(n, x)

    def count(test, wt=None):
        return np.bincount(
            pos[test & match], weights=None if wt is None else wt[test & match], minlength=n
        )

    def peak(test, vec, minimum=False):
        out = np.full(n, 1e8 if minimum else 0.0, float)
        keep = test & match
        (np.minimum if minimum else np.maximum).at(out, pos[keep], vec[keep])
        return out

    def recent(test):
        return np.min(sec[test], initial=3e6)

    def last_id(test):
        hit = np.flatnonzero(test)
        return int(hit[-1]) if len(hit) else -1

    def seq(test):
        return np.cumsum(test[::-1])[::-1] - test.astype(int)

    view = sv & match
    idx = np.full(n, -1)
    np.maximum.at(idx, pos[view], np.flatnonzero(view))
    exists = idx >= 0

    def onlast(x, default=-1):
        return np.where(exists, x[idx], default)

    f = {}

    def add(k, v):
        f[k] = v

    add("time_view", onlast(sec, 3e6))
    add("time_first", peak(sv, sec))
    add("time_gap", np.where(exists, f["time_first"] - f["time_view"], -1))
    add("time_fav", peak(fav, sec, True))
    add("time_from_last", onlast(sec - sec[-1]))
    add("time_from_seg", onlast(sec - recent(same)))
    add("time_seg", z(recent(same)))
    add("time_active", z(sec[-1]))
    add("time_contact", z(recent(msg & same)))
    add("time_last_fav", z(recent(fav & same)))
    add("time_end", idx == last)
    add("time_segment_end", exists & (idx == last_id(same)))
    for k, test in [
        ("act", sv),
        ("seg", same & sv),
        ("fav", same & fav),
        ("msg", same & msg),
        ("anymsg", msg),
        ("anyfav", fav),
    ]:
        add("seq_" + k, onlast(seq(test)))
        add("usr_" + k, z(test.sum()))
        add("usr_short_" + k, z((test & (sec < 21600)).sum()))
    for gap in (120, 1800, 21600):
        add("seq_sess" + str(gap), onlast(seq(dwell > gap) + (dwell > gap)))
        add("freq_sess" + str(gap), count(sv & (before > gap)))
    add("seq_aftercontact", count(sv & (sec < recent(same & msg))))
    add("seq_beforecontact", count(sv & (sec > recent(same & msg))))
    add("dwell_last", onlast(dwell))
    add("dwell_before", onlast(before))
    add("dwell_last_any", peak(~msg, sec, True))
    for k, test in [("view", sv), ("fav", fav)]:
        add("dwell_max_" + k, peak(test, dwell))
        add("dwell_valid_" + k, peak(test & (dwell < 600), dwell))
        add("dwell_sum_" + k, count(test, np.minimum(dwell, 180)))
        add("dwell_after_" + k, count(test & (dwell > 900)))
        add("dwell_pos_" + k, count(test & (dwell > 18) & (dwell < 600)))
        add("freq_all_" + k, count(test))
        for t in (1800, 21600, 86400, 259200):
            add("freq_" + k + str(t), count(test & (sec < t)))
    add(
        "dwell_ratio",
        onlast(dwell) / (np.mean(np.minimum(dwell[sv], 180)) + 0.1 if sv.any() else 1),
    )
    add("dwell_avg", f["dwell_sum_view"] / (1 + f["freq_all_view"]))
    add("seq_last_msg_above", onlast((sec > recent(msg & same)).astype(int)))
    add("seq_next_type", onlast(np.r_[typ[1:], 0]))
    add("seq_prev_type", onlast(np.r_[0, typ[:-1]]))
    add("seq_next_same", onlast(np.r_[same[1:], False]))
    add("seq_prev_same", onlast(np.r_[False, same[:-1]]))
    add("seq_next_repeat", onlast(np.r_[item[:-1] == item[1:], False]))
    add("seq_next_geo", onlast(np.r_[geo[:-1] == geo[1:], False]))
    add("seq_lasttype", z(typ[-1]))
    add("seq_segtype", z(typ[last_id(same)]))
    add("seq_is_last_fav", f["time_fav"] == recent(same & fav))
    add("seq_lag_fav", np.where(f["freq_all_fav"] > 0, f["time_fav"] - f["time_view"], 1e7))
    add("seq_post_fav_views", count(sv & (sec < f["time_fav"][pos]) & (f["freq_all_fav"][pos] > 0)))
    for name, keep in [
        ("all", sv),
        ("seg", sv & same),
        ("fav", fav),
        ("msg", msg),
        ("segmsg", msg & same),
        ("segfav", fav & same),
        ("fresh", same & (sec <= 21600)),
    ]:
        unique, inv = np.unique(loc, return_inverse=True)
        p, ok = lookup(unique, geo)
        test = ok & keep
        nums = np.bincount(p[test], minlength=len(unique))[inv]
        add("geo_count_" + name, nums)
        add("geo_share_" + name, nums / (keep.sum() + 0.1))
        times = np.full(len(unique), 1e8)
        np.minimum.at(times, p[test], sec[test])
        add("geo_age_" + name, times[inv])
        add("geo_last_" + name, (times[inv] == recent(keep)))
    return np.column_stack(list(f.values())).astype(np.float32), list(f)


def activity_signals(e, ids, t):
    loc, isok = lookup(ids, e["item"])
    ok = isok & (e["time"] <= t)
    loc = loc[ok]
    secs = (t - e["time"][ok]) / 1e6
    kind = e["event"][ok]
    buyer = e["user"][ok]
    n = len(ids)
    out = {}

    def freq(sel):
        return np.bincount(loc[sel], minlength=n)

    for k, code in [("v", 1), ("f", 3), ("m", 8)]:
        mask = kind == code
        for hrs in (672, 168, 48, 12, 3, 1, 0.25):
            out[k + str(hrs)] = freq(mask & (secs < hrs * 3600))
        last = np.full(n, 3.0e6)
        np.minimum.at(last, loc[mask], secs[mask])
        out[k + "last"] = last
        first = np.zeros(n)
        np.maximum.at(first, loc[mask], secs[mask])
        out[k + "first"] = first
        distinct = np.unique((loc[mask].astype("int64") << 32) + buyer[mask].astype(np.uint32))
        out[k + "uniq"] = np.bincount(distinct >> 32, minlength=n)
    for hr in ("672", "168", "48", "12", "3"):
        out["ctr" + hr] = (out["m" + hr] + 0.16) / (out["v" + hr] + 7)
        out["ftr" + hr] = (out["f" + hr] + 0.4) / (out["v" + hr] + 7)
        out["trend" + hr] = (out["v" + hr] + 1) / (out["v672"] + 5)
    out["repeat"] = out["v672"] / (out["vuniq"] + 1)
    out["umsg"] = (out["muniq"] + 0.1) / (out["vuniq"] + 5)
    out["ufav"] = (out["funiq"] + 0.4) / (out["vuniq"] + 5)
    return np.column_stack(list(out.values())).astype("f"), list(out)


def repeat_features(hist, seg, t):
    # A return expert uses only this buyer's actions. Exclude all previously contacted items.
    s = hist[hist["segment"] == seg]
    if not len(s):
        return None
    keys, last = np.unique(s["item"][::-1], return_index=True)
    keep = ~np.isin(keys, hist["item"][hist["event"] == 8])
    ids = keys[keep]
    loc = s["location"][::-1][last[keep]]
    if not len(ids):
        return None
    x, names = buyer_signals(hist, ids, loc, seg, t)
    sub = s["item"]
    a = (t - s["time"]) / 1e6
    b = s["event"]
    p, ok = lookup(ids, sub)
    # Use next distinct listing to avoid counting a favorite on the page as an exit.
    ix = np.arange(len(s))
    changes = np.r_[sub[1:] != sub[:-1], True]
    end = np.minimum.accumulate(np.where(changes, ix, len(ix))[::-1])[::-1]
    gap = a - np.r_[a[1:], 0]
    total = a - np.r_[a[1:], 0][end]
    addon = {}

    def ag(name, cond, vec, op="sum"):
        keep = ok & cond
        items = p[keep]
        val = vec[keep]
        v = np.zeros(len(ids))
        if op == "sum":
            np.add.at(v, items, val)
        if op == "max":
            np.maximum.at(v, items, val)
        if op == "last":
            v[items] = val
        addon[name] = v

    for cname, condition in [("v", b == 1), ("f", b == 3), ("a", changes)]:
        ag(cname + "next", condition, total, "last")
        ag(cname + "max", condition & (total < 1200), total, "max")
        ag(cname + "valid", condition, np.clip(total, 0, 180))
        ag(cname + "distinct", condition, changes)
        ag(cname + "repeat", condition, end - ix, "last")
        ag(cname + "age", condition, a, "last")
        ag(cname + "gap", condition, gap, "last")
        ag(cname + "next_event", condition, np.r_[b[1:], 0], "last")
        ag(cname + "after", condition, ix, "last")
        ag(cname + "end", condition, ((end == len(s) - 1) | (np.r_[gap][end] > 1800)))
        ag(cname + "short", condition, np.exp(-a / 5400))
        ag(cname + "medium", condition, np.exp(-a / 86400))
    lastmsg = np.maximum.accumulate(np.where(b == 8, ix, -1))
    prev = np.maximum.accumulate(np.where(b == 3, ix, -1))
    for name, j in [("m", lastmsg), ("f", prev)]:
        ag(name + "prev", changes, np.where(j >= 0, ix - j, 1e6), "last")
        ag(name + "delay", changes, np.where(j >= 0, a[j] - a, 1e7), "last")
        ag(name + "geo", changes, (j >= 0) & (s["location"][j] == s["location"]), "last")
    for key in [
        "time_view",
        "time_fav",
        "time_first",
        "freq_all_view",
        "freq_all_fav",
        "seq_act",
        "dwell_sum_view",
        "dwell_valid_view",
        "geo_count_seg",
        "geo_count_msg",
        "dwell_last",
        "time_gap",
        "seq_aftercontact",
        "seq_post_fav_views",
        "freq_view21600",
    ]:
        vals = x[:, names.index(key)]
        sign = -1 if key in ["time_view", "time_fav", "seq_act"] else 1
        addon[key + "_rank"] = np.searchsorted(np.sort(-sign * vals), -sign * vals)
        addon[key + "_ratio"] = vals / (0.5 + np.mean(abs(vals)))
        addon[key + "_diff"] = sign * vals - np.max(sign * vals)
    return ids, np.column_stack([x, *addon.values()]).astype("f"), names + list(addon)
