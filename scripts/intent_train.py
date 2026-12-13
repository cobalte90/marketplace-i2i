"""Train the neural rankers on example tables and export portable NumPy checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def data(h):
    d = np.load(root / f"clean{h}.npz")
    zl = []
    for k in ("personal", "graph", "stats"):
        u = torch.from_numpy(d[k]).cuda()
        if k == "graph":
            u[:, :16] *= 2000
        zl.append((u.sign() * torch.log1p(u.abs())).half())
    x = torch.cat(zl, dim=1)
    lens = d["lengths"]
    grp = np.repeat(np.arange(len(lens)), lens)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    i = np.arange(len(grp)) - starts[grp]
    y = d["y"]
    w = d["weight"]
    assert np.isfinite(w).all()
    print(h, x.shape, flush=True)
    return (
        x,
        torch.tensor(y, device="cuda").float(),
        torch.tensor(w, device="cuda").float(),
        torch.tensor(grp, device="cuda").long(),
        torch.tensor(i, device="cuda").long(),
        len(lens),
        lens.max(),
    )


def fit_pool():
    torch.manual_seed(1128)
    ds = [data(h) for h in (96, 90, 84, 78)]
    sub = torch.cat([v[0][::10].float() for v in ds])
    mu = sub.mean(0)
    sd = sub.std(0).clamp(min=0.1)
    del sub

    def clean(entry):
        x = entry[0]
        for a in range(0, len(x), 100000):
            x[a : a + 100000] = ((x[a : a + 100000].float() - mu) / sd).clamp(-5, 5)
        return entry

    train = list(map(clean, ds))
    for tag, drop in [("base", 0.22), ("res", 0.12)]:
        net = nn.Sequential(
            nn.Linear(len(mu), 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(64, 1),
        ).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for epoch in range(13):
            net.train()
            losses = []
            for ix in torch.randperm(len(train)):
                x, y, w, g, p, n, m = train[ix]
                lookup = torch.full((n, int(m)), -1, dtype=torch.long, device="cuda")
                lookup[g, p] = torch.arange(len(x), device="cuda")
                for batch in torch.randperm(n, device="cuda").split(160):
                    ind = lookup[batch]
                    valid = ind >= 0
                    keys = ind.clamp(min=0)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = (
                            net(x[keys].view(-1, len(mu)))
                            .reshape(keys.shape)
                            .float()
                            .masked_fill(~valid, -1.0e4)
                        )
                    label = y[keys] * valid
                    weight = w[keys]
                    z = z.masked_fill(weight <= 0, -1.0e4)
                    loss = (-(weight ** (0.45)) * label * z.log_softmax(1)).sum() / len(batch)
                    if tag == "res":
                        loss = loss + 0.25 * (
                            nn.functional.binary_cross_entropy_with_logits(
                                z - 4, label, reduction="none"
                            )
                            * valid
                            * (weight > 0)
                        ).sum() / len(batch)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3)
                    opt.step()
                    losses.append(loss.detach())
            print(tag, epoch, torch.stack(losses).mean().item(), flush=True)
            if epoch in (3, 6, 9, 12):
                net.eval()
                torch.save(
                    dict(net=net.state_dict(), mu=mu, sd=sd), root / f"clean{tag}-{epoch}.pt"
                )


def tensor(x):
    u = torch.tensor(x, device="cuda")
    return u.sign() * u.abs().log1p()


def fit_repeat():
    torch.manual_seed(222)
    ds = []
    means = []
    for f in sorted(root.glob("buyers-*.npz")):
        d = np.load(f)
        x = tensor(d["x"])
        y = torch.tensor(d["y"], device="cuda").float()
        w = torch.tensor(d["weights"], device="cuda").float()
        length = d["lengths"]
        g = np.repeat(np.arange(len(length)), length)
        p = np.arange(len(g)) - np.repeat(np.r_[0, np.cumsum(length)[:-1]], length)

        means.append(x[::20])
        for lower, upper in [(0, 24), (24, 64), (64, 144), (144, 600)]:
            valid = (length > lower) & (length <= upper)
            if not valid.any():
                continue
            b = np.full((valid.sum(), length[valid].max()), -1, dtype="i")
            keep = valid[g]
            b[valid.cumsum()[g[keep]] - 1, p[keep]] = np.flatnonzero(keep)
            ds.append((x, y, w, torch.tensor(b, device="cuda").long()))
    print("buyers", sum(len(i[3]) for i in ds), flush=True)
    x = torch.cat(means)
    mu = x.mean(0)
    sd = x.std(0).clamp(min=0.1)

    def prep(x):
        return ((x - mu) / sd).clamp(-5, 5)

    for tag in ("ret", "rf"):
        model = nn.Sequential(
            nn.Linear(len(mu), 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        ).cuda()
        op = torch.optim.AdamW(model.parameters(), lr=0.003)
        for epoch in range(12):
            model.train()
            losses = []
            for z in torch.randperm(len(ds)):
                x, y, w, b = ds[z]
                for rows in torch.randperm(len(b), device="cuda").split(256):
                    k = b[rows]
                    valid = (k >= 0) & (w[k] > 0)
                    if valid.sum() < 2:
                        continue
                    pred = model(prep(x[k[valid]])).flatten()
                    logits = torch.full(k.shape, -1e5, device="cuda")
                    logits[valid] = pred
                    if tag == "ret":
                        loss = -(logits.log_softmax(1) * y[k] * valid * w[k]).sum() / len(rows)
                    else:
                        loss = nn.functional.binary_cross_entropy_with_logits(
                            pred - 3, y[k[valid]], weight=w[k[valid]]
                        )
                    op.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    op.step()
                    losses.append(loss.detach())
            print(tag, epoch, torch.stack(losses).mean().item())
            if epoch in [2, 5, 8, 11]:
                model.eval()
                torch.save(dict(net=model.state_dict(), mu=mu, sd=sd), root / f"{tag}-{epoch}.pt")


def save():
    target = root / "intent"
    target.mkdir(exist_ok=True)
    cfg = {
        "history_weight": 0.15,
        "return_weight": 0.18,
        "temperature": 1.15,
        "models": {},
    }
    for name, tags, epochs in [
        ("pool", ["cleanbase", "cleanres"], [3, 6, 9, 12]),
        ("repeat", ["ret", "rf"], [2, 5, 8, 11]),
    ]:
        cfg["models"][name] = []
        for tag in tags:
            for ep in epochs:
                path = root / f"{tag}-{ep}.pt"
                d = torch.load(path, map_location="cpu", weights_only=True)
                state = {k: v.numpy() for k, v in d["net"].items()}
                output = target / f"{tag}-{ep}.npz"
                np.savez(output, mu=d["mu"].numpy(), sd=d["sd"].numpy(), **state)
                cfg["models"][name].append(
                    [output.name, hashlib.sha256(output.read_bytes()).hexdigest()]
                )
    p = target / "config.json"
    if p.exists():
        assert json.loads(p.read_text()) == cfg
    else:
        p.write_text(json.dumps(cfg, indent=2))
    print(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    torch.set_num_threads(3)
    fit_pool()
    fit_repeat()
    save()
