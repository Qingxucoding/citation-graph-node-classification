"""Cora staged training; public test scores require a preregistered freeze."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import APPNP, GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, payload):
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class NodeModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        hidden = cfg["hidden"]
        if cfg["family"] == "gcn":
            self.l1 = GCNConv(1433, hidden, cached=True)
            self.l2 = GCNConv(hidden, 7, cached=True)
        else:
            self.l1 = nn.Linear(1433, hidden)
            self.l2 = nn.Linear(hidden, 7)
        if cfg["family"] == "appnp":
            self.prop = APPNP(K=cfg["K"], alpha=cfg["alpha"], cached=True)

    def predict(self, x, e):
        drop = lambda x, prob: F.dropout(x, prob, self.training)
        x = drop(x, self.cfg["input_dropout"])
        if self.cfg["family"] == "gcn":
            return self.l2(drop(self.l1(x, e).relu(), self.cfg["dropout"]), e)
        return self.l2(drop(self.l1(x).relu(), self.cfg["dropout"]))

    def forward(self, x, e):
        z = self.predict(x, e)
        return self.prop(z, e) if self.cfg["family"] == "appnp" else z


def get_features(graph, cfg):
    if not cfg["input_normalize"]:
        return graph.x
    return graph.x / graph.x.sum(dim=1, keepdim=True).clamp(min=1.0)


def read_graph(data, device):
    for tag in ("x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"):
        if not (data / "Cora" / "raw" / ("ind.cora." + tag)).is_file():
            raise FileNotFoundError("Missing locally supplied raw Cora files")
    graph = Planetoid(root=str(data), name="Cora", split="public")[0]
    assert tuple(graph.x.shape) == (2708, 1433)
    assert tuple(graph.edge_index.shape) == (2, 10556)
    masks = [graph.train_mask, graph.val_mask, graph.test_mask]
    assert [int(m.sum()) for m in masks] == [140, 500, 1000]
    assert (sum(m.to(torch.int) for m in masks) <= 1).all()
    return graph.to(device)


def fit(graph, cfg, seed, epochs, keep_state=False):
    torch.manual_seed(seed)
    random.seed(seed)
    model = NodeModel(cfg).to(graph.x.device)
    if cfg["optimizer"] == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], momentum=cfg["momentum"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    x, e = get_features(graph, cfg), graph.edge_index
    train, val = graph.train_mask, graph.val_mask
    train_y, val_y = graph.y[train], graph.y[val]
    val_corrects, losses = [], []
    best_epoch, best_val, best_state = 0, -1, None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x, e)
        loss = F.cross_entropy(logits[train], train_y)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            val_correct = int((model(x, e)[val].argmax(dim=-1) == val_y).sum())
        val_corrects.append(val_correct)
        if val_correct > best_val:
            best_epoch, best_val = epoch, val_correct
            if keep_state:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elapsed = time.perf_counter() - started
    if not torch.isfinite(torch.stack(losses)).all():
        raise RuntimeError(f"Non-finite loss in {cfg['family']} seed {seed}")
    return {"seed": seed, "best_epoch": best_epoch, "val_correct": best_val,
            "val_pct": best_val / 5, "train_seconds": elapsed,
            "loss_first": float(losses[0]), "loss_last": float(losses[-1]),
            "val_corrects": val_corrects}, best_state


def cfg(family, hidden, dropout, *, lr=.01, wd=.0005, inp=0., norm=True, K=10, alpha=.1):
    z = dict(family=family, hidden=hidden, dropout=dropout, input_dropout=inp,
             input_normalize=norm, lr=lr, wd=wd, optimizer="adam")
    if family == "appnp":
        z.update(K=K, alpha=alpha)
    return z


def get_grid(family, round_id, base=None):
    if round_id == "base":
        return [cfg(family, h, d) for h in (16, 64) for d in (.1, .5)]
    h = base["hidden"]
    # Same number of admissible candidate configurations for each family.
    if family == "gcn":
        return [cfg(family, h, .5, inp=.5, norm=n, wd=w) for n,w in
                [(True,.0005),(False,.0005),(False,.002),(True,.00005)]]
    return [
        cfg(family, h, .5, inp=.5, norm=True, K=10, alpha=.1),
        cfg(family, h, .5, inp=.5, norm=False, K=10, alpha=.1),
        cfg(family, h, .5, inp=.5, norm=False, K=20, alpha=.1),
        cfg(family, h, .5, inp=.5, norm=True, K=20, alpha=.2, wd=.00005),
    ]


def rank(candidates):
    return sorted(candidates, key=lambda z: (-sum(s["val_correct"] for s in z["runs"]),
                                               z["config"]["hidden"], z["index"]))


def tune(graph, protocol, out, base=None):
    families = {}
    if not base:
        stats, _ = fit(graph, protocol["reference_baseline"], 6100, protocol["max_epochs"])
        save_json(out / "reference_replay_val.json", stats)
    round_id = "extend" if base else "base"
    for family in ("gcn", "appnp"):
        old = base[family] if base else []
        grid = get_grid(family, round_id, old[0]["config"] if old else None)
        new = list(old)
        for index, c in enumerate(grid, start=len(old)):
            runs = []
            for seed in protocol["development_seeds"]:
                result, _ = fit(graph, c, seed, protocol["max_epochs"])
                runs.append(result)
                print(round_id, family, index, seed, result["val_pct"], flush=True)
            row = {"config": c, "index": index, "runs": runs, "val_mean_pct": statistics.mean(x["val_pct"] for x in runs)}
            save_json(out / f"{family}-{index}.json", row)
            new.append(row)
        families[family] = rank(new)
    save_json(out / "ranking.json", families)


def diagnostics(graph, cfg, state):
    model = NodeModel(cfg).to(graph.x.device)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        h = model.predict(get_features(graph, cfg), graph.edge_index)
        e, w = gcn_norm(graph.edge_index, None, graph.num_nodes, False, True, "source_to_target", h.dtype)
        src, dst = e
        def propagate(z):
            return torch.zeros_like(z).index_add_(0, dst, w[:, None] * z[src])
        rows = []
        val_y = graph.y[graph.val_mask]
        for alpha in (0., cfg["alpha"]):
            z = h
            for k in range(51):
                if k in (0, 2, 5, 10, 20, 50):
                    energy = float((z * (z - propagate(z))).sum() / z.square().sum().clamp_min(1e-12))
                    correct = int((z[graph.val_mask].argmax(dim=1) == val_y).sum())
                    rows.append({"alpha": alpha, "K": k, "energy": energy, "val_correct": correct,
                                 "val_pct": correct / 5})
                z = (1 - alpha) * propagate(z) + alpha * h
    return rows


def confirm(graph, protocol, out, ranking, ranking_sha, protocol_sha):
    best_gcn = ranking["gcn"][0]["config"]
    best = ranking["appnp"][0]["config"]
    mlp = {**best, "family": "mlp"}
    pure = {**best, "alpha": 0.}
    variants = {"gcn": best_gcn, "mlp": mlp, "pure": pure, "appnp": best}
    freeze = {"ranking_sha256": ranking_sha, "protocol_sha256": protocol_sha,
              "configs": variants, "seeds": protocol["confirmation_seeds"], "runs": [],
              "test_evaluated": False}
    dirs = out / "checkpoints"
    dirs.mkdir()
    curves = []
    for label, cfg in variants.items():
        for seed in protocol["confirmation_seeds"]:
            stats, state = fit(graph, cfg, seed, protocol["max_epochs"], keep_state=True)
            f = dirs / f"{label}-{seed}.pt"
            torch.save(state, f)
            freeze["runs"].append({"label": label, "checkpoint": f.relative_to(out).as_posix(),
                                   "checkpoint_sha256": sha(f), **stats})
            print("confirm", label, seed, stats["val_pct"], flush=True)
            if label == "appnp":
                curves.extend({"seed": seed, **x} for x in diagnostics(graph, cfg, state))
    save_json(out / "propagation_validation.json", curves)
    save_json(out / "freeze.json", freeze)


def score(graph, protocol, freeze_path, freeze_hash, out):
    if sha(freeze_path) != freeze_hash:
        raise ValueError("Freeze SHA256 mismatch")
    freeze = load_json(freeze_path)
    if freeze["protocol_sha256"] != sha(Path(__file__).with_name("protocol.json")) or freeze["test_evaluated"]:
        raise ValueError("Wrong protocol or checkpoint stage")
    labels = ("gcn","mlp","pure","appnp")
    seeds = protocol["confirmation_seeds"]
    keys = [(x["label"],x["seed"]) for x in freeze["runs"]]
    assert set(keys) == {(a,b) for a in labels for b in seeds} and len(keys) == len(labels)*len(seeds)
    for x in freeze["runs"]:
        p = freeze_path.parent / x["checkpoint"]
        if sha(p) != x["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint: {p}")
    # This is the only stage that evaluates held-out labels.
    test = graph.test_mask
    test_y = graph.y[test]
    rows = []
    for r in freeze["runs"]:
        model = NodeModel(freeze["configs"][r["label"]]).to(graph.x.device)
        state = torch.load(freeze_path.parent / r["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        with torch.no_grad():
            x = get_features(graph, freeze["configs"][r["label"]])
            correct = int((model(x, graph.edge_index)[test].argmax(dim=1) == test_y).sum())
        rows.append({k:r[k] for k in ("label","seed","best_epoch","val_pct")} | {"test_correct":correct,"test_pct":correct/10})
    table = {}
    for label in labels:
        vals = [x["test_pct"] for x in rows if x["label"] == label]
        table[label] = {"mean_pct":statistics.mean(vals), "sd_pct":statistics.stdev(vals)}
    scores = {(x["label"],x["seed"]):x["test_pct"] for x in rows}
    pair = [round(scores["appnp",s] - scores["gcn",s], 6) for s in seeds]
    gain = statistics.mean(pair)
    gate = protocol["test_gate"]
    passed = (table["appnp"]["mean_pct"] >= gate["candidate_mean_pct_at_least"] and
              gain >= gate["paired_improvement_pp_at_least"])
    save_json(out / "heldout.json", {"freeze_sha256":freeze_hash,"rows":rows,"table":table,"paired_gain_pp":pair,
                                    "mean_gain_pp":gain,"test_gate":gate,"passed":passed})
    print(json.dumps({"table":table,"mean_gain_pp":gain,"passed":passed}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot","base","extend","confirm","score"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu","cuda"], required=True)
    p.add_argument("--previous", type=Path)
    p.add_argument("--freeze-sha")
    a = p.parse_args()
    protocol_path = Path(__file__).with_name("protocol.json")
    protocol = load_json(protocol_path)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.device == "cuda":
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    graph = read_graph(a.data, a.device)
    a.out.mkdir(parents=False)
    save_json(a.out / "run.json", {"job_id":os.environ.get("SLURM_JOB_ID"),"stage":a.stage,"host":platform.node(),
                                  "device":a.device,"accelerator":torch.cuda.get_device_name() if a.device=="cuda" else None,
                                  "torch":torch.__version__,"code_sha256":sha(__file__),"protocol_sha256":sha(protocol_path)})
    if a.stage == "pilot":
        for family in ("gcn", "appnp"):
            result, _ = fit(graph, cfg(family,16,.1),6100,protocol["max_epochs"])
            save_json(a.out / (family + ".json"),result)
            print(family, result["best_epoch"], result["val_pct"], result["train_seconds"])
    elif a.stage == "base":
        tune(graph, protocol, a.out)
    elif a.stage == "extend":
        tune(graph, protocol, a.out, load_json(a.previous))
    elif a.stage == "confirm":
        confirm(graph, protocol, a.out, load_json(a.previous),sha(a.previous),sha(protocol_path))
    else:
        score(graph, protocol,a.previous,a.freeze_sha,a.out)
    print("CORA_STAGE_OK", a.stage, flush=True)


if __name__ == "__main__":
    main()
