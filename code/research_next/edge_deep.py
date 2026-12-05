"""Reconstruct citations from the projected initial GCNII representation."""

import argparse
import os
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import edge_aux
from masked import DEV_SPLITS, reassign
import run as core

PROTOCOL = Path(__file__).with_name("EDGE_DEEP_PROTOCOL.md")
STAGES = ("grid", "mechanism")


def fit(d, S, config, seed, p, pools, mode="real"):
    torch.manual_seed(seed)
    m, x, _ = core.make(config, d, S)
    opt = torch.optim.Adam([
        dict(params=m.convs.parameters(), weight_decay=config["conv_wd"]),
        dict(params=m.lins.parameters(), weight_decay=config["wd"]),
    ], lr=config["lr"])
    tr, va = (torch.where(mask)[0] for mask in (d.train_mask, d.val_mask))
    gen = torch.Generator().manual_seed(seed+50000)
    best = -1
    log = []
    for ep in range(1, p["max_epochs"] + 1):
        m.train()
        opt.zero_grad(set_to_none=True)
        if mode == "none":
            logits = m(x, S)
        else:
            logits, states = m(x, S, trace=True)
            h = F.normalize(states[0], dim=-1)
        loss = F.cross_entropy(logits[tr], d.y[tr])
        aux = None
        if mode != "none":
            pos = pools[0 if mode == "real" else 1]
            neg = pools[2]
            pairs = [
                pool[torch.randint(len(pool), (1024,), generator=gen)].to(x.device)
                for pool in (pos, neg)
            ]
            a, b = [5*((h[pair[:, 0]]*h[pair[:, 1]]).sum(-1)-.5) for pair in pairs]
            aux = (F.softplus(-a).mean()+F.softplus(b).mean())/2
            loss = loss + config["aux_weight"]*aux
        loss.backward()
        opt.step()
        if ep % p["eval_every"] == 0:
            assert bool(torch.isfinite(loss))
            m.eval()
            with torch.no_grad():
                correct = int((m(x, S)[va].argmax(1) == d.y[va]).sum())
            log.append([ep, correct, float(loss.detach()), float(aux.detach()) if aux is not None else None])
            if correct > best:
                best, step = correct, ep
            if ep >= p["min_epochs"] and ep-step >= p["patience"]:
                break
    return dict(seed=seed, val_correct=best, val_pct=best/5, epoch=step, trace=log)


def grid(a, p, folds, S, pools, graph):
    source = core.load_json(a.previous)
    assert source["stage"] == "grid" and not source["holdout_evaluated"]
    assert graph == source["graph"]
    refs = {f:source["ranks"][f] for f in edge_aux.REFS}
    for rows in refs.values():
        assert len(rows) == 6 and all(
            [run["seed"] for run in r["runs"]] == [edge_aux.GRID_SEED] * 3 for r in rows
        )
    configs = [r["config"] | {"aux_weight":w} for r in refs["gcnii"][:3] for w in (.10,.35)]
    rows = []
    for i, config in enumerate(configs):
        runs = [fit(d, S, config, edge_aux.GRID_SEED, p, pools) for d in folds]
        row = dict(id=i, config=config, runs=runs, accuracy=[r["val_pct"] for r in runs])
        core.save_json(a.out/f"deep-{i}.json", row)
        rows.append(row)
        print("candidate", i, row["accuracy"], flush=True)
    refs["reconstruct"] = sorted(rows, key=lambda row:(
        -sum(r["val_correct"] for r in row["runs"]), row["id"]))
    q = dict(stage="grid", ranks=refs, graph=graph, previous_sha=core.sha(a.previous),
             protocol_sha=core.sha(PROTOCOL), code_sha=core.sha(__file__),
             masks_sha=core.sha(edge_aux.MASKS), holdout_evaluated=False)
    core.save_json(a.out/"ranking.json", q)
    print("EDGE_DEEP_OK grid", refs["reconstruct"][0]["id"], flush=True)


def mechanism(a, p, folds, S, pools, graph):
    assert core.sha(a.previous) == a.sha
    q = core.load_json(a.previous)
    assert q["stage"] == "grid" and not q["holdout_evaluated"] and q["graph"] == graph
    assert q["protocol_sha"] == core.sha(PROTOCOL) and q["code_sha"] == core.sha(__file__)
    assert q["masks_sha"] == core.sha(edge_aux.MASKS)
    ranks = q["ranks"]
    c = ranks["reconstruct"][0]["config"]
    controls = {}
    for mode in ("none","rewired"):
        controls[mode] = [fit(d, S, c, edge_aux.GRID_SEED, p, pools, mode) for d in folds]
        print(mode, [r["val_pct"] for r in controls[mode]], flush=True)
    diffs, avgs, admit = edge_aux.compare(ranks, controls)
    core.save_json(a.out/"ranking.json", q | dict(stage="mechanism", controls=controls,
        diffs_pp=diffs, mean_pp=avgs, admitted=admit, development_sha=a.sha))
    print("EDGE_DEEP_OK mechanism", avgs, admit, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha")
    a = parser.parse_args()
    p = core.load_json(core.PROTOCOL_PATH)
    p.update(max_epochs=400,eval_every=10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    edge_aux.smoke()
    d, S, _ = core.context(p)
    folds = [d]+[reassign(d,k) for k in DEV_SPLITS]
    pools, graph = edge_aux.graph_pairs(d.edge_index,d.num_nodes)
    a.out.mkdir()
    core.save_json(a.out/"run.json",dict(stage=a.stage,job=os.environ.get("SLURM_JOB_ID"),
        engine=torch.cuda.get_device_name(),torch=torch.__version__,smoke=True,
        protocol_sha=core.sha(PROTOCOL),code_sha=core.sha(__file__),previous_sha=core.sha(a.previous)))
    {"grid":grid,"mechanism":mechanism}[a.stage](a,p,folds,S,pools,graph)


if __name__ == "__main__":
    main()
