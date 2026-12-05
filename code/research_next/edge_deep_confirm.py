"""Reproduce the selected edge objective and score only the frozen B predictions."""
import argparse
import os
from unittest.mock import patch
from pathlib import Path
from statistics import mean, stdev

import torch

import edge_aux
import edge_deep
import run as core

MASK = Path("results/next_masks.json")
REG = Path("logs/next-edge-deep-confirm-registration.sha256")
FAMILIES = ("gcn", "appnp", "gcnii", "reconstruct", "none", "rewired")


def fit(d, S, config, seed, p, pools, mode):
    va = torch.where(d.val_mask)[0]
    captured = {"correct": -1, "calls": 0}
    original_make = core.make

    def observe(model, _inputs, logits):
        if model.training:
            return
        captured["calls"] += 1
        pred = logits.argmax(1)
        correct = int((pred[va] == d.y[va]).sum())
        if correct > captured["correct"]:
            captured.update(correct=correct, pred=pred.cpu(),
                            epoch=captured["calls"] * p["eval_every"],
                            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})

    def make_with_capture(*args):
        model, x, adj = original_make(*args)
        model.register_forward_hook(observe)
        return model, x, adj

    with patch.object(core, "make", make_with_capture):
        stats = edge_deep.fit(d, S, config, seed, p, pools, mode)
    assert (captured["correct"], captured["epoch"], captured["calls"]) == (
        stats["val_correct"], stats["epoch"], len(stats["trace"]))
    model, x, adj = original_make(config, d, S)
    model.load_state_dict(captured["state"], strict=True)
    model.eval()
    with torch.no_grad():
        replay = model(x, adj).argmax(1).cpu()
    assert torch.equal(replay, captured["pred"])
    return stats, captured["pred"], captured["state"]


def confirm(a,p):
    assert not Path("logs/next-B-release.sha256").exists()
    q=core.load_json(a.previous)
    assert core.sha(a.previous)==a.sha and q["stage"]=="mechanism"
    assert not q["holdout_evaluated"] and q["masks_sha"]==core.sha(MASK)
    assert q["protocol_sha"]==core.sha(edge_deep.PROTOCOL)
    assert q["code_sha"]==core.sha(edge_deep.__file__)
    diffs,avgs,admit=edge_aux.compare(q["ranks"],q["controls"])
    assert q["diffs_pp"]==diffs and q["mean_pp"]==avgs and q["admitted"]==admit and admit
    configs={f:r[0]["config"] for f,r in q["ranks"].items()}
    configs.update({f:configs["reconstruct"] for f in ("none","rewired")})
    d,S,_=core.context(p)
    assert (d.y[~(d.train_mask|d.val_mask)]==-999).all()
    pools,graph=edge_aux.graph_pairs(d.edge_index,d.num_nodes)
    assert graph==q["graph"]
    # This repeats the registered trainer; compare validation output within the same fit.
    c=configs["reconstruct"]
    new=fit(d,S,c,edge_aux.GRID_SEED,p,pools,"real")[0]
    core.save_json(a.out/"replay.json",dict(seed=edge_aux.GRID_SEED,matched=True,
        expected_grid_correct=q["ranks"]["reconstruct"][0]["runs"][0]["val_correct"],
        current_correct=new["val_correct"],current_epoch=new["epoch"]))
    (a.out/"predictions").mkdir()
    (a.out/"checkpoints").mkdir()
    va=d.val_mask.cpu()
    y=d.y.cpu()
    runs=[]
    for seed in p["confirmation_seeds"]:
        pred, stats, models={}, {}, {}
        for f in FAMILIES:
            c=configs[f]
            if f in edge_aux.REFS:
                s,state=core.fit(d,S,c,seed,p,keep=True)
                m,x,edges=core.make(c,d,S)
                m.load_state_dict(state,strict=True)
                m.eval()
                with torch.no_grad():
                    z=m(x,edges).argmax(1).cpu()
            else:
                s,z,state=fit(d,S,c,seed,p,pools,"real" if f=="reconstruct" else f)
            assert tuple(z.shape)==(d.num_nodes,) and int((z[va]==y[va]).sum())==s["val_correct"]
            ck=a.out/"checkpoints"/f"{f}-{seed}.pt"
            torch.save(state,ck)
            models[f]=dict(path=ck.relative_to(a.out).as_posix(),sha=core.sha(ck))
            pred[f]=z
            stats[f]=s
            print("trained",seed,f,s["val_pct"],s["epoch"],flush=True)
        path=a.out/"predictions"/f"{seed}.pt"
        torch.save(pred,path)
        runs.append(dict(seed=seed,stats=stats,path=path.relative_to(a.out).as_posix(),sha=core.sha(path),
                         checkpoints=models))
    delta=[(r["stats"]["reconstruct"]["val_correct"]-r["stats"]["gcn"]["val_correct"])/5 for r in runs]
    lock=dict(stage="confirm",configs=configs,records=runs,mean_pp=mean(delta),
              admitted=sum(round(5*v) for v in delta)>=10*len(delta),holdout_evaluated=False,
              masks_sha=core.sha(MASK),protocol_sha=core.sha(edge_deep.PROTOCOL),
              code_sha=core.sha(__file__),registration_sha=core.sha(REG),development_sha=a.sha)
    core.save_json(a.out/"freeze.json",lock)
    print("EDGE_DEEP_CONFIRM_OK",lock["mean_pp"],lock["admitted"],flush=True)


def score(a,p):
    assert core.sha(a.previous)==a.sha
    q=core.load_json(a.previous)
    assert q["stage"]=="confirm" and q["admitted"] and not q["holdout_evaluated"]
    assert q["masks_sha"]==core.sha(MASK) and q["registration_sha"]==core.sha(REG)
    assert q["protocol_sha"]==core.sha(edge_deep.PROTOCOL) and q["code_sha"]==core.sha(__file__)
    assert [r["seed"] for r in q["records"]]==p["confirmation_seeds"]
    gain=sum(r["stats"]["reconstruct"]["val_correct"]-r["stats"]["gcn"]["val_correct"] for r in q["records"])
    assert gain>=10*len(q["records"])
    assert set(q["configs"])==set(FAMILIES)
    stored=[]
    for r in q["records"]:
        assert core.sha(a.previous.parent/r["path"])==r["sha"]
        assert set(r["checkpoints"])==set(FAMILIES)
        for c in r["checkpoints"].values():
            assert core.sha(a.previous.parent/c["path"])==c["sha"]
        z=torch.load(a.previous.parent/r["path"],weights_only=True,map_location="cpu")
        assert set(z)==set(FAMILIES)
        assert all(t.shape==(2708,) and t.dtype==torch.long and bool(((t>=0)&(t<7)).all()) for t in z.values())
        stored.append(z)
    release=Path("logs/next-B-release.sha256")
    # The exclusive write is the persistent single-use transaction boundary.
    with release.open("x",encoding="utf-8") as f:
        f.write(f"{a.sha}  {a.previous.as_posix()}\n")
        f.write(f"{core.sha(MASK)}  {MASK.as_posix()}\n")
        f.write(f"{core.sha(REG)}  {REG.as_posix()}\n")
        f.flush()
        os.fsync(f.fileno())
    d,_,split=core.context(p,"B")
    ids=torch.as_tensor(split["B"])
    assert len(ids)==p["reserve_size"]
    y=d.y.cpu()[ids]
    assert bool(((y>=0)&(y<7)).all())
    counts={f:[int((z[f][ids]==y).sum()) for z in stored] for f in FAMILIES}
    pairs=[a-b for a,b in zip(counts["reconstruct"],counts["gcn"],strict=True)]
    n=len(ids)
    num, den=100*sum(pairs), n*len(pairs)
    result=dict(cohort="B",n=n,gate_pp=p["gate_pp"],gain_pp=num/den,passed=num>=p["gate_pp"]*den,
                counts=counts,seeds=p["confirmation_seeds"],freeze_sha256=a.sha,
                paired_gain_pp=[100*z/n for z in pairs],
                metrics={f:dict(mean_pct=100*mean(vals)/n,sd_pp=100*stdev(vals)/n) for f,vals in counts.items()})
    core.save_json(a.out/"heldout.json",result)
    print("EDGE_DEEP_SCORE_OK",result["gain_pp"],result["passed"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("confirm","score"))
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--sha",required=True)
    a=parser.parse_args()
    p=core.load_json(core.PROTOCOL_PATH)
    p.update(max_epochs=400,eval_every=10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    a.out.mkdir()
    core.save_json(a.out/"run.json",dict(stage=a.stage,job=os.environ.get("SLURM_JOB_ID"),
        engine=torch.cuda.get_device_name(),torch=torch.__version__,code_sha=core.sha(__file__),
        registration_sha=core.sha(REG),protocol_sha=core.sha(edge_deep.PROTOCOL),previous_sha=a.sha))
    (confirm if a.stage=="confirm" else score)(a,p)


if __name__=="__main__":
    main()
