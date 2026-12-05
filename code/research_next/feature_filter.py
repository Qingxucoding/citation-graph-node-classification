"""Screen pre-classification graph filters without inspecting reservation labels."""
import argparse
import os
from pathlib import Path
from statistics import mean, stdev

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import APPNP

import run as core
from masked import DEV_SPLITS, reassign

PROTOCOL = Path(__file__).with_name("FEATURE_FILTER_PROTOCOL.md")
SETTINGS = ((2,.10,.00,0,64), (4,.10,.35,0,64), (8,.15,.35,0,128),
            (4,.15,.35,6,64), (2,.10,.35,10,64), (8,.10,.50,6,128))
FAMILIES = ("gcn", "appnp", "gcnii", "filtered")


@torch.no_grad()
def features(x, S, cfg):
    y = x
    for _ in range(cfg["steps"]):
        y = (1.-cfg["restart"])*torch.sparse.mm(S,y)+cfg["restart"]*x
    exponent = cfg["exponent"]
    if exponent:
        sd = y.std(0,unbiased=False).clamp_min(1e-3)
        y = y * sd.pow(-exponent)
    if cfg["steps"] or exponent:
        scale = torch.linalg.vector_norm(x,dim=1,keepdim=True).mean()
        y = F.normalize(y,dim=1)*scale
    assert torch.isfinite(y).all()
    return y


class Filtered(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.encoder=nn.Sequential(nn.Dropout(c["input_dropout"]),nn.Linear(1433,c["hidden"]),
            nn.ReLU(),nn.Dropout(c["dropout"]),nn.Linear(c["hidden"],7))
        self.output=APPNP(c["out_steps"],.15,cached=True) if c["out_steps"] else None

    def forward(self,x,e):
        z=self.encoder(x)
        return z if self.output is None else self.output(z,e)


def build(c,d,S):
    if c["family"] != "filtered":
        return core.make(c,d,S)
    x=features(core.get_features(d,{"input_normalize":True}),S,c)
    return Filtered(c).to(x.device),x,d.edge_index


def gate(gains, require_each):
    return round(mean(gains),8)>=2. and (not require_each or min(gains)>=0.)


def configs(rank,adaptive):
    result={}
    for f in FAMILIES[:3]:
        options=[q["config"] for q in rank[f]]
        if f in ("gcn","appnp"):
            options.insert(0,adaptive["winners"][f]["config"])
        items=[]
        for c in options:
            if c not in items:
                items.append(c)
        assert len(items)>=6
        result[f]=items[:6]
    result["filtered"]=[dict(family="filtered",steps=k,restart=r,exponent=e,out_steps=o,
                      hidden=h,lr=.01,wd=.0005,dropout=.5,input_dropout=.5)
                      for k,r,e,o,h in SETTINGS]
    return result


def fit(d,S,c,seed,p):
    if c["family"]!="filtered":
        row,state=core.fit(d,S,c,seed,p,keep=True)
        m,x,e=build(c,d,S)
        m.load_state_dict(state,strict=True)
        m.eval()
        with torch.no_grad():
            return row,m(x,e).argmax(1).cpu()
    torch.manual_seed(seed)
    m,x,edges=build(c,d,S)
    tr,va=torch.where(d.train_mask)[0],torch.where(d.val_mask)[0]
    opt=torch.optim.Adam(m.parameters(),lr=c["lr"],weight_decay=c["wd"])
    best=-1
    trace=[]
    for epoch in range(1,p["max_epochs"]+1):
        m.train()
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x,edges)[tr],d.y[tr])
        loss.backward()
        opt.step()
        if epoch%p["eval_every"]==0:
            assert torch.isfinite(loss)
            m.eval()
            with torch.no_grad():
                z=m(x,edges).argmax(1)
                n=int((z[va]==d.y[va]).sum())
            trace.append([epoch,n,float(loss.detach())])
            if n>best:
                best,step,pred=n,epoch,z.cpu()
            if epoch>=p["min_epochs"] and epoch-step>=p["patience"]:
                break
    return dict(seed=seed,val_correct=best,val_pct=best/5,epoch=step,trace=trace),pred


def dev(a,p):
    d,S,_=core.context(p)
    folds=[d]+[reassign(d,k) for k in DEV_SPLITS]
    grid=configs(core.load_json(a.previous),core.load_json(a.adaptive))
    ranks={}
    for f,items in grid.items():
        rows=[]
        for i,c in enumerate(items):
            rr=[fit(df,S,c,6380,p)[0] for df in folds]
            row=dict(id=i,config=c,runs=rr,pcts=[r["val_pct"] for r in rr])
            rows.append(row)
            core.save_json(a.out/f"{f}-{i}.json",row)
            print(f,i,row["pcts"],flush=True)
        ranks[f]=sorted(rows,key=lambda r:(-sum(x["val_correct"] for x in r["runs"]),r["id"]))
    c=ranks["filtered"][0]["config"]
    abl={}
    for f,override in (("no_input_filter",dict(steps=0)),("no_column_scale",dict(exponent=0.)),
                       ("no_output_filter",dict(out_steps=0))):
        cm=c|override
        if cm!=c:
            abl[f]=[fit(df,S,cm,6380,p)[0] for df in folds]
            print("ablation",f,[q["val_pct"] for q in abl[f]],flush=True)
    diffs=[round(x-y,8) for x,y in zip(ranks["filtered"][0]["pcts"],ranks["gcn"][0]["pcts"],strict=True)]
    q=dict(stage="grid",ranks=ranks,ablation=abl,diffs_pp=diffs,mean_pp=mean(diffs),admitted=gate(diffs,True),
           protocol_sha=core.sha(PROTOCOL),code_sha=core.sha(__file__),holdout_evaluated=False,
           masks_sha=core.sha(Path("results/next_masks.json")))
    core.save_json(a.out/"ranking.json",q)
    print("FEATURE_FILTER_OK grid",diffs,q["admitted"],flush=True)


def verify(a):
    assert core.sha(a.previous)==a.sha
    q=core.load_json(a.previous)
    assert q["admitted"] and not q["holdout_evaluated"]
    assert q["protocol_sha"]==core.sha(PROTOCOL) and q["code_sha"]==core.sha(__file__)
    assert q["masks_sha"]==core.sha(Path("results/next_masks.json"))
    return q


def confirm(a,p):
    q=verify(a)
    assert q["stage"]=="grid"
    d,S,_=core.context(p)
    configs={f:q["ranks"][f][0]["config"] for f in FAMILIES}
    out=a.out/"predictions"
    out.mkdir()
    records=[]
    for seed in p["confirmation_seeds"]:
        z,stats={},{}
        for f,c in configs.items():
            stats[f],z[f]=fit(d,S,c,seed,p)
        file=out/f"{seed}.pt"
        torch.save(z,file)
        records.append(dict(seed=seed,stats=stats,path=file.relative_to(a.out).as_posix(),sha=core.sha(file)))
        print("confirm",seed,{f:r["val_pct"] for f,r in stats.items()},flush=True)
    delta=[r["stats"]["filtered"]["val_pct"]-r["stats"]["gcn"]["val_pct"] for r in records]
    lock=dict(stage="confirm",configs=configs,records=records,mean_pp=mean(delta),admitted=gate(delta,False),
              protocol_sha=core.sha(PROTOCOL),code_sha=core.sha(__file__),holdout_evaluated=False,
              masks_sha=core.sha(Path("results/next_masks.json")),development_sha=a.sha)
    core.save_json(a.out/"freeze.json",lock)
    print("FEATURE_FILTER_OK confirm",lock["mean_pp"],lock["admitted"],flush=True)


def score(a,p):
    q=verify(a)
    assert q["stage"]=="confirm"
    release=Path("logs/next-B-release.sha256")
    assert release.read_text(encoding="utf-8").split()[0]==a.sha
    assert [r["seed"] for r in q["records"]]==p["confirmation_seeds"]
    for r in q["records"]:
        assert core.sha(a.previous.parent/r["path"])==r["sha"]
    d,_,split=core.context(p,"B")
    idx=torch.as_tensor(split["B"])
    labels=d.y.cpu()[idx]
    assert len(idx)==p["reserve_size"] and ((labels>=0)&(labels<7)).all()
    counts={f:[] for f in FAMILIES}
    for r in q["records"]:
        z=torch.load(a.previous.parent/r["path"],weights_only=True,map_location="cpu")
        for f in counts:
            counts[f].append(int((labels==z[f][idx]).sum()))
    n=len(idx)
    pair=[x-y for x,y in zip(counts["filtered"],counts["gcn"],strict=True)]
    numer=100*sum(pair)
    denom=n*len(pair)
    core.save_json(a.out/"heldout.json",dict(cohort="B",n=n,gate_pp=p["gate_pp"],gain_pp=numer/denom,
        freeze_sha256=a.sha,passed=numer>=p["gate_pp"]*denom,counts=counts,
        paired_gain_pp=[100*z/n for z in pair],
        metrics={f:dict(mean_pct=100*mean(v)/n,sd_pp=100*stdev(v)/n) for f,v in counts.items()}))
    print("FEATURE_FILTER_OK score",numer/denom,numer>=p["gate_pp"]*denom,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("grid","confirm","score"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--adaptive",type=Path)
    parser.add_argument("--sha")
    a=parser.parse_args()
    p=core.load_json(core.PROTOCOL_PATH)
    p.update(max_epochs=400,eval_every=10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    a.out.mkdir()
    core.save_json(a.out/"run.json",dict(stage=a.stage,job=os.environ.get("SLURM_JOB_ID"),
        engine=torch.cuda.get_device_name(),torch=torch.__version__,code_sha=core.sha(__file__),
        protocol_sha=core.sha(PROTOCOL),previous_sha=core.sha(a.previous),
        adaptive_sha=core.sha(a.adaptive) if a.adaptive else None))
    {"grid":dev,"confirm":confirm,"score":score}[a.stage](a,p)


if __name__=="__main__":
    main()
