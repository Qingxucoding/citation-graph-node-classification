"""Prerecorded GCNII experimental stages with two reserved Cora node cohorts."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCN2Conv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_torch_csr_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research_v1"))
from train import NodeModel, cfg as simple_cfg, get_features, load_json, save_json, sha

PROTOCOL_PATH = Path(__file__).with_name("protocol.json")
FAMILIES = ("gcn", "appnp", "gcnii")


def deep_cfg(depth, hidden=64, drop=.6, alpha=.1, theta=.5, conv_wd=.01, lr=.01):
    return dict(family="gcnii", depth=depth, hidden=hidden, dropout=drop, alpha=alpha,
                theta=theta, conv_wd=conv_wd, lr=lr, wd=.0005, input_normalize=True)


def config_grid(family):
    if family == "gcn":
        return [simple_cfg(family,h,d,inp=d,norm=n,wd=w) for h,d,n,w in
                [(64,.5,True,.0005),(16,.5,True,.0005),(64,.6,True,.0005),
                 (64,.5,True,.002),(64,.5,False,.0005),(128,.5,True,.0005)]]
    if family == "appnp":
        return [simple_cfg(family,h,d,inp=d,K=k,alpha=a) for h,d,k,a in
                [(16,.5,10,.1),(64,.5,10,.1),(16,.5,20,.1),
                 (64,.5,20,.1),(64,.6,10,.1),(16,.5,10,.2)]]
    return [deep_cfg(16),deep_cfg(32),deep_cfg(64),deep_cfg(32,alpha=.2),
            deep_cfg(64,alpha=.2),deep_cfg(32,theta=1.)]


def extension(family, winner):
    if family == "gcn":
        return [winner | dict(hidden=h, dropout=d, input_dropout=d, wd=w) for h,d,w in
                [(32,.5,.0005),(64,.7,.0005),(128,.6,.0005),(64,.5,.0002)]]
    if family == "appnp":
        return [winner | dict(hidden=h, K=k, alpha=a, dropout=d, input_dropout=d) for h,k,a,d in
                [(32,20,.1,.5),(64,32,.1,.6),(32,10,.05,.5),(64,20,.2,.5)]]
    return [winner | z for z in [dict(hidden=128,dropout=.65),dict(hidden=96,dropout=.7,conv_wd=.005),
              dict(depth=48,alpha=.08,theta=.75,conv_wd=.005),dict(dropout=.5,conv_wd=.005)]]


class DeepGCN(nn.Module):
    def __init__(self,c):
        super().__init__()
        h=c["hidden"]
        self.lins=nn.ModuleList([nn.Linear(1433,h),nn.Linear(h,7)])
        self.convs=nn.ModuleList([GCN2Conv(h,c["alpha"],c["theta"],l+1,True,normalize=False)
                                 for l in range(c["depth"])])
        self.dp=c["dropout"]
    def forward(self,x,adj, trace=False):
        drop=lambda z:F.dropout(z,self.dp,self.training)
        x=x0=self.lins[0](drop(x)).relu()
        layers={0:x0} if trace else None
        for i,f in enumerate(self.convs,1):
            x=f(drop(x),x0,adj).relu()
            if trace and (i in (1,2,4,8,16,32,48,64) or i==len(self.convs)):
                layers[i]=x
        return (self.lins[1](drop(x)),layers) if trace else self.lins[1](drop(x))


def context(p,cohort=None):
    for tag in ("x","tx","allx","y","ty","ally","graph","test.index"):
        if not Path(f"inputs/Cora/raw/ind.cora.{tag}").is_file():
            raise FileNotFoundError("Missing local raw Cora")
    d=Planetoid(root="inputs",name="Cora",split="public")[0]
    assert d.x.shape==(2708,1433) and d.edge_index.shape==(2,10556)
    masks=[d.train_mask,d.val_mask,d.test_mask]
    assert [int(m.sum()) for m in masks]==[140,500,1000]
    assert (sum(m.int() for m in masks)<=1).all()
    ids=torch.where(~(masks[0]|masks[1]|masks[2]))[0].numpy()
    shuffled=np.random.default_rng(p["cohort_seed"]).permutation(ids)
    split={"A":sorted(map(int,shuffled[:p["primary_size"]])),
           "B":sorted(map(int,shuffled[p["primary_size"]:]))}
    assert len(split["B"])==p["reserve_size"]
    splits_path=Path("results/next_masks.json")
    if splits_path.exists():
        assert load_json(splits_path)==split
    else:
        save_json(splits_path,split)
    eligible=(d.train_mask|d.val_mask).clone()
    if cohort:
        eligible[split[cohort]]=True
    class_labels=torch.full_like(d.y,-999)
    class_labels[eligible]=d.y[eligible]
    d.y=class_labels
    d=d.to("cuda")
    e,w=gcn_norm(d.edge_index,None,d.num_nodes,False,True,"source_to_target",d.x.dtype)
    S=to_torch_csr_tensor(e.flip(0),w,size=(d.num_nodes,d.num_nodes))
    expect_labels=int(d.train_mask.sum()+d.val_mask.sum())+(len(split[cohort]) if cohort else 0)
    assert int((d.y!=-999).sum())==expect_labels
    return d,S,split


def parity(d,S):
    e,w=gcn_norm(d.edge_index,None,d.num_nodes,False,True,"source_to_target",d.x.dtype)
    layer=GCN2Conv(4,.1,.5,2,normalize=False).to("cuda")
    x=torch.arange(4*d.num_nodes,device="cuda").view(-1,4).float()/50000
    x=x.clone().requires_grad_(True)
    x0=x * 1.12
    native=layer(x,x0,S)
    via_edges=layer(x,x0,e,w)
    torch.testing.assert_close(native,via_edges,rtol=1e-5,atol=2e-7)
    ng=torch.autograd.grad(native.sum(),x,retain_graph=True)[0]
    eg=torch.autograd.grad(via_edges.sum(),x)[0]
    torch.testing.assert_close(ng,eg,rtol=3e-5,atol=1e-6)
    return True


def make(c,d,S):
    net= (DeepGCN(c) if c["family"]=="gcnii" else NodeModel(c)).to("cuda")
    return net, get_features(d,c), S if c["family"]=="gcnii" else d.edge_index


def fit(d,S,c,seed,p,keep=False,limit=None):
    torch.manual_seed(seed)
    net,x,edge=make(c,d,S)
    groups=([dict(params=net.convs.parameters(),weight_decay=c["conv_wd"]),
             dict(params=net.lins.parameters(),weight_decay=c["wd"])]
           if c["family"]=="gcnii" else [dict(params=net.parameters(),weight_decay=c["wd"])])
    opt=torch.optim.Adam(groups,lr=c["lr"])
    ti,vi=torch.where(d.train_mask)[0],torch.where(d.val_mask)[0]
    train_y,val_y=d.y[ti],d.y[vi]
    best,bepoch,state=-1,0,None
    trace=[]
    start=time.perf_counter()
    loss=torch.zeros((),device="cuda")
    epochs=limit or p["max_epochs"]
    for i in range(1,epochs+1):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(x,edge)[ti],train_y)
        loss.backward()
        opt.step()
        if i%p["eval_every"]==0 or i==epochs:
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            net.eval()
            with torch.no_grad():
                n=int((net(x,edge)[vi].argmax(-1)==val_y).sum())
            trace.append([i,n,float(loss)])
            if n>best:
                best,bepoch=n,i
                if keep:
                    state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            if i>=p["min_epochs"] and i-bepoch>=p["patience"]:
                break
    assert best>=0
    return dict(seed=seed,epoch=bepoch,epochs_ran=i,val_correct=best,val_pct=best/5,
                trace=trace,wall_seconds=time.perf_counter()-start,
                parameters=sum(p.numel() for p in net.parameters())),state


def grid_stage(d,S,p,out,prior):
    outdata={}
    for f in FAMILIES:
        previous=prior[f] if prior else []
        cands=extension(f,previous[0]["config"]) if previous else config_grid(f)
        rows=list(previous)
        for j,c in enumerate(cands,start=len(previous)):
            fits=[]
            for seed in p["development_seeds"]:
                row,_=fit(d,S,c,seed,p)
                fits.append(row)
                print("fit",f,j,seed,row["val_pct"],row["epoch"],round(row["wall_seconds"],2),flush=True)
            rec=dict(config=c,id=j,fits=fits,val_mean_pct=mean(x["val_pct"] for x in fits))
            rows.append(rec)
            save_json(out/f"{f}-{j}.json",rec)
        outdata[f]=sorted(rows,key=lambda q:(-sum(x["val_correct"] for x in q["fits"]),q["id"]))
        print("winner",f,outdata[f][0]["id"],outdata[f][0]["val_mean_pct"],flush=True)
    save_json(out/"ranking.json",outdata)


@torch.no_grad()
def energy(d,S,c,state):
    model,x,adj=make(c,d,S)
    model.load_state_dict(state,strict=True)
    model.eval()
    _,layers=model(x,adj,trace=True)
    return [{"layer":i,"energy":float((z*(z-torch.sparse.mm(S,z))).sum()/z.square().sum().clamp_min(1e-12))}
            for i,z in sorted(layers.items())]


def confirm(d,S,p,out,rank_file):
    dct=load_json(rank_file)
    assert len(set(len(dct[f]) for f in FAMILIES))==1
    cs={f:dct[f][0]["config"] for f in FAMILIES}
    ds=cs["gcnii"]
    variants=cs | {"no_initial":ds|dict(alpha=0.), "no_identity":ds|dict(theta=None)}
    ck=out/"checkpoints"; ck.mkdir()
    runs={}
    for name,c in variants.items():
        runs[name]=[]
        seeds=p["confirmation_seeds"] if name in FAMILIES else p["confirmation_seeds"][:3]
        for s in seeds:
            q,state=fit(d,S,c,s,p,keep=True)
            dest=ck/f"{name}-{s}.pt"
            torch.save(state,dest)
            q.update(checkpoint=dest.relative_to(out).as_posix(),checksum=sha(dest))
            if name in ("gcnii","no_initial","no_identity"):
                q["energies"]=energy(d,S,c,state)
            runs[name].append(q)
            print("confirm",name,s,q["val_pct"],q["epoch"],round(q["wall_seconds"],2),flush=True)
    base=runs["gcn"]; candidate=runs["gcnii"]
    diff=sum(x["val_correct"]-y["val_correct"] for x,y in zip(candidate,base))/(len(base)*5)
    z=dict(protocol_sha256=sha(PROTOCOL_PATH),code_sha256=sha(__file__),ranking_sha256=sha(rank_file),
           mask_sha256=sha(Path("results/next_masks.json")),selected=variants,runs=runs,
           val_paired_pp=diff,admitted=diff>=p["validation_admission_pp"],holdout_evaluated=False)
    save_json(out/"freeze.json",z)
    print("validation gate",diff,z["admitted"],flush=True)


def score(p,out,a):
    f=a.previous
    if sha(f)!=a.sha:
        raise ValueError("freeze mismatch")
    frozen=load_json(f)
    for name,h in [("protocol_sha256",sha(PROTOCOL_PATH)),("code_sha256",sha(__file__)),
                   ("mask_sha256",sha(Path("results/next_masks.json")))]:
        assert frozen[name]==h
    assert frozen["admitted"] and not frozen["holdout_evaluated"]
    cohort=a.cohort
    assert cohort in ("A","B")
    for fam in FAMILIES:
        assert [r["seed"] for r in frozen["runs"][fam]]==p["confirmation_seeds"]
        for r in frozen["runs"][fam]:
            assert sha(f.parent/r["checkpoint"])==r["checksum"]
    d,S,split=context(p,cohort)
    ids=torch.tensor(split[cohort],device="cuda")
    y=d.y[ids]
    assert ((y>=0)&(y<7)).all()
    rows={}
    with torch.no_grad():
        for fam,c in ((f,frozen["selected"][f]) for f in FAMILIES):
            rows[fam]=[]
            for r in frozen["runs"][fam]:
                net,x,ei=make(c,d,S)
                net.load_state_dict(torch.load(f.parent/r["checkpoint"],map_location="cpu",weights_only=True))
                net.eval()
                rows[fam].append({"seed":r["seed"],"correct":int((net(x,ei)[ids].argmax(-1)==y).sum())})
    n=len(ids); pairs={f:[100*(r["correct"]-b["correct"])/n for r,b in zip(rows["gcnii"],rows[f])]
                     for f in ("gcn","appnp")}
    metrics={f:dict(mean_pct=100*mean(r["correct"] for r in rr)/n,
                    sd_pp=100*stdev(r["correct"] for r in rr)/n) for f,rr in rows.items()}
    errors=sum(r["correct"]-b["correct"] for r,b in zip(rows["gcnii"],rows["gcn"]))
    m=100*errors/(n*len(rows["gcn"]))
    summary=dict(cohort=cohort,n=n,metrics=metrics,correct_by_seed=rows,pairs_pp=pairs,
                 gain_pp=m,gate_pp=p["gate_pp"],passed=100*errors>=p["gate_pp"]*n*len(rows["gcn"]),
                 freeze_sha256=a.sha,scores_include_prior_public_test=False)
    save_json(out/"heldout.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["base","extend","confirm","score"])
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--previous",type=Path)
    ap.add_argument("--sha")
    ap.add_argument("--cohort",choices=["A","B"])
    a=ap.parse_args()
    p=load_json(PROTOCOL_PATH)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    a.out.mkdir()
    save_json(a.out/"run.json",dict(stage=a.stage,job=os.environ.get("SLURM_JOB_ID"),torch=torch.__version__,
                engine=torch.cuda.get_device_name(),host=platform.node(),script_sha256=sha(__file__),
                protocol_sha256=sha(PROTOCOL_PATH)))
    if a.stage=="score":
        score(p,a.out,a)
    else:
        d,S,split=context(p)
        if a.stage=="base":
            print("GCN2 CSR vs edge list parity:",parity(d,S),flush=True)
            trial,_=fit(d,S,deep_cfg(16),6199,p,limit=20)
            save_json(a.out/"pilot.json",trial)
            print("GPU pilot",trial["val_pct"],round(trial["wall_seconds"],3),flush=True)
        if a.stage in ("base","extend"):
            grid_stage(d,S,p,a.out,load_json(a.previous) if a.previous else None)
        else:
            confirm(d,S,p,a.out,a.previous)
    print("NEXT_STAGE_OK",a.stage,flush=True)


if __name__=="__main__":
    main()
