"""Development-only ablation of masked label propagation."""
import argparse
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import run as core


PROTOCOL=Path(__file__).with_name("MASKED_PROTOCOL.md")
SETTINGS=((4,0.5,0.12),(10,0.5,0.12),(14,0.35,0.18))
DEV_SPLITS=(20261211,20261212)


def reassign(d,seed):
    b=d.clone()
    pool=d.train_mask|d.val_mask
    labels=d.y.cpu().numpy()
    visible=pool.cpu().numpy()
    rng=np.random.default_rng(seed)
    train=np.concatenate([rng.permutation(np.where(visible & (labels==k))[0])[:20] for k in range(7)])
    assert len(set(train))==140
    b.train_mask=torch.zeros_like(pool)
    b.train_mask[torch.as_tensor(train,device=d.y.device)]=True
    b.val_mask=pool & ~b.train_mask
    assert [int(b.train_mask.sum()),int(b.val_mask.sum())]==[140,500]
    return b


def label_basis(S,ti,K):
    basis=torch.zeros((S.size(0),len(ti)),device=S.device)
    basis[ti]=torch.eye(len(ti),device=S.device)
    out=[]
    z=basis
    for k in range(1,K+1):
        z=torch.sparse.mm(S,z)
        if k in (2,4,K):
            out.append(z)
    return out


def info(bases,y):
    out=[]
    for b in bases:
        z=b@y
        out.extend((z/z.sum(-1,keepdim=True).clamp_min(.03),z.sum(-1,keepdim=True)))
    return torch.cat(out,dim=1)


def fit_masked(d,S,c,setting,seed,p):
    K, ratio, magnitude = setting
    torch.manual_seed(seed)
    model,x,adj=core.make(c,d,S)
    ti,vi=torch.where(d.train_mask)[0],torch.where(d.val_mask)[0]
    y=F.one_hot(d.y[ti],7).float()
    bs=label_basis(S,ti,K)
    with torch.no_grad():
        validation_info=info(bs,y)
    side=nn.Sequential(nn.Linear(validation_info.size(1),32),nn.ReLU(),
                       nn.Dropout(.35),nn.Linear(32,7)).cuda()
    if c["family"]=="gcnii":
        groups=[dict(params=model.convs.parameters(),weight_decay=c["conv_wd"]),
                dict(params=model.lins.parameters(),weight_decay=c["wd"])]
    else:
        groups=[dict(params=model.parameters(),weight_decay=c["wd"])]
    groups.append(dict(params=side.parameters(),weight_decay=.005))
    opt=torch.optim.Adam(groups,lr=c["lr"])
    best=-1
    best_epoch=0
    trace=[]
    state=None
    for ep in range(1,p["max_epochs"]+1):
        model.train()
        side.train()
        opt.zero_grad(set_to_none=True)
        hidden=torch.rand(len(ti),device=d.y.device)<ratio
        assert hidden.any() and (~hidden).any()
        y_given=y*(~hidden[:,None])
        assert (y_given[hidden]==0).all()
        z=model(x,adj)
        extra=side(info(bs,y_given))
        both=z+magnitude*extra
        loss=.3*F.cross_entropy(z[ti],d.y[ti])+.7*F.cross_entropy(both[ti][hidden],d.y[ti][hidden])
        loss.backward()
        opt.step()
        if ep % p["eval_every"]==0 or ep==p["max_epochs"]:
            model.eval()
            side.eval()
            with torch.no_grad():
                score=model(x,adj)+magnitude*side(validation_info)
                n=int((score[vi].argmax(1)==d.y[vi]).sum())
            trace.append([ep,n,float(loss.detach())])
            if n>best:
                best,best_epoch=n,ep
                state=score.detach().cpu().argmax(1)
            if ep>=p["min_epochs"] and ep-best_epoch>=p["patience"]:
                break
    return dict(correct=best,pct=best/5,epoch=best_epoch,trace=trace),state


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    a=parser.parse_args()
    p=core.load_json(core.PROTOCOL_PATH)
    p.update(max_epochs=300,eval_every=10,min_epochs=300)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    d,S,_=core.context(p)
    ranks=core.load_json(a.previous)
    configs={f:[x["config"] for x in ranks[f][:3]] for f in core.FAMILIES}
    out=a.out
    out.mkdir()
    core.save_json(out/"run.json",dict(job=os.environ.get("SLURM_JOB_ID"),engine=torch.cuda.get_device_name(),
        protocol_sha=core.sha(PROTOCOL),code_sha=core.sha(__file__)))
    variants={}
    for family,bases in configs.items():
        references=[]
        for i,c in enumerate(bases):
            rr=[core.fit(reassign(d,k),S,c,6220,p)[0] for k in DEV_SPLITS]
            row=dict(config=c,pcts=[r["val_pct"] for r in rr],runs=rr)
            core.save_json(out/f"{family}-ref-{i}.json",row)
            references.append(row)
            print(family,"ref",i,row["pcts"],flush=True)
        variants[family]=max(references,key=lambda r:mean(r["pcts"]))
    trials=[]
    for family,bases in configs.items():
        for i,setting in enumerate(SETTINGS):
            c=bases[0]
            mr=[fit_masked(reassign(d,k),S,c,setting,6220,p)[0] for k in DEV_SPLITS]
            row=dict(config=c,params=setting,pcts=[r["pct"] for r in mr],runs=mr)
            core.save_json(out/f"{family}-masked-{i}.json",row)
            trials.append(row)
            print(family,"masked",i,row["pcts"],flush=True)
    refs=variants["gcn"]["pcts"]
    for row in trials:
        ds=[a-b for a,b in zip(row["pcts"],refs)]
        row["gain_pp"]=round(mean(ds),6)
        row["admitted"]=row["gain_pp"]>=2.0 and min(ds)>=0.
    best=max(trials,key=lambda r:r["gain_pp"])
    core.save_json(out/"ranking.json",dict(best=best,trials=trials,references=variants,heldout_evaluated=False,
                cohorts=DEV_SPLITS))
    print("MASKED_STAGE_OK",best["gain_pp"],best["admitted"],flush=True)


if __name__=="__main__":
    main()
