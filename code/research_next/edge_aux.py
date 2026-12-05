"""Use real or rewired citations as a controlled auxiliary training target."""
import argparse
import os
from pathlib import Path
from statistics import mean, stdev

import networkx as nx
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import APPNP

import feature_filter as prior
from masked import DEV_SPLITS, reassign
import run as core

PROTOCOL = Path(__file__).with_name("EDGE_AUX_PROTOCOL.md")
MASKS = Path("results/next_masks.json")
REFS = ("gcn", "appnp", "gcnii")
GRID_SEED = 6390


def graph_pairs(edge_index, n):
    observed = {tuple(sorted((u, v))) for u,v in edge_index.T.cpu().tolist() if u != v}
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(sorted(observed))
    shuffled = g.copy()
    nx.double_edge_swap(shuffled, nswap=10*len(observed),
                        max_tries=150*len(observed), seed=6399)
    rewired = {tuple(sorted(edge)) for edge in shuffled.edges()}
    assert dict(g.degree()) == dict(shuffled.degree())
    assert nx.number_of_selfloops(shuffled) == 0 and len(observed) == len(rewired)
    forbidden = torch.zeros((n,n),dtype=torch.bool)
    for pairs in (observed,rewired):
        u,v = torch.tensor(sorted(pairs),dtype=torch.long).T
        forbidden[u,v] = forbidden[v,u] = True
    negatives = torch.triu(~forbidden,diagonal=1).nonzero()
    assert not forbidden[negatives[:,0],negatives[:,1]].any()
    return (torch.tensor(sorted(observed)),torch.tensor(sorted(rewired)),negatives), dict(
        edges=len(observed), rewired_edges=len(rewired), unchanged_edges=len(observed & rewired),
        same_degree=True, common_negative_pool=len(negatives))


def smoke():
    g = nx.cycle_graph(8)
    e = torch.tensor(list(g.edges())).T
    pairs, info = graph_pairs(e,8)
    assert info["edges"] == info["rewired_edges"] == 8
    assert info["unchanged_edges"] < 8 and info["same_degree"]
    assert all(not bool((pool[:,0]>=pool[:,1]).any()) for pool in pairs)


class SharedClassifier(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.encoder=nn.Linear(1433,c["hidden"])
        self.head=nn.Linear(c["hidden"],7)
        self.propagate=APPNP(c["K"],c["alpha"],cached=True)
        self.c=c

    def forward(self,x,e):
        h=self.encoder(F.dropout(x,self.c["input_dropout"],self.training)).relu()
        z=self.head(F.dropout(h,self.c["dropout"],self.training))
        return self.propagate(z,e),h


def fit(d,S,c,seed,p,pools=None):
    if "mechanism" not in c:
        return prior.fit(d,S,c,seed,p)
    torch.manual_seed(seed)
    x=core.get_features(d,c)
    edges=d.edge_index
    m=SharedClassifier(c).to(x.device)
    opt=torch.optim.Adam(m.parameters(),lr=c["lr"],weight_decay=c["wd"])
    tr,va=(torch.where(mask)[0] for mask in (d.train_mask,d.val_mask))
    mode=c["mechanism"]
    assert mode in ("real","rewired","none")
    gen=torch.Generator().manual_seed(seed+50000)
    best=-1
    trace=[]
    aux_history=[]
    for ep in range(1,p["max_epochs"]+1):
        m.train()
        opt.zero_grad(set_to_none=True)
        logits,h=m(x,edges)
        loss=F.cross_entropy(logits[tr],d.y[tr])
        aux=None
        if mode!="none":
            pos=pools[0 if mode=="real" else 1]
            neg=pools[2]
            selected_pos=pos[torch.randint(len(pos),(1024,),generator=gen)].to(x.device)
            selected_neg=neg[torch.randint(len(neg),(1024,),generator=gen)].to(x.device)
            emb=F.normalize(h,dim=-1)
            # Centered cosine logits allow negative edges to receive negative scores.
            a,b=(5*((emb[pairs[:,0]]*emb[pairs[:,1]]).sum(-1)-.5)
                 for pairs in (selected_pos,selected_neg))
            aux=(F.softplus(-a).mean()+F.softplus(b).mean())/2
            loss=loss+c["aux_weight"]*aux
        loss.backward()
        opt.step()
        if ep%p["eval_every"]==0:
            assert bool(torch.isfinite(loss))
            m.eval()
            with torch.no_grad():
                z=m(x,edges)[0].argmax(1)
                n=int((z[va]==d.y[va]).sum())
            trace.append([ep,n,float(loss.detach())])
            if aux is not None:
                aux_history.append([ep,float(aux.detach())])
            if n>best:
                best,step,pred=n,ep,z.cpu()
            if ep>=p["min_epochs"] and ep-step>=p["patience"]:
                break
    return dict(seed=seed,val_correct=best,val_pct=best/5,epoch=step,trace=trace,
                edge_loss=aux_history),pred


def compare(ranks, controls):
    winner=ranks["reconstruct"][0]["runs"]
    diffs={k:[(a["val_correct"]-b["val_correct"])/5 for a,b in
            zip(winner,group,strict=True)] for k,group in
            (("gcn",ranks["gcn"][0]["runs"]),("appnp",ranks["appnp"][0]["runs"]),
             ("gcnii",ranks["gcnii"][0]["runs"]),*controls.items())}
    gates={k:round(mean(v),8) for k,v in diffs.items()}
    admitted=gates["gcn"]>=2 and min(diffs["gcn"])>=0 and min(gates["rewired"],gates["none"])>=.5
    return diffs,gates,admitted


def dev(a,p):
    d,S,_=core.context(p)
    pools,graph=graph_pairs(d.edge_index,d.num_nodes)
    folds=[d]+[reassign(d,k) for k in DEV_SPLITS]
    original=core.load_json(a.previous)
    assert original["stage"]=="grid" and not original["holdout_evaluated"]
    grid={k:[r["config"] for r in original["ranks"][k]] for k in REFS}
    grid["reconstruct"]=[c|dict(mechanism="real",aux_weight=w)
                          for c in grid["appnp"][:3] for w in (.10,.35)]
    ranks={}
    for family, options in grid.items():
        assert len(options)==6
        rows=[]
        for i,c in enumerate(options):
            results=[fit(df,S,c,GRID_SEED,p,pools)[0] for df in folds]
            row=dict(id=i,config=c,runs=results,accuracy=[r["val_pct"] for r in results])
            core.save_json(a.out/f"{family}-{i}.json",row)
            print(family,i,row["accuracy"],flush=True)
            rows.append(row)
        ranks[family]=sorted(rows,key=lambda row:(-sum(r["val_correct"] for r in row["runs"]),row["id"]))
    chosen=ranks["reconstruct"][0]["config"]
    controls={}
    for mode in ("rewired","none"):
        controls[mode]=[fit(df,S,chosen|dict(mechanism=mode),GRID_SEED,p,pools)[0] for df in folds]
        print("control",mode,[r["val_pct"] for r in controls[mode]],flush=True)
    diffs,averages,admitted=compare(ranks,controls)
    q=dict(stage="grid",ranks=ranks,controls=controls,graph=graph,diffs_pp=diffs,mean_pp=averages,
           admitted=admitted,holdout_evaluated=False,masks_sha=core.sha(MASKS),
           protocol_sha=core.sha(PROTOCOL),code_sha=core.sha(__file__))
    core.save_json(a.out/"ranking.json",q)
    print("EDGE_AUX_OK grid", averages, admitted,flush=True)


def verify(a, stage):
    q=core.load_json(a.previous)
    assert core.sha(a.previous)==a.sha and q["stage"]==stage
    assert q["admitted"] and not q["holdout_evaluated"] and q["masks_sha"]==core.sha(MASKS)
    assert q["protocol_sha"]==core.sha(PROTOCOL) and q["code_sha"]==core.sha(__file__)
    return q


def confirm(a,p):
    q=verify(a,"grid")
    d,S,_=core.context(p)
    pools,graph=graph_pairs(d.edge_index,d.num_nodes)
    assert graph==q["graph"]
    configs={f:r[0]["config"] for f,r in q["ranks"].items()}
    configs |= {f:configs["reconstruct"]|dict(mechanism=f) for f in ("rewired","none")}
    out=a.out/"predictions"
    out.mkdir()
    runs=[]
    for seed in p["confirmation_seeds"]:
        predictions,stats={},{}
        for f,c in configs.items():
            stats[f],predictions[f]=fit(d,S,c,seed,p,pools)
        path=out/f"{seed}.pt"
        torch.save(predictions,path)
        runs.append(dict(seed=seed,stats=stats,path=path.relative_to(a.out).as_posix(),sha=core.sha(path)))
        print("confirm",seed,{f:r["val_pct"] for f,r in stats.items()},flush=True)
    delta=[(r["stats"]["reconstruct"]["val_correct"]-r["stats"]["gcn"]["val_correct"])/5 for r in runs]
    core.save_json(a.out/"freeze.json",dict(stage="confirm",configs=configs,records=runs,
        mean_pp=mean(delta),admitted=round(mean(delta),8)>=2.,holdout_evaluated=False,
        masks_sha=core.sha(MASKS),protocol_sha=core.sha(PROTOCOL),code_sha=core.sha(__file__),
        development_sha=a.sha))
    print("EDGE_AUX_OK confirm",mean(delta),round(mean(delta),8)>=2.,flush=True)


def score(a,p):
    q=verify(a,"confirm")
    assert Path("logs/next-B-release.sha256").read_text(encoding="utf-8").split()[0]==a.sha
    assert [r["seed"] for r in q["records"]]==p["confirmation_seeds"]
    for r in q["records"]:
        assert core.sha(a.previous.parent/r["path"])==r["sha"]
    d,_,split=core.context(p,"B")
    idx=torch.as_tensor(split["B"])
    labels=d.y.cpu()[idx]
    assert len(idx)==p["reserve_size"] and bool(((labels>=0)&(labels<7)).all())
    counts={f:[] for f in q["configs"]}
    for r in q["records"]:
        z=torch.load(a.previous.parent/r["path"],weights_only=True,map_location="cpu")
        for f in counts:
            counts[f].append(int((labels==z[f][idx]).sum()))
    pair=[x-y for x,y in zip(counts["reconstruct"],counts["gcn"],strict=True)]
    n=len(idx)
    numer=100*sum(pair)
    denom=n*len(pair)
    result=dict(cohort="B",n=n,gate_pp=p["gate_pp"],gain_pp=numer/denom,freeze_sha256=a.sha,
        passed=numer>=p["gate_pp"]*denom,counts=counts,paired_gain_pp=[100*z/n for z in pair],
        metrics={f:dict(mean_pct=100*mean(v)/n,sd_pp=100*stdev(v)/n) for f,v in counts.items()})
    core.save_json(a.out/"heldout.json",result)
    print("EDGE_AUX_OK score",result["gain_pp"],result["passed"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("grid","confirm","score"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--sha")
    a=parser.parse_args()
    p=core.load_json(core.PROTOCOL_PATH)
    p.update(max_epochs=400,eval_every=10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    smoke()
    a.out.mkdir()
    core.save_json(a.out/"run.json",dict(stage=a.stage,job=os.environ.get("SLURM_JOB_ID"),
        engine=torch.cuda.get_device_name(),torch=torch.__version__,smoke=True,
        code_sha=core.sha(__file__),protocol_sha=core.sha(PROTOCOL),previous_sha=core.sha(a.previous)))
    {"grid":dev,"confirm":confirm,"score":score}[a.stage](a,p)


if __name__=="__main__":
    main()
