"""Do quantum features survive a domain shift? Exploratory analysis on the 16 tasks of Pipelines 02/03.

  python quantum_retention.py saved | fixed | latent | paired      (parts can run in parallel)

saved : AUC by kind of shift from stored predictions, and paired plant-level swap tests
fixed : untrained maps (input x, product circuit without entanglers, PQK): transfer vs in-target ceiling
latent: 12-d latents of the four 480-parameter networks, 5 seeds: trained readout vs refitted readout
paired: amplitude-preserving vs amplitude-free inputs (stored ablation B2), paired swap tests
Tables: results/tables/qr_*.csv, text output: results/runs/an_qr_<part>.txt
"""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "src"))
part = sys.argv[1]
import base, numpy as np,pandas as pd,torch
from torch.func import functional_call
from analyze_p03 import *
from analyze_p03 import _swap
from run_pipeline03 import domain_jobs,masks,onehot
from nets_p03 import fit_nets,NETS
from models_quantum import pqk_features
import qsim as Q
from train_torch import standardise,DEV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from scipy.stats import rankdata
pd.set_option("display.width",250)
KS=["year","env","LODO"]
def bykind(R,cols,idx): 
    q=R.groupby(idx+["kind"])[cols].mean().unstack("kind"); print(q.round(3).to_string())
QA=["Dressed-QNN","Separable-Dressed-QNN","PM-Fourier-MLP","PM-MLP"]
if part == "saved":
    # ---------- 1. saved predictions
    D=pd.concat([runs("quantum",QA).assign(model=lambda d:"QA:"+d.model),runs("domain",["MPS-TensorNet"]),p02_runs(["PQK-SVM","DR-VQC","Spectral-QCNN","Physics-QKA-SVM","CORAL-SVM-RBF","di-PLS-DA"])])
    ab=pd.read_csv(RUNS/"ablation_B2.csv"); ab=ab[(ab.clf=="LR")&(ab.tier!="LOO")&ab.rep.isin(["raw","PROSPECT 7"])]
    rows=[]
    for (m,t),g in D[D.role=="oof"].groupby(["model","task"]): rows.append(dict(model=m,what="0 source OOF",kind=KIND[t],auc=roc_auc_score(g.y,g.score)))
    for (m,md,t),g in full(D).groupby(["model","mode","task"]): rows.append(dict(model=m,what=md,kind=KIND[t],auc=roc_auc_score(g.y,g.score)))
    for (m,t),g in ab.groupby(["rep","task"]): rows.append(dict(model="LR "+m,what="A",kind=KIND[t],auc=roc_auc_score(g.y,g.score)))
    pd.DataFrame(rows).to_csv(T/"qr_saved_auc.csv",index=False); print("== 1 saved predictions: AUC"); print(pd.DataFrame(rows).pivot_table(index="model",columns=["what","kind"],values="auc").round(3).to_string())
    g={(m,md):{t:x for t,x in q.groupby("task")} for (m,md),q in full(D).groupby(["model","mode"])}
    print("\n== paired swap test per shift kind, dAUC (p, uncorrected)")
    for md in "AB":
      for b in QA[1:]:
        print(md,"Dressed-QNN -",b,{k:tuple(np.round([o[0],p[0]],3)) for k in KS for o,p in [_swap({t:x for t,x in g["QA:Dressed-QNN",md].items() if KIND[t]==k},{t:x for t,x in g["QA:"+b,md].items() if KIND[t]==k})]})
# ---------- helpers
d,y,meta=build_data(splice=None); d2,_,_=build_data(); dom=meta.group.to_numpy()
fauc=lambda F,L:np.array([roc_auc_score(L,F[:,j]) if F[:,j].std()>1e-9 else .5 for j in range(F.shape[1])])
def lr(F,L,E,C=1.):
    mu,sd=F.mean(0),F.std(0)+1e-9; k=np.sqrt(max(F.shape[1]/8,1)); return LogisticRegression(C=C,max_iter=3000).fit((F-mu)/sd/k,L).decision_function((E-mu)/sd/k)
def ceil(F,L):
    return np.mean([roc_auc_score(L[b],lr(F[a],L[a],F[b])) for a,b in RepeatedStratifiedKFold(n_splits=4,n_repeats=5,random_state=0).split(F,L)])
def feat(F,tr,te):
    a,b=fauc(F[tr],y[tr])-.5,fauc(F[te],y[te])-.5
    strong=np.abs(a)>=np.sort(np.abs(a))[len(a)//2]
    return dict(src=np.abs(a).mean()+.5,tgt_oriented=(np.sign(a)*b).mean()+.5,tgt_free=np.abs(b).mean()+.5,same_sign=(a*b>0)[strong].mean(),corr=np.corrcoef(a,b)[0,1])
if part == "fixed":
    # ---------- 2. fixed quantum map
    def product(Z,al):
        x=torch.tensor(Z,dtype=torch.float32)*al; n=x.shape[1]; s=Q.zero_state(len(x),n,"cpu")
        for k in range(n): s=Q.rx(Q.ry(s,x[:,k],k,n),x[:,k],k,n)
        return Q.expval(s,n).numpy().astype(float)
    def maps(Z): 
        o={"classical x":Z}
        for al in (.25,.5,1.): o[f"product a={al}"]=product(Z,al); o[f"PQK a={al}"]=pqk_features(Z,al,1)
        return o
    rows=[];pred={}
    for t in TASKS:
        tr,te=task_indices(t,meta); k=KIND[t[0]]
        for inp in ("sig","trait","raw"):
            X=d2[inp]
            for cen in (0,1):
                Z=X.copy()
                if cen:
                    for h in np.unique(dom): Z[dom==h]-=Z[dom==h].mean(0)
                mu,sd=Z[tr].mean(0),Z[tr].std(0)+1e-12; Z=(Z-mu)/sd
                if inp=="raw":
                    V=np.linalg.svd(Z[tr]-Z[tr].mean(0),full_matrices=False)[2][:8]; Z=Z@V.T; Z=(Z-Z[tr].mean(0))/Z[tr].std(0)
                Z=np.clip(Z,-3,3)
                for m,F in maps(Z).items():
                    s=lr(F[tr],y[tr],F[te]); r=dict(input=inp,mode="B centred" if cen else "A",map=m,task=t[0],kind=k,transfer=roc_auc_score(y[te],s),ceiling=ceil(F[te],y[te]),**feat(F,tr,te)); rows.append(r)
                    pred.setdefault((inp,cen,m),{})[t[0]]=pd.DataFrame(dict(i=te,y=y[te],score=s,prob=1/(1+np.exp(-s))))
    R=pd.DataFrame(rows); R.to_csv(T/"qr_fixed_maps.csv",index=False)
    print("\n== 2 fixed maps: LR transfer AUC and in-target CV ceiling"); bykind(R,["transfer","ceiling"],["input","mode","map"])
    print("\n== 2b feature-level"); bykind(R[R["map"].isin(["classical x","product a=0.5","PQK a=0.5"])&(R["mode"]=="A")],["src","tgt_oriented","tgt_free","same_sign","corr"],["input","map"])
    print("\n== PQK a=0.5 minus others, all/ year (dAUC,p)")
    for inp in ("sig","trait","raw"):
      for cen in (0,1):
        for b in ("classical x","product a=0.5"):
          A_,B_=pred[inp,cen,"PQK a=0.5"],pred[inp,cen,b]; o=[]
          for kk in ("all","year"):
            f=lambda q:{t:x for t,x in q.items() if kk=="all" or KIND[t]==kk}; ob,p=_swap(f(A_),f(B_)); o.append((kk,round(ob[0],3),round(p[0],3)))
          print(inp,"B" if cen else "A","vs",b,o)
if part == "latent":
    # ---------- 3. trained latents
    A,B=domain_jobs(y,dom,meta,folds=False); J=A+B; W,T_=masks(J,len(y)); rows=[]; SE=5
    for n in QA:
        lg,_,par=fit_nets(n,d["hyb"],y,onehot(dom),W,T_,seeds=SE,want_params=True); net=NETS[n]().to(DEV)
        for i,j in enumerate(J):
            x=torch.tensor(standardise(d["hyb"],W[i]>0,T_[i] if T_[i].any() else None,onehot(dom)),device=DEV).float(); tr,te=j["tr"],j["ev"]
            for s in range(SE):
                with torch.no_grad(): lo,z=functional_call(net,{k:v[i*SE+s].to(DEV) for k,v in par.items()},(x,),{"train":False})
                z=z.cpu().numpy().astype(float); lo=lo.cpu().numpy()
                rows.append(dict(model=n,mode=j["mode"],seed=s,task=j["task"],kind=KIND[j["task"]],head=roc_auc_score(y[te],lo[te]),ceiling=ceil(z[te],y[te]),**feat(z,tr,te)))
    L=pd.DataFrame(rows); L.to_csv(T/"qr_latents.csv",index=False)
    print("\n== 3 trained 12-d latents, 5 seeds (head = trained readout on target; ceiling = readout refit inside target)"); bykind(L,["head","ceiling"],["mode","model"]); bykind(L,["src","tgt_oriented","same_sign","corr"],["mode","model"])
    print("\nseed SD of year head AUC"); print(L[L.kind=="year"].groupby(["mode","model","seed"])["head"].mean().unstack().round(3).to_string())
    print("\nper-task year head"); print(L[L.kind=="year"].pivot_table(index=["mode","model"],columns="task",values="head").round(3).to_string())
if part == "paired":
    # ---------- 4. amplitude-preserving vs amplitude-free inputs
    ab=pd.read_csv(RUNS/"ablation_B2.csv"); ab=ab[ab.tier!="LOO"]; rows=[]
    for clf in ("LR","SVM"):
        q={r:{t:x for t,x in z.groupby("task")} for r,z in ab[ab.clf==clf].groupby("rep")}
        for a_ in ("PROSPECT 7","raw"):
            for b_ in ("paper_d1","SG d1 (P02)","8 ratios (P02)","EMSC spectrum","CWT"):
                for kk in ("year","env","LODO","all"):
                    f=lambda z:{t:x for t,x in z.items() if kk=="all" or KIND[t]==kk}; ob,p=_swap(f(q[a_]),f(q[b_])); rows.append(dict(clf=clf,a=a_,b=b_,kind=kk,d_auc=ob[0],p=p[0]))
    R=pd.DataFrame(rows); R["p_holm"]=R.groupby(["clf","kind"]).p.transform(lambda p:holm(p.to_numpy())); R.to_csv(T/"qr_representation_paired.csv",index=False); print(R[R.kind.isin(["year","all"])].round(4).to_string())
