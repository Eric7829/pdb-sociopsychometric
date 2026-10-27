"""Is one averaged profile vector the encoder half's bottleneck? Pooling variants and learning curves. Database read-only.

  python tools/passage_vectors.py --db data/pdb-top.duckdb       # first: per-chunk and per-passage vectors
  python tools/pooling_experiment.py --db data/pdb-top.duckdb [--samples top,top2]

Pre-registered in docs/superpowers/plans/2026-10-27-pooling-experiment.md. Encoder (frozen gte), targets and head
regularisation stay as in the panel; only the pooling and the amount of training data change. Encoder half only.
5 folds grouped by creator; scored on held-out full profiles and held-out 250-word excerpts; paired bootstrap against
the production pooling (mean_tok). Results in data/stage2/pooling_experiment.json.
"""
import argparse
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_stage2 import readonly_store
from passage_vectors import segment_vectors,profile_vector
from pdb_ingest import embed,panel
from pdb_ingest.panel import LETTERS,MBTI,l2

METHODS=('mean_tok','mean_seg','mean_pass','source','mil_uniform','mil_attn')
FRACS=(.25,.5,.75,1.); SEEDS=3; FOLDS=5; BOOT=1000; DOMAINS='OCEAN'

def pooled(b,crop,how):
    """One vector per bag. b: the chunk-level bag, or for mean_pass the passage-level one; crop bags are one segment."""
    if how=='mean_tok': return profile_vector(b)
    if how=='mean_pass': return b['vec'].mean(0)
    S,L,src=segment_vectors(b)
    if how=='mean_seg': return S.mean(0)
    long=src!=1; a=(S[long]*L[long,None]).sum(0)/L[long].sum() if long.any() else None; c=S[~long].mean(0) if (~long).any() else None
    return np.r_[a if a is not None else c,c if c is not None else a]

def crop_bag(c): return {'vec':np.atleast_2d(c['vec']),'tok':c['tok'],'seg':np.zeros(len(c['tok']),int),'src':np.zeros(len(c['tok']),int)}

# ---- metrics
def bal(p,y): return float(np.mean([np.mean((p>=.5)[y==v]==v) for v in (True,False) if (y==v).any()]))
def ranks(x): r=np.empty(len(x)); r[np.argsort(x,kind='stable')]=np.arange(len(x)); return r
def spear(a,b): a,b=ranks(a),ranks(b); return float(np.corrcoef(a,b)[0,1])
def score(task,P,Y,M,idx=None):
    """task metric on rows idx (default all rows with a label)."""
    i=np.arange(len(P)) if idx is None else idx
    if task in ('crowd','agent'): return float(np.mean([bal(P[i,j][M[i,j]],Y[i,j][M[i,j]]>0) for j in range(4)]))
    i=i[M[i,0]]
    if task=='type': return {'exact':float(np.mean(P[i].argmax(1)==Y[i,0])),'top3':float(np.mean([y in np.argsort(-p)[:3] for p,y in zip(P[i],Y[i,0])]))}
    return float(np.mean([spear(P[i,k],Y[i,k]) for k in range(5)]))
def headline(task,s): return s['exact'] if task=='type' else s

# ---- sklearn heads on pooled vectors
def fit_predict_sk(task,Xtr,Ytr,Mtr,Xte_list):
    from sklearn.linear_model import LogisticRegression,RidgeCV
    from sklearn.preprocessing import StandardScaler
    s=StandardScaler().fit(Xtr); Xtr=s.transform(Xtr); outs=[np.zeros((len(X),16 if task=='type' else Ytr.shape[1])) for X in Xte_list]
    for j in range(1 if task=='type' else Ytr.shape[1]):
        m=Mtr[:,j]
        if task=='type': h=LogisticRegression(C=panel.ENCODER_TYPE_C,max_iter=3000).fit(Xtr[m],Ytr[m,0].astype(int))
        elif task=='big5': h=RidgeCV(alphas=np.logspace(-1,4,12)).fit(Xtr[m],Ytr[m,j])
        else: h=LogisticRegression(C=panel.ENCODER_LETTER_C,max_iter=3000,class_weight='balanced').fit(Xtr[m],Ytr[m,j].astype(bool))
        for o,X in zip(outs,Xte_list):
            X=s.transform(X)
            if task=='type': o[:,h.classes_]=h.predict_proba(X)
            elif task=='big5': o[:,j]=h.predict(X)
            else: o[:,j]=h.predict_proba(X)[:,1]
    return outs

# ---- attention MIL (torch), flat instances with a bag index
def mil_model(d,K,out,attn):
    import torch
    from torch import nn
    class MIL(nn.Module):
        def __init__(s):
            super().__init__(); s.V=nn.Linear(d,64); s.U=nn.Linear(d,64); s.w=nn.Linear(64,K); s.B=nn.Linear(d,K*out); s.drop=nn.Dropout(.1)
        def forward(s,x,bag,nb):
            x=s.drop(x); sc=s.B(x).view(-1,K,out)
            a=s.w(torch.tanh(s.V(x))*torch.sigmoid(s.U(x))) if attn else torch.zeros(len(x),K,device=x.device)
            m=torch.full((nb,K),-1e9,device=x.device).scatter_reduce(0,bag[:,None].expand(-1,K),a,'amax')
            e=torch.exp(a-m[bag]); w=e/torch.zeros(nb,K,device=x.device).index_add(0,bag,e)[bag]
            return torch.zeros(nb,K,out,device=x.device).index_add(0,bag,w[:,:,None]*sc).view(nb,-1),w
    return MIL()

def fit_predict_mil(task,inst,tr,Ytr,Mtr,tests,attn,seed):
    """inst: (X on device, bag starts/ends per profile); tests: [(X, starts, ends)] already standardised the same way."""
    import torch
    dev=inst['X'].device; torch.manual_seed(seed); rng=np.random.default_rng(seed)
    def gather(X,st,en,rows):
        sel=np.concatenate([np.arange(st[r],en[r]) for r in rows]); bag=np.repeat(np.arange(len(rows)),[en[r]-st[r] for r in rows])
        return X[torch.as_tensor(sel,device=dev)],torch.as_tensor(bag,device=dev),len(rows)
    K,out=(1,16) if task=='type' else (Ytr.shape[1],1)
    model=mil_model(inst['X'].shape[1],K,out,attn).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.05)
    perm=rng.permutation(len(tr)); nv=max(1,len(tr)*15//100); va,fi=perm[:nv],perm[nv:]
    Y=torch.as_tensor(Ytr,dtype=torch.float32,device=dev); M=torch.as_tensor(Mtr,device=dev)
    if task in ('crowd','agent'):   # sklearn's class_weight='balanced' per letter, from the fitting rows
        pos=(Y[fi]*M[fi]).sum(0); neg=((1-Y[fi])*M[fi]).sum(0); n=M[fi].sum(0); W=torch.where(Y>0,n/(2*pos.clamp_min(1)),n/(2*neg.clamp_min(1)))*M
    if task=='big5':
        mu=torch.stack([Y[fi][M[fi][:,k],k].mean() for k in range(5)]); sd=torch.stack([Y[fi][M[fi][:,k],k].std() for k in range(5)]); Y=(Y-mu)/sd
    def loss(rows,pred):
        r=torch.as_tensor(rows,device=dev)
        if task=='type': m=M[r,0]; return torch.nn.functional.cross_entropy(pred[m],Y[r,0][m].long())
        if task=='big5': m=M[r].float(); return ((pred-Y[r])**2*m).sum()/m.sum()
        return (torch.nn.functional.binary_cross_entropy_with_logits(pred,Y[r],reduction='none')*W[r]).sum()/M[r].sum()
    Xf,bf,nf=gather(inst['X'],inst['st'],inst['en'],tr[fi]); Xv,bv,nvb=gather(inst['X'],inst['st'],inst['en'],tr[va])
    best=(np.inf,None); wait=0
    for ep in range(400):
        model.train(); opt.zero_grad(); l=loss(fi,model(Xf,bf,nf)[0]); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): lv=float(loss(va,model(Xv,bv,nvb)[0]))
        if lv<best[0]-1e-4: best=(lv,{k:v.clone() for k,v in model.state_dict().items()}); wait=0
        elif (wait:=wait+1)>=25: break
    model.load_state_dict(best[1]); model.eval(); outs=[]; ws=[]
    with torch.no_grad():
        for X,st,en in tests:
            Xt,bt,nt=gather(X,st,en,np.arange(len(st))); p,w=model(Xt,bt,nt)
            if task in ('crowd','agent'): p=torch.sigmoid(p)
            elif task=='type': p=torch.softmax(p,1)
            outs.append(p.cpu().numpy()); ws.append(w.cpu().numpy())
    return outs,ws

def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--db',type=Path,required=True); p.add_argument('--samples',default='top,top2')
    p.add_argument('--output',type=Path,default=Path('data/stage2/pooling_experiment.json'))
    p.add_argument('--quick',action='store_true',help='Smoke test: all training data only, one seed')
    args=p.parse_args(); log=lambda d:print(json.dumps(d),flush=True); t0=time.time()
    bags=pickle.loads((Path('data/stage2')/f'passages_{embed.model_slug(embed.DEFAULT_MODEL)}.pkl').read_bytes())
    store=readonly_store(args.db); conn=store.connection; rows=panel.load_rows(conn,tuple(args.samples.split(',')))
    creator=dict(conn.execute('SELECT profile_num,creator_id FROM profiles').fetchall())
    v3b={int(f.stem):json.loads(f.read_text(encoding='utf-8'))['scored']['type'] for f in panel.AGENT_FORMM.glob('*.json')}
    ids=sorted(n for n in bags if n in rows and len(bags[n]['chunk']['vec']) and bags[n]['crop'])
    crowd=[panel.modal(rows[n]['mbti_counts']) if 'mbti_counts' in rows[n] else None for n in ids]; crowd=[c if c in MBTI else None for c in crowd]
    agent=[v3b.get(n) for n in ids]; agent=[a if a in MBTI else None for a in agent]
    lets=lambda T:(np.array([[t is not None and t[i]==a for i,(a,_) in enumerate(LETTERS)] for t in T],float),np.array([[t is not None]*4 for t in T]))
    T={'crowd':lets(crowd),'agent':lets(agent),
       'type':(np.array([[MBTI.index(c) if c else 0] for c in crowd],float),np.array([[c is not None] for c in crowd])),
       'big5':(np.array([[rows[n]['ipip'][k] if 'ipip' in rows[n] else 0 for k in DOMAINS] for n in ids],float),np.array([['ipip' in rows[n]]*5 for n in ids]))}
    groups=np.array([creator.get(n,n) for n in ids]); ug=np.unique(groups); g2f=dict(zip(np.random.default_rng(0).permutation(ug),np.arange(len(ug))%FOLDS))
    fold=np.array([g2f[g] for g in groups])
    log({'profiles':len(ids),'creators':len(ug),**{k:int(v[1][:,0].sum()) for k,v in T.items()}})
    # pooled features (full, excerpt) for the sklearn methods
    F={m:(l2(np,[pooled(bags[n]['passage' if m=='mean_pass' else 'chunk'],False,m) for n in ids]),
          l2(np,[pooled(crop_bag(bags[n]['crop']['passage' if m=='mean_pass' else 'chunk']),True,m) for n in ids])) for m in METHODS[:4]}
    # flat passage instances for MIL, on the GPU
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    def flat(bl):
        n=[len(b['vec']) for b in bl]; en=np.cumsum(n); return np.concatenate([b['vec'] for b in bl]).astype('float32'),en-n,en
    Xp,stp,enp=flat([bags[n]['passage'] for n in ids]); Xc,stc,enc_=flat([crop_bag(bags[n]['crop']['passage']) for n in ids])
    srcp=np.concatenate([bags[n]['passage']['src'] for n in ids]); tokp=np.concatenate([bags[n]['passage']['tok'] for n in ids])
    log({'passages':len(Xp),'excerpt_passages':len(Xc),'seconds':round(time.time()-t0)})
    fracs=(1.,) if args.quick else FRACS
    preds={}; attn_w={}; curve=[]
    for frac in fracs:
        for seed in range(1 if frac==1 or args.quick else SEEDS):
            P={(m,t,w):np.zeros((len(ids),16 if t=='type' else T[t][0].shape[1])) for m in METHODS for t in T for w in ('full','crop')}
            for f in range(FOLDS):
                tr_all=np.where(fold!=f)[0]; te=np.where(fold==f)[0]
                r=np.random.default_rng(1000*seed+f); tr=np.sort(r.choice(tr_all,int(round(frac*len(tr_all))),replace=False)) if frac<1 else tr_all
                # standardise instances on this fold's training passages
                trm=np.concatenate([np.arange(stp[i],enp[i]) for i in tr]); mu=Xp[trm].mean(0); sd=Xp[trm].std(0)+1e-6
                X=torch.as_tensor((Xp-mu)/sd,device=dev); XC=torch.as_tensor((Xc-mu)/sd,device=dev)
                inst={'X':X,'st':stp,'en':enp}; tests=[(X,stp[te],enp[te]),(XC,stc[te],enc_[te])]
                for t,(Y,M) in T.items():
                    for m in METHODS[:4]:
                        full,cr=fit_predict_sk(t,F[m][0][tr],Y[tr],M[tr],[F[m][0][te],F[m][1][te]]); P[m,t,'full'][te]=full; P[m,t,'crop'][te]=cr
                    for m in METHODS[4:]:
                        (full,cr),(wf,_)=fit_predict_mil(t,inst,tr,Y[tr],M[tr],tests,m=='mil_attn',seed*10+f)
                        P[m,t,'full'][te]=full; P[m,t,'crop'][te]=cr
                        if m=='mil_attn' and frac==1:
                            sel=np.concatenate([np.arange(stp[i],enp[i]) for i in te]); attn_w.setdefault(t,[]).append((sel,wf))
                log({'frac':frac,'seed':seed,'fold':f,'seconds':round(time.time()-t0)})
            for m in METHODS:
                curve.append({'frac':frac,'seed':seed,'method':m,**{f'{t}_{w}':score(t,P[m,t,w],*T[t]) for t in T for w in ('full','crop')}})
                log(curve[-1])
            if frac==1: preds=P
    # paired bootstrap against production pooling, full data
    rng=np.random.default_rng(7); boot={}; N=len(ids)
    samples=[rng.integers(0,N,N) for _ in range(BOOT)]
    for m in METHODS[1:]:
        for t in T:
            for w in ('full','crop'):
                d=[headline(t,score(t,preds[m,t,w],*T[t],idx=s))-headline(t,score(t,preds['mean_tok',t,w],*T[t],idx=s)) for s in samples]
                boot[f'{m} {t}_{w}']={'diff':round(float(headline(t,score(t,preds[m,t,w],*T[t]))-headline(t,score(t,preds['mean_tok',t,w],*T[t]))),4),
                                      'ci95':[round(float(x),4) for x in np.percentile(d,[2.5,97.5])]}
                log({'vs_mean_tok':f'{m} {t}_{w}',**boot[f'{m} {t}_{w}']})
    mil='mil_attn'; d=[]
    for t in ('crowd','agent','big5'):
        for w in ('full','crop'):
            x=[headline(t,score(t,preds[mil,t,w],*T[t],idx=s))-headline(t,score(t,preds['mil_uniform',t,w],*T[t],idx=s)) for s in samples]
            boot[f'mil_attn_vs_uniform {t}_{w}']={'diff':round(float(headline(t,score(t,preds[mil,t,w],*T[t]))-headline(t,score(t,preds['mil_uniform',t,w],*T[t]))),4),
                                                 'ci95':[round(float(v),4) for v in np.percentile(x,[2.5,97.5])]}
    # where attention goes vs token weighting, full profiles with a Google Doc and with comments
    diag={}
    for t,parts in attn_w.items():
        sel=np.concatenate([s for s,_ in parts]); W=np.concatenate([w for _,w in parts]); owner=np.searchsorted(enp,sel,side='right')
        eff=[];doc_attn=[];doc_tok=[]
        for b in np.unique(owner):
            i=owner==b; w=W[i]; src=srcp[sel[i]]; tok=tokp[sel[i]]
            if i.sum()>=5: eff.append(float(np.mean(1/(w**2).sum(0))/i.sum()))
            if (src==2).any() and (src==1).any(): doc_attn.append(float(w[src==2].sum(0).mean())); doc_tok.append(float(tok[src==2].sum()/tok.sum()))
        diag[t]={'effective_share_of_passages':round(float(np.mean(eff)),3),'profiles_with_doc_and_comments':len(doc_attn),
                 'doc_share_attention':round(float(np.mean(doc_attn)),3),'doc_share_tokens':round(float(np.mean(doc_tok)),3)}
    res={'profiles':N,'creators':len(ug),'labels':{k:int(v[1][:,0].sum()) for k,v in T.items()},'passages':len(Xp),'curve':curve,'bootstrap':boot,'attention':diag,
         'seconds':round(time.time()-t0)}
    args.output.write_text(json.dumps(res,indent=1),encoding='utf-8'); log({'written':str(args.output),'seconds':res['seconds']})

if __name__=='__main__': main()
