"""How many IPIP-NEO-120 questions recover the agents' Big Five better than the text model does.

  python tools/question_budget.py --db data/pdb-top.duckdb

Protocol: docs/results/2026-11-11-question-budget-protocol.md. Reads the saved out-of-fold text predictions and the
stored agent item answers; fits nothing that production uses. Output: data/stage2/question_budget/.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(Path(__file__).resolve().parent))

DOMAINS='OCEAN'; STARTS=('none','excerpt','full'); QMAX=30; LONG=(60,120)

def spear(a,b):
    r=spearmanr(a,b).statistic
    return float(r) if np.isfinite(r) else float('nan')

def design(X,order,base):
    cols=[np.ones((len(X),1)),X[:,list(order)]]+([] if base is None else [base])
    return np.hstack(cols)

def greedy(X,S,k,base=None,candidates=None):
    """Forward selection: each step takes the item that removes the most residual variance of the standardised scores,
    after the intercept, any base regressors and the items already chosen."""
    R=(S-S.mean(0))/S.std(0); Z=X-X.mean(0)
    if base is not None:
        B=design(X,[],base); R=R-B@np.linalg.lstsq(B,R,rcond=None)[0]; Z=Z-B@np.linalg.lstsq(B,Z,rcond=None)[0]
    live=list(range(X.shape[1])) if candidates is None else list(candidates); order=[]
    for _ in range(min(k,len(live))):
        norm=(Z[:,live]**2).sum(0); gain=np.where(norm>1e-9*len(X),((Z[:,live].T@R)**2).sum(1)/np.maximum(norm,1e-12),-1.)
        j=live[int(gain.argmax())]; q=Z[:,j]/np.linalg.norm(Z[:,j]); R=R-np.outer(q,q@R); Z=Z-np.outer(q,q@Z)
        order.append(j); live.remove(j)
    return order

def linear(Xtr,Str,Xte,order,base_tr=None,base_te=None):
    """Least squares on the chosen items (plus base regressors); predictions for the test rows in score units."""
    return design(Xte,order,base_te)@np.linalg.lstsq(design(Xtr,order,base_tr),Str,rcond=None)[0]

def text_weights(Ttr,Str,Tte):
    """Starting weights over training respondents for each test person: normal density of the respondent's scores around
    the test person's calibrated text prediction, independent per trait."""
    logw=np.zeros((len(Tte),len(Str)))
    for d in range(Str.shape[1]):
        b,a=np.polyfit(Ttr[:,d],Str[:,d],1); sd=max(float(np.std(Str[:,d]-(a+b*Ttr[:,d]))),1e-9)
        logw-=(Str[None,:,d]-(a+b*Tte[:,d])[:,None])**2/(2*sd*sd)
    W=np.exp(logw-logw.max(1,keepdims=True))
    return W/W.sum(1,keepdims=True)

def adaptive(Xtr,Str,Xte,k,weights=None,tau=1.):
    """Per test person: training respondents are weighted candidates; ask the item with the largest expected drop in
    weighted variance of the standardised scores, reweight by answer closeness, predict the weighted mean.
    Returns predictions after 0..k questions (k+1, n_test, traits) and the items asked (n_test, k)."""
    n,m=Xtr.shape; Z=(Str-Str.mean(0))/Str.std(0); vals=np.arange(1,6)
    K=np.exp(-(vals[:,None]-vals[None,:])**2/(2*tau*tau))
    L=K[Xtr.astype(int)-1]; L2=L.reshape(n,m*5)   # L[i,j,a]: closeness of respondent i's answer on item j to answer a+1
    P=np.zeros((k+1,len(Xte),Str.shape[1])); asked=np.zeros((len(Xte),k),int)
    for t in range(len(Xte)):
        w=np.full(n,1/n) if weights is None else weights[t].copy(); live=np.ones(m,bool); P[0,t]=w@Str
        for q in range(k):
            p=(L2.T@w).reshape(m,5); M=(L2.T@(w[:,None]*Z)).reshape(m,5,-1)
            gain=((M**2).sum(2)/np.maximum(p,1e-300)).sum(1); gain[~live]=-np.inf
            j=int(gain.argmax()); w=w*L[:,j,int(Xte[t,j])-1]; w/=w.sum(); live[j]=False
            asked[t,q]=j; P[q+1,t]=w@Str
    return P,asked

def alpha(X):
    k=X.shape[1]
    return float(k/(k-1)*(1-X.var(0,ddof=1).sum()/X.sum(1).var(ddof=1)))

def mean_spear(S,P,ix=None):
    ix=slice(None) if ix is None else ix
    return float(np.mean([spear(S[ix,d],P[ix,d]) for d in range(S.shape[1])]))

def curve(S,P):
    """Mean Big Five Spearman per number of questions; None where there is no prediction. A leading axis of random
    orders is scored order by order and the scores averaged, never the predictions."""
    if P.ndim==4: return [None if c[0] is None else float(np.mean(c)) for c in zip(*(curve(S,r) for r in P))]
    return [None if np.isnan(a).any() else mean_spear(S,a) for a in P]

def load(db,pred_dir):
    """Keyed item answers (n,120), domain scores (n,5), folds, and text predictions {'full','excerpt'} (n,5)."""
    from run_stage2 import readonly_store
    from pdb_ingest.battery import load_ipip
    zs={d:np.load(pred_dir/f'{d}.npz') for d in DOMAINS}; ids=zs['O']['ids']; folds=zs['O']['folds']
    assert all((zs[d]['ids']==ids).all() and (zs[d]['folds']==folds).all() for d in DOMAINS)
    items=load_ipip().load_items(); raw={}
    for n,resp in readonly_store(db).connection.execute('''SELECT r.profile_num,e.ipip_responses_json FROM agent_runs r JOIN psychometric_evaluations e
            ON e.run_id=r.run_id WHERE r.complete AND r.prompt_version='stage3-v1' AND r.text_view='raw' AND e.ipip_responses_json IS NOT NULL
            ORDER BY r.seed,r.finished_at DESC NULLS LAST,r.run_id DESC''').fetchall(): raw.setdefault(n,json.loads(resp))
    A=np.array([raw[int(n)] for n in ids],float); rev=np.array([x['reverse'] for x in items])
    X=np.where(rev,6-A,A); dom=np.array([DOMAINS.index(x['facet'][0]) for x in items])
    S=np.stack([X[:,dom==d].sum(1) for d in range(5)],1); Y=np.stack([zs[d]['y'] for d in DOMAINS],1)
    if not (S==Y).all(): raise SystemExit('stored item answers do not rebuild the saved domain targets')
    T={b:np.stack([zs[d]['baseline'][:,j] for d in DOMAINS],1) for j,b in enumerate(('full','excerpt'))}
    return X,S,folds,T,items,dom

def halves(items):
    """No-overlap split: within each facet the first two items by number are askable, the last two form the target."""
    by={}
    for j,x in enumerate(items): by.setdefault(x['facet'],[]).append(j)
    ask=sorted(j for v in by.values() for j in v[:2]); target=sorted(j for v in by.values() for j in v[2:])
    return ask,target

def run_curves(X,S,folds,T,*,candidates=None,qs=None,reps=20,adapt=True):
    """Out-of-fold predictions per method and start, indexed by number of questions (random: one leading axis of orders).
    No questions and no text is left NaN."""
    qs=list(range(QMAX+1))+[q for q in LONG if candidates is None or q<=len(candidates)] if qs is None else qs
    shape={'fixed':(len(qs),),'random':(reps,QMAX+1),'adaptive':(QMAX+1,)}
    out={m:{s:np.full(shape[m]+S.shape,np.nan) for s in STARTS} for m in ('fixed','random')+(('adaptive',) if adapt else ())}
    rng=np.random.default_rng(0); pool=list(range(X.shape[1])) if candidates is None else list(candidates)
    for f in sorted(set(folds.tolist())):
        te=folds==f; tr=~te; perms=[rng.permutation(pool)[:QMAX].tolist() for _ in range(reps)]
        for s in STARTS:
            btr,bte=(None,None) if s=='none' else (T[s][tr],T[s][te])
            order=greedy(X[tr],S[tr],max(qs),btr,candidates)
            for i,q in enumerate(qs):
                if q or s!='none': out['fixed'][s][i,te]=linear(X[tr],S[tr],X[te],order[:q],btr,bte)
            for r,p in enumerate(perms):
                for q in range(s=='none',QMAX+1): out['random'][s][r,q,te]=linear(X[tr],S[tr],X[te],p[:q],btr,bte)
            if adapt: out['adaptive'][s][s=='none':,te]=adaptive(X[tr],S[tr],X[te],QMAX,None if s=='none' else text_weights(T[s][tr],S[tr],T[s][te]))[0][s=='none':]
    return qs,out

def interval(S,A,B,draws=1000,seed=0):
    """Paired bootstrap over profiles of mean Spearman(A) - mean Spearman(B)."""
    rng=np.random.default_rng(seed); d=[]
    for _ in range(draws): ix=rng.integers(0,len(S),len(S)); d.append(mean_spear(S,A,ix)-mean_spear(S,B,ix))
    return {'difference':mean_spear(S,A)-mean_spear(S,B),'interval':np.quantile(d,[.025,.975]).tolist()}

def break_even(S,curve,ref,draws=1000,seed=0):
    """Smallest number of questions whose mean Spearman beats ref's, with a bootstrap range (QMAX+1 = never within QMAX)."""
    first=lambda ix:next((q for q in range(1,QMAX+1) if mean_spear(S,curve[q],ix)>mean_spear(S,ref,ix)),QMAX+1)
    rng=np.random.default_rng(seed); b=[first(rng.integers(0,len(S),len(S))) for _ in range(draws)]
    return {'questions':first(None),'bootstrap_median':float(np.median(b)),'bootstrap_95':np.quantile(b,[.025,.975]).tolist()}

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--db',type=Path,default=ROOT/'data/pdb-top.duckdb'); p.add_argument('--predictions',type=Path,default=ROOT/'data/stage2/kumo_medium_8_pca96')
    p.add_argument('--output-dir',type=Path,default=ROOT/'data/stage2/question_budget'); args=p.parse_args()
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists(): raise SystemExit('results exist; refusing to overwrite')
    X,S,folds,T,items,dom=load(args.db,args.predictions)
    res={'n':len(S),'text_only':{b:mean_spear(S,T[b]) for b in T},'alpha':{DOMAINS[d]:alpha(X[:,dom==d]) for d in range(5)}}
    qs,P=run_curves(X,S,folds,T)
    res['qs']=qs; res['curves']={m:{s:curve(S,P[m][s]) for s in STARTS} for m in P}
    off=np.abs(np.corrcoef(S.T))[np.triu_indices(5,1)]; res['domain_correlation']={'mean_abs':float(off.mean()),'max_abs':float(off.max())}
    res['per_domain']={f'fixed_none_q{q}':{DOMAINS[d]:spear(S[:,d],P['fixed']['none'][q][:,d]) for d in range(5)} for q in (5,10,20)}
    res['per_domain']['text_full']={DOMAINS[d]:spear(S[:,d],T['full'][:,d]) for d in range(5)}
    res['break_even']={m:{b:break_even(S,P[m]['none'],T[b]) for b in T} for m in ('fixed','adaptive')}
    res['break_even']['random']={b:next((q for q,v in enumerate(res['curves']['random']['none']) if v is not None and v>res['text_only'][b]),QMAX+1) for b in T}
    res['adaptive_minus_fixed']={f'q{q}':interval(S,P['adaptive']['none'][q],P['fixed']['none'][q]) for q in (5,10)}
    res['text_start_minus_none']={b:{f'q{q}':interval(S,P['fixed'][b][q],P['fixed']['none'][q]) for q in (5,10)} for b in T}
    ask,target=halves(items); Sb=np.stack([X[:,[j for j in target if dom[j]==d]].sum(1) for d in range(5)],1)
    cq,C=run_curves(X,Sb,folds,T,candidates=ask,qs=list(range(QMAX+1)),adapt=False)
    res['no_overlap']={'text_only':{b:mean_spear(Sb,T[b]) for b in T},'fixed':{s:curve(Sb,C['fixed'][s]) for s in STARTS},
                       'break_even':{b:break_even(Sb,C['fixed']['none'],T[b]) for b in T}}
    full=greedy(X,S,10); res['first_questions']=[{'number':items[j]['number'],'facet':items[j]['facet'],'reverse':items[j]['reverse'],'text':items[j]['text']} for j in full]
    np.savez_compressed(out/'predictions.npz',S=S,Sb=Sb,folds=folds,**{f'{m}_{s}':P[m][s] for m in ('fixed','adaptive') for s in STARTS},**{f'nooverlap_fixed_{s}':C['fixed'][s] for s in STARTS})
    (out/'results.json').write_text(json.dumps(res,indent=1),encoding='utf-8')
    print(json.dumps({k:res[k] for k in ('n','text_only','alpha','domain_correlation','break_even','adaptive_minus_fixed','text_start_minus_none')},indent=1))

if __name__=='__main__': main()
