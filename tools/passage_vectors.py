"""Per-passage encoder vectors for tools/pooling_experiment.py. Database read-only.

  python tools/passage_vectors.py --db data/pdb-top.duckdb [--samples top,top2]

Embeds each profile's encoder view with the panel's encoder as embed.last_token_segments does (pooled text only, the
tokenizer's special tokens per chunk, CLS vector, unit length) but keeps every chunk instead of averaging them:
  chunk:   the production chunks (CHUNK_TOKENS, 2048 for gte); averaging them as embed.py does rebuilds the cached vector,
  passage: the same text in 512-token pieces, so long Google Docs and pinned comments become several instances.
A segment of at most 512 tokens is one instance in both and is embedded once. Also embeds each profile's 250-word
excerpt (first 250 words of pinned comments and Google Docs, as tools/type_ablation.py) both ways. Chunks are batched by
length, so vectors differ from the unbatched cache by fp16 rounding only (the run reports the cosine). Written to
data/stage2/passages_<model>.pkl, keyed by the encoder view's hash so a scrubber change re-embeds only what changed.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_stage2 import readonly_store
from pdb_ingest import embed,panel
from pdb_ingest.encoder_text import encoder_view

PASSAGE=512; CROP_WORDS=250; BUDGET=8192   # tokens per GPU batch
SOURCES=('PINNED_COMMENT','AUTHOR_COMMENT','GOOGLE_DOC')

def encoder(model_name):
    """(ids_of(text), run(list of id chunks) -> unit CLS vectors), batched by length; one at a time after an OOM."""
    import torch
    from transformers import AutoModel,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(model_name); dev='cuda' if torch.cuda.is_available() else 'cpu'
    if dev=='cuda': torch.cuda.set_per_process_memory_fraction(embed.GPU_MEMORY_FRACTION)
    m=AutoModel.from_pretrained(model_name,torch_dtype=torch.float16 if dev=='cuda' else torch.float32).to(dev).eval()
    def ids_of(text): return tok(text,add_special_tokens=False)['input_ids']
    def batch(texts):
        enc=tok(texts,return_tensors='pt',padding=True).to(dev)
        with torch.no_grad(): v=m(**enc).last_hidden_state[:,0].float()
        return (v/v.norm(dim=1,keepdim=True).clamp_min(1e-9)).cpu().numpy()
    def run(chunks,log=None):
        texts=[tok.decode(c) for c in chunks]; order=sorted(range(len(chunks)),key=lambda i:len(chunks[i])); out=np.zeros((len(chunks),m.config.hidden_size),'float32')
        i=0; t=time.time(); done=0
        while i<len(order):
            j=i+1
            while j<len(order) and (j-i+1)*(len(chunks[order[j]])+2)<=BUDGET: j+=1
            idx=order[i:j]
            try: out[idx]=batch([texts[k] for k in idx])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for k in idx: out[k]=batch([texts[k]])
            done+=len(idx); i=j
            if log and done//2000!=(done-len(idx))//2000: log({'chunks':done,'of':len(chunks),'seconds':round(time.time()-t)})
        return out
    return ids_of,run

def pieces(ids,size): return [ids[i:i+size] for i in range(0,len(ids),size)]

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--db',type=Path,required=True); p.add_argument('--samples',default='top,top2')
    p.add_argument('--limit',type=int,help='Smoke test: only the first N profiles, written to a separate file')
    args=p.parse_args(); log=lambda d:print(json.dumps(d),flush=True)
    model=embed.DEFAULT_MODEL; chunk=embed.CHUNK_TOKENS.get(model,2048); out_f=Path('data/stage2')/f'passages_{embed.model_slug(model)}.pkl'
    old=pickle.loads(out_f.read_bytes()) if out_f.exists() else {}
    store=readonly_store(args.db); rows=panel.load_rows(store.connection,tuple(args.samples.split(',')))
    need=sorted(n for n,r in rows.items() if 'ipip' in r or 'mbti_counts' in r)[:args.limit]
    if args.limit: out_f=out_f.with_suffix('.smoke.pkl'); old={}
    ids_of,run=encoder(model); jobs=[]; plans={}; res={}
    def job(c): jobs.append(c); return len(jobs)-1
    def plan(ids):   # (chunk job indices, passage job indices, token counts); shared when the text fits one passage
        if len(ids)<=PASSAGE: k=job(ids); return [k],[k],[len(ids)],[len(ids)]
        cs,ps=pieces(ids,chunk),pieces(ids,PASSAGE); return [job(c) for c in cs],[job(c) for c in ps],[len(c) for c in cs],[len(c) for c in ps]
    for n in need:
        views=encoder_view(store,n); sha=hashlib.sha256(json.dumps(views,ensure_ascii=False).encode('utf-8')).hexdigest()
        if old.get(n,{}).get('sha')==sha: res[n]=old[n]; continue
        segs=store.load_snapshot(n).segments; pooled=[' '.join(t[a:b] for a,b in rs).strip() for t,rs in views]
        own=' '.join(x for s,x in zip(segs,pooled) if s.source_type in ('PINNED_COMMENT','GOOGLE_DOC')).split() or ' '.join(pooled).split()
        segp=[(i,SOURCES.index(s.source_type),plan(ids)) for i,(s,x) in enumerate(zip(segs,pooled)) if (ids:=ids_of(x))]
        crop=ids_of(' '.join(own[:CROP_WORDS])); plans[n]=(sha,segp,plan(crop) if crop else None)
    log({'profiles':len(need),'cached':len(res),'to_embed':len(plans),'chunks':len(jobs)})
    V=run(jobs,log) if jobs else None
    def inst(segp,which):   # which 0: chunk, 1: passage -> (vectors, tokens, segment index, source)
        rows=[(V[k],t,i,s) for i,s,pl in segp for k,t in zip(pl[which],pl[2+which])]
        return {'vec':np.array([r[0] for r in rows],'float32'),'tok':np.array([r[1] for r in rows]),'seg':np.array([r[2] for r in rows]),'src':np.array([r[3] for r in rows])}
    for n,(sha,segp,cp) in plans.items():
        res[n]={'sha':sha,'chunk':inst(segp,0),'passage':inst(segp,1),
                'crop':None if cp is None else {g:{'vec':V[cp[w]],'tok':np.array(cp[2+w])} for w,g in enumerate(('chunk','passage'))}}
    out_f.write_bytes(pickle.dumps(res))
    # Rebuilding embed.py's profile vector from the chunks must match the cached vector
    cache=Path('data/stage2/emb')/embed.model_slug(model)/'main'; cos=[]
    for n,r in res.items():
        f=cache/f'{n}_{r["sha"][:16]}.npy'
        if f.exists() and len(r['chunk']['vec']): v=np.load(f); u=profile_vector(r['chunk']); cos.append(float(u@v/np.linalg.norm(u)/np.linalg.norm(v)))
    log({'written':str(out_f),'profiles':len(res),'checked_against_cache':len(cos),'min_cosine':round(min(cos),5) if cos else None,'median_cosine':round(float(np.median(cos)),6) if cos else None})

def segment_vectors(b):
    """Segment vectors as embed.last_token_segments builds them: unit length of the token-weighted mean of unit chunk vectors."""
    segs=np.unique(b['seg']); S=np.zeros((len(segs),b['vec'].shape[1])); L=np.zeros(len(segs)); src=np.zeros(len(segs),int)
    for j,s in enumerate(segs):
        m=b['seg']==s; v=(b['vec'][m]*b['tok'][m,None]).sum(0); S[j]=v/(np.linalg.norm(v) or 1); L[j]=b['tok'][m].sum(); src[j]=b['src'][m][0]
    return S,L,src

def profile_vector(b):
    """embed.profile_vector over segments: segment vectors weighted by token count."""
    S,L,_=segment_vectors(b); return (S*L[:,None]).sum(0)/L.sum()

if __name__=='__main__': main()
