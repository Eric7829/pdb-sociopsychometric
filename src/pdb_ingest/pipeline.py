from __future__ import annotations
from dataclasses import asdict
from datetime import datetime,timezone
import asyncio
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit,parse_qsl
import uuid
from .adapters import parse_profile,parse_comment
from .bigfive_links import extract_bigfive_results
from .capture import Capture,jsonl_rows
from .client import PdbClient
from .crawl import collect_comments,collect_pages,match_creator
from .gdocs import extract_documents,fetch_document
from .models import (Profile,Snapshot,CreatorMatch,Document,AccessBlocked,PaginationError,SchemaError,MissingEvidence,ProfileOutOfScope,
                     ProfileUnavailable,profile_refusal)
from .quality import comment_sort_key
from .store import snapshot_from_dict
from .text import make_segment,ramble_ratio
from .votes import build_distributions

class DocumentSource:
    def __init__(self,http_client,capture_dir):
        self.http_client=http_client
        self.path=capture_dir/'documents.jsonl'
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.cache={}
        self.attempt=None

    async def fetch(self,key,refs,profile_num):
        if key not in self.cache:
            self.cache[key]=await fetch_document(key,[],self.http_client)
        cached=self.cache[key]
        doc=Document(key,refs,cached.status,cached.text,cached.error)
        with self.path.open('a',encoding='utf-8') as out:
            out.write(json.dumps({'profile_num':profile_num,'attempt':self.attempt,'document':asdict(doc)},ensure_ascii=False)+'\n')
        return doc

async def ingest_profile(client,profile_num,docs_client,max_comments=None,created_after=None,*,
                         smart_comments=False,max_top_pages=5,creator_replies_only=False,fast_skip_eligible=()):
    detail=await client.detail(profile_num)
    profile=parse_profile(detail)
    if created_after and (profile.created or '')[:10]<created_after:
        raise ProfileOutOfScope(f'created before {created_after} ({profile.created})')
    if fast_skip_eligible:
        observed=await client.tallies(profile_num)
        for sys_name in fast_skip_eligible:
            if sum(observed.get(sys_name,{}).values())<10:
                raise ProfileOutOfScope(f'{sys_name} has <10 observed votes')
    comments,truncated=await collect_comments(client,profile_num,max_comments,creator_id=profile.creator_id,
                                              smart_comments=smart_comments,max_top_pages=max_top_pages,
                                              creator_replies_only=creator_replies_only)
    creator=match_creator(profile,comments)
    authored=sorted(creator.comments,key=comment_sort_key)
    segments=[make_segment('PINNED_COMMENT' if c.is_pinned else 'AUTHOR_COMMENT',c.comment_id,c.text) for c in authored if c.text.strip()]
    docs=[]; issues=[]
    complete=creator.status=='MATCHED'
    if not complete: issues.append('Creator identity '+creator.status)
    if truncated: issues.append(f'Comments limited to the first {max_comments} top-level threads')
    for key,refs in sorted(extract_documents(authored).items()):
        doc=await docs_client.fetch(key,refs,profile_num)
        docs.append(doc)
        if doc.status=='AVAILABLE' and doc.text is not None:
            segments.append(make_segment('GOOGLE_DOC',key,doc.text))
        else:
            issues.append(f'Google document {key}: {doc.status}')
            if doc.status=='ERROR': complete=False
    distributions=build_distributions(await client.tallies(profile_num),[v for c in authored for v in c.self_votes])
    return Snapshot(profile,segments,docs,distributions,creator,ramble_ratio(segments),complete,issues,detail.captured_at,
                    max_comments,truncated)

def failed_snapshot(profile_num,error):
    return Snapshot(Profile(profile_num,str(profile_num)),[],[],[],CreatorMatch([],'NONE','UNKNOWN'),None,False,
                    [f'{type(error).__name__}: {error}'],datetime.now(timezone.utc).isoformat())

async def process_profile(client,store,docs_client,profile_num,max_comments=None,created_after=None,*,
                          smart_comments=False,max_top_pages=5,creator_replies_only=False,fetch_posts=False,
                          max_post_pages=2,bigfive_client=None,fast_skip_eligible=()):
    # Tag every recorded response so replay can reconstruct exactly one attempt.
    targets=[t for t in (getattr(client,'transport',None),docs_client,bigfive_client) if t is not None]
    for t in targets: t.attempt=f'{profile_num}:{uuid.uuid4().hex}'
    try:
        snapshot=await ingest_profile(client,profile_num,docs_client,max_comments,created_after,
                                      smart_comments=smart_comments,max_top_pages=max_top_pages,
                                      creator_replies_only=creator_replies_only,fast_skip_eligible=fast_skip_eligible)
    except Exception as error:
        store.save_snapshot(failed_snapshot(profile_num,error))
        if isinstance(error,(AccessBlocked,SchemaError,PaginationError,ProfileUnavailable)): raise
        return False
    finally:
        for t in targets: t.attempt=None
    store.save_snapshot(snapshot)
    if snapshot.complete and fetch_posts and snapshot.profile.creator_id and hasattr(client,'user_posts'):
        try:
            posts=await collect_pages(lambda tok: client.user_posts(snapshot.profile.creator_id,tok),max_post_pages*50)
            cid=str(snapshot.profile.creator_id)
            own=[p for p in posts if p.user_id is None or str(p.user_id)==cid]
            if own: store.save_user_posts(profile_num,own)
        except AccessBlocked: raise
        except Exception: pass
    if snapshot.complete and bigfive_client is not None:
        bf_links=extract_bigfive_results(snapshot.creator_match.comments)
        if bf_links:
            bf_res=[await bigfive_client.fetch(rid,refs,profile_num) for rid,refs in sorted(bf_links.items())]
            store.save_bigfive_results(profile_num,bf_res)
    return snapshot.complete

async def run_crawl(client,store,docs_client,limit,*,max_profiles=500,max_comments=None,sample='top',type_filter=None,min_words=None,
                    created_after=None,require_eligible=(),smart_comments=False,max_top_pages=5,creator_replies_only=False,
                    fetch_posts=False,max_post_pages=2,bigfive_client=None,allow_scope_change=False,start_offset=None,
                    fast_skip_ineligible=False,min_listing_votes=None,max_low_vote_pages=None):
    """Crawl the listing in order. sample/type_filter/min_words define a supplemental sample (e.g. 'es': ES[TF][JP] profiles with
    >=200 corpus words) with its own scope, checkpoints and queue tag; the default 'top' sample counts usable profiles."""
    if limit is not None and limit<=0: raise ValueError('limit must be positive')
    if max_profiles<=0: raise ValueError('max_profiles must be positive')
    key=lambda k:k if sample=='top' else f'{k}:{sample}'
    pattern=re.compile(type_filter) if type_filter else None
    for name,value in ((key('scope'),str(max_profiles)),('comment_scope',str(max_comments or 'all')),
                       ('listing_sort',getattr(client,'sort',None) or 'hot'),(key('type_filter'),type_filter or 'all'),(key('min_words'),str(min_words or 0)),
                       (key('created_after'),created_after or 'any'),(key('require_eligible'),','.join(require_eligible) or 'none')):
        old,_=store.load_checkpoint(name)
        if old is not None and old!=value and not allow_scope_change:
            label={'comment_scope':'max_comments','listing_sort':'listing sort'}.get(name,name.split(':')[0].replace('scope','max_profiles'))
            raise ValueError(f'Use the same {label} when resuming, or start a new database')
        store.checkpoint(name,value,True)
    if start_offset is not None:
        old_tok,old_done=store.load_checkpoint(key('listing'))
        if old_tok is None and not old_done:
            store.checkpoint(key('listing'),str(start_offset),False)
    attempted=set(); succeeded=0; failed=0; unavailable=0; seen_tokens=set(); consec_fail=0; low_vote_pages=0
    def usable():
        # Single fast SQL query (avoids O(N^2) snapshot_json deserialization at 1k-5k+ profiles).
        q=store.connection.execute
        if min_words is None and not require_eligible:
            return q('SELECT count(*) FROM crawl_queue WHERE NOT unavailable AND sample=?',[sample]).fetchone()[0]
        pending=q('SELECT count(*) FROM crawl_queue WHERE NOT complete AND NOT unavailable AND sample=?',[sample]).fetchone()[0]
        clauses=['q.complete','NOT q.unavailable','q.sample=?']
        params=[sample]
        if min_words:
            # Count words across text_segments (+ optional user_posts) in SQL.
            clauses.append('((SELECT coalesce(sum(word_count),0) FROM text_segments s WHERE s.profile_num=q.profile_num)'
                           ' + (SELECT coalesce(sum(word_count),0) FROM user_posts u WHERE u.profile_num=q.profile_num)) >= ?')
            params.append(min_words)
        for sys_name in require_eligible:
            clauses.append('EXISTS (SELECT 1 FROM vote_distributions v WHERE v.profile_num=q.profile_num AND v.system_name=? AND v.training_eligible)')
            params.append(sys_name)
        done_ok=q('SELECT count(*) FROM crawl_queue q WHERE '+' AND '.join(clauses),params).fetchone()[0]
        return pending+done_ok
    while True:
        for ref in store.pending(sample):
            if ref.profile_num in attempted: continue
            if limit is not None and len(attempted)>=limit: break
            attempted.add(ref.profile_num)
            print(json.dumps({'event':'profile','profile_num':ref.profile_num,'processed':len(attempted)}),flush=True)
            try:
                if await process_profile(client,store,docs_client,ref.profile_num,max_comments,created_after,
                                         smart_comments=smart_comments,max_top_pages=max_top_pages,
                                         creator_replies_only=creator_replies_only,fetch_posts=fetch_posts,
                                         max_post_pages=max_post_pages,bigfive_client=bigfive_client,
                                         fast_skip_eligible=require_eligible if fast_skip_ineligible else ()):
                    succeeded+=1; consec_fail=0
                else:
                    failed+=1; consec_fail+=1
                    if consec_fail>=5:
                        raise AccessBlocked('5 consecutive profile failures; pausing crawl to avoid rate-limit churn')
            except ProfileUnavailable:
                store.mark_unavailable(ref.profile_num); unavailable+=1; consec_fail=0
        if limit is not None and len(attempted)>=limit: break
        token,complete=store.load_checkpoint(key('listing'))
        if complete and (store.load_checkpoint(key('category_terminal'))[1] or usable()>=max_profiles): break
        if token in seen_tokens: raise PaginationError('Listing pagination token cycle')
        seen_tokens.add(token)
        page=await client.listing(token)
        if not page.terminal and (page.next_token is None or page.next_token==token):
            raise PaginationError('Listing pagination failed to advance')
        # Queue insertion and advancement are one durable operation.
        store.connection.execute('BEGIN')
        try:
            existing={r[0] for r in store.connection.execute('SELECT profile_num FROM crawl_queue').fetchall()}
            count=usable(); fresh=[]; cut=False; qualifying=0
            for ref in page.items:
                if min_listing_votes is not None and ref.vote_count is not None and ref.vote_count<min_listing_votes: continue
                qualifying+=1
                if pattern and not pattern.search(ref.personality_type or ''): continue
                if ref.profile_num not in existing:
                    if count>=max_profiles: cut=True; break
                    fresh.append(ref); existing.add(ref.profile_num); count+=1
            store.enqueue(fresh,sample)
            capped=count>=max_profiles
            low_vote_pages=low_vote_pages+1 if (min_listing_votes is not None and qualifying==0) else 0
            exhausted=bool(max_low_vote_pages and low_vote_pages>=max_low_vote_pages)
            # A page cut short by the cap is re-read on refill (queued items dedupe), so listing order is kept.
            if cut: seen_tokens.discard(token)
            store.checkpoint(key('listing'),token if cut else page.next_token,page.terminal or capped or exhausted)
            store.checkpoint(key('category_terminal'),None,(page.terminal or exhausted) and not cut)
            store.connection.execute('COMMIT')
        except BaseException:
            store.connection.execute('ROLLBACK'); raise
        if exhausted and not fresh: break
    outstanding=len(store.pending(sample))
    return {'processed':len(attempted),'succeeded':succeeded,'failed':failed,'unavailable':unavailable,'outstanding':outstanding,
            'max_profiles':max_profiles,'sample':sample,'usable':usable(),
            'scope_complete':store.load_checkpoint(key('listing'))[1] and outstanding==0 and (usable()>=max_profiles or store.load_checkpoint(key('category_terminal'))[1]),
            'full_crawl_complete':store.load_checkpoint(key('category_terminal'))[1] and outstanding==0}

def request_key(url):
    parts=urlsplit(url)
    return parts.path,tuple(sorted(parse_qsl(parts.query)))

def single(rows,name):
    # Untagged (legacy) evidence may hold several responses for one request; never guess between them.
    if len({json.dumps(r,sort_keys=True) if isinstance(r,dict) else r.sha256 for r in rows})>1:
        raise SchemaError(f'Ambiguous replay {name}; record attempts or use one capture directory per run')
    return rows[-1]

class ReplayTransport:
    def __init__(self,rows): self.rows=rows

    async def get(self,path):
        key=request_key(path)
        if key not in self.rows: raise MissingEvidence('Missing replay request: '+path)
        c=single(self.rows[key],'request: '+path)
        if profile_refusal(c.url,c.payload): raise ProfileUnavailable(c.payload['message'])
        if c.status!=200 or (isinstance(c.payload,dict) and c.payload.get('code') in (401,403)):
            raise AccessBlocked('Recorded API response is blocked')
        return c

class ReplayDocuments:
    def __init__(self,rows): self.rows=rows
    async def fetch(self,key,refs,profile_num):
        if key not in self.rows: raise MissingEvidence('Missing Google document replay result')
        row=single(self.rows[key],'Google document: '+key)
        return Document(key,refs,row['status'],row['text'],row['error'])

def load_attempts(capture_dir):
    """Group evidence by recorded attempt (None = untagged legacy), in first-seen order."""
    attempts={}
    for row in jsonl_rows(capture_dir/'pdb.jsonl'):
        c=Capture(**row)
        digest=hashlib.sha256(json.dumps(c.payload,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
        if digest!=c.sha256: raise SchemaError('Capture integrity mismatch')
        attempts.setdefault(c.attempt,{}).setdefault(request_key(c.url),[]).append(c)
    documents={}
    path=capture_dir/'documents.jsonl'
    if path.exists():
        for row in jsonl_rows(path):
            documents.setdefault((row.get('attempt'),row['profile_num']),{}).setdefault(row['document']['key'],[]).append(row['document'])
    return attempts,documents

def profile_ids(rows):
    return {int(key[0].rsplit('/',1)[1]) for key in rows if re.fullmatch(r'/api/v1/profile/\d+',key[0])}

def replay(capture_dir,store,max_comments=None):
    attempts,documents=load_attempts(capture_dir)
    ids=sorted(set().union(*map(profile_ids,attempts.values())))
    async def run():
        successful=unavailable=0
        for n in ids:
            # Replay each attempt alone, oldest first, as the live store saw them. Attempts with
            # missing evidence were interrupted and are skipped; responses are never mixed.
            names=[a for a in attempts if a is None]+[a for a in attempts if a is not None]
            names=[a for a in names if n in profile_ids(attempts[a])]
            usable=[]
            for a in names:
                try:
                    await ingest_profile(PdbClient(ReplayTransport(attempts[a])),n,ReplayDocuments(documents.get((a,n),{})),max_comments)
                except MissingEvidence:
                    continue
                except Exception:
                    pass
                usable.append(a)
            if not usable:
                a=names[-1]
                await process_profile(PdbClient(ReplayTransport(attempts[a])),store,ReplayDocuments(documents.get((a,n),{})),n,max_comments)
            ok=False
            try:
                for a in usable:
                    ok=await process_profile(PdbClient(ReplayTransport(attempts[a])),store,ReplayDocuments(documents.get((a,n),{})),n,max_comments) or ok
            except ProfileUnavailable:
                unavailable+=1; continue
            successful+=ok
        return {'processed':len(ids),'succeeded':successful,'failed':len(ids)-successful-unavailable,'unavailable':unavailable}
    return asyncio.run(run())

def recover_from_captures(capture_dirs,store,*,dry_run=False):
    """Offline recovery: restore creator top-level comments already present in pdb.jsonl (dropped by max_comments)
    and fix chronological int(comment_id) ordering for stored complete snapshots. Zero network calls."""
    creators={r[0]:r[1] for r in store.connection.execute('SELECT profile_num,creator_id FROM profiles WHERE complete').fetchall()}
    by_profile={}
    for d in capture_dirs:
        p=Path(d)/'pdb.jsonl'
        if not p.exists(): continue
        # Stream with newline='\n' so U+2028/U+0085 inside text never splits a JSONL row and RAM stays small.
        with p.open('r',encoding='utf-8',newline='\n') as stream:
            for line in stream:
                if '/api/v1/comments/' not in line: continue
                row=json.loads(line)
                m=re.search(r'/api/v1/comments/(\d+)\?',row.get('url',''))
                if not m: continue
                pnum=int(m.group(1))
                if pnum not in creators: continue
                pay=row.get('payload')
                if not isinstance(pay,dict) or not isinstance(pay.get('comments'),list): continue
                cid=creators[pnum]
                bucket=by_profile.setdefault(pnum,{})
                for raw in pay['comments']:
                    if cid is not None and str(raw.get('user_id') or '')!=cid: continue
                    c=parse_comment(raw)
                    bucket[c.comment_id]=c
    stats={'profiles_scanned':0,'profiles_updated':0,'comments_recovered':0,'reordered_profiles':0,'self_votes_added':0,'dry_run':dry_run}
    rows=store.connection.execute('SELECT profile_num,snapshot_json FROM profiles WHERE complete ORDER BY profile_num').fetchall()
    for n,raw_json in rows:
        stats['profiles_scanned']+=1
        snap=snapshot_from_dict(json.loads(raw_json))
        if not snap.complete: continue
        existing={c.comment_id:c for c in snap.creator_match.comments}
        old_seg_order=[s.source_ref for s in snap.segments if s.source_type!='GOOGLE_DOC']
        captured=list(by_profile.get(n,{}).values())
        matched=match_creator(snap.profile,captured).comments if captured else []
        added=[c for c in matched if c.comment_id not in existing]
        merged=dict(existing)
        for c in added: merged[c.comment_id]=c
        ordered=sorted(merged.values(),key=comment_sort_key)
        new_seg_order=[c.comment_id for c in ordered if c.text.strip()]
        reordered=([cid for cid in new_seg_order if cid in set(old_seg_order)]!=old_seg_order)
        if not added and not reordered: continue
        stats['comments_recovered']+=len(added)
        if reordered: stats['reordered_profiles']+=1
        new_votes=sum(len(c.self_votes) for c in added)
        stats['self_votes_added']+=new_votes
        if not dry_run:
            doc_segs=[s for s in snap.segments if s.source_type=='GOOGLE_DOC']
            comment_segs=[make_segment('PINNED_COMMENT' if c.is_pinned else 'AUTHOR_COMMENT',c.comment_id,c.text) for c in ordered if c.text.strip()]
            all_segs=comment_segs+doc_segs
            observed={d.system_name:d.observed_counts for d in snap.distributions}
            dists=build_distributions(observed,[v for c in ordered for v in c.self_votes]) if new_votes else snap.distributions
            updated=Snapshot(snap.profile,all_segs,snap.documents,dists,
                             CreatorMatch(ordered,snap.creator_match.method,snap.creator_match.status),
                             ramble_ratio(all_segs),snap.complete,snap.issues,snap.captured_at,
                             snap.comment_limit,snap.comments_truncated)
            store.save_snapshot(updated)
        stats['profiles_updated']+=1
    return stats
