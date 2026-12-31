"""Extract and fetch public bigfive-test.com/result/<id> real-human IPIP-NEO-120 scores."""
from __future__ import annotations
import asyncio
from dataclasses import asdict
import json
import re
from urllib.parse import urlsplit
import httpx
from .models import BigFiveResult

BIGFIVE_REGEX=re.compile(r'https?://(?:www\.)?bigfive-test\.com/(?:[a-z]{2}(?:-[a-z]{2})?/)?result/([a-f0-9]{24})',re.I)
DOMAIN_MAP={'O':'O','C':'C','E':'E','A':'A','N':'N','OPENNESS TO EXPERIENCE':'O','CONSCIENTIOUSNESS':'C',
            'EXTRAVERSION':'E','AGREEABLENESS':'A','NEUROTICISM':'N'}

def extract_bigfive_results(comments):
    """Map 24-hex bigfive-test.com result_id -> list of source comment_ids."""
    keys={}
    for c in comments:
        for rid in BIGFIVE_REGEX.findall(c.text or ''):
            rid=rid.lower()
            refs=keys.setdefault(rid,[])
            if c.comment_id not in refs: refs.append(c.comment_id)
    return keys

def parse_bigfive_payload(payload):
    """Parse bigfive-test.com JSON or embedded Next.js __NEXT_DATA__/RSC payload into (domains, facets)."""
    if isinstance(payload,str):
        m=re.search(r'<script[^>]+id=["\']__NEXT_DATA__["\'][^>]*>(.*?)</script>',payload,re.S|re.I)
        if m:
            try: payload=json.loads(m.group(1))
            except ValueError: return None,None
        else:
            # Try extracting JSON domain blocks embedded in RSC/HTML scripts
            domains={}; facets={}
            for dm in re.finditer(r'"domain"\s*:\s*"([OCEAN])"[^}]{0,200}?"score"\s*:\s*(\d+(?:\.\d+)?)',payload):
                domains[dm.group(1)]=float(dm.group(2))
            for fm in re.finditer(r'"facet"\s*:\s*(\d+)[^}]{0,200}?"score"\s*:\s*(\d+(?:\.\d+)?)',payload):
                facets[fm.group(1)]=float(fm.group(2))
            return (domains if len(domains)==5 else None),(facets or None)
    # Walk dict/list for a 5-element list of domain objects with domain/title + score (+ optional facets)
    stack=[payload]
    while stack:
        cur=stack.pop()
        if isinstance(cur,list) and len(cur)==5 and all(isinstance(x,dict) and 'score' in x for x in cur):
            domains={}; facets={}
            for item in cur:
                key=DOMAIN_MAP.get(str(item.get('domain') or item.get('title') or '').upper())
                if key and isinstance(item.get('score'),(int,float)):
                    domains[key]=float(item['score'])
                    for f in item.get('facets') or []:
                        if isinstance(f,dict) and isinstance(f.get('score'),(int,float)):
                            fnum=f.get('facet') or f.get('id')
                            if fnum is not None: facets[f'{key}{fnum}']=float(f['score'])
            if len(domains)==5: return domains,(facets or None)
        elif isinstance(cur,dict):
            stack.extend(cur.values())
        elif isinstance(cur,list):
            stack.extend(cur)
    return None,None

async def fetch_bigfive_result(result_id,source_comment_ids,client,*,max_bytes=2*1024*1024,sleep=asyncio.sleep):
    if not re.fullmatch(r'[a-f0-9]{24}',result_id,re.I):
        raise ValueError('Invalid bigfive-test result id')
    rid=result_id.lower()
    urls=[f'https://bigfive-test.com/api/result/{rid}',f'https://bigfive-test.com/result/{rid}']
    for url in urls:
        for attempt in range(2):
            try:
                resp=await client.get(url,follow_redirects=True,timeout=25)
                parts=urlsplit(str(resp.url))
                if parts.hostname not in {'bigfive-test.com','www.bigfive-test.com'}:
                    return BigFiveResult(rid,source_comment_ids,'UNAVAILABLE',None,None,None,'Unexpected redirect')
                if resp.status_code in (401,403,404,410):
                    break
                if resp.status_code==429 or resp.status_code>=500:
                    if attempt==0: await sleep(2); continue
                    return BigFiveResult(rid,source_comment_ids,'ERROR',None,None,None,f'HTTP {resp.status_code}')
                if resp.status_code!=200 or len(resp.content)>max_bytes:
                    break
                ct=resp.headers.get('content-type','').lower()
                raw=resp.json() if 'json' in ct else resp.text
                domains,facets=parse_bigfive_payload(raw)
                if domains:
                    return BigFiveResult(rid,source_comment_ids,'AVAILABLE',domains,facets,raw if isinstance(raw,dict) else None)
                break
            except (httpx.HTTPError,ValueError) as error:
                if attempt==1: return BigFiveResult(rid,source_comment_ids,'ERROR',None,None,None,type(error).__name__)
                await sleep(2)
    return BigFiveResult(rid,source_comment_ids,'UNAVAILABLE',None,None,None,'Not parseable or unavailable')

class BigFiveSource:
    def __init__(self,http_client,capture_dir):
        self.http_client=http_client
        self.path=capture_dir/'bigfive_results.jsonl'
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.cache={}
        self.attempt=None

    async def fetch(self,result_id,refs,profile_num):
        if result_id not in self.cache:
            self.cache[result_id]=await fetch_bigfive_result(result_id,[],self.http_client)
        c=self.cache[result_id]
        res=BigFiveResult(result_id,refs,c.status,c.domains,c.facets,c.raw,c.error)
        with self.path.open('a',encoding='utf-8') as out:
            out.write(json.dumps({'profile_num':profile_num,'attempt':self.attempt,'result':asdict(res)},ensure_ascii=False)+'\n')
        return res
