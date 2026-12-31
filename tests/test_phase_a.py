import json
from urllib.parse import urlencode
from pdb_ingest.adapters import parse_user_posts
from pdb_ingest.battery import assess
from pdb_ingest.bigfive_links import extract_bigfive_results,parse_bigfive_payload
from pdb_ingest.capture import Capture,Recorder
from pdb_ingest.crawl import collect_comments
from pdb_ingest.models import BigFiveResult,Comment,Document,Page,ProfileRef,SelfVote,UserPost
from pdb_ingest.pipeline import ingest_profile,process_profile,recover_from_captures
from pdb_ingest.quality import clean_segments,comment_sort_key,is_banter_comment,is_emoji_checklist,is_non_self_doc,normalize_text
from pdb_ingest.store import Store

class RichClient:
    def __init__(self):
        self.reply_calls=[]
    async def detail(self,n):
        return Capture('GET',f'/api/v1/profile/{n}',None,200,'2026-12-29T00:00:00+00:00',
                       {'id':n,'user_id':42,'contributor':'owner','mbti_profile':'Person',
                        'wiki_description':'I spend most evenings sketching quiet landscapes and writing reflective notes.',
                        'systems':[],'breakdown_systems':{'1':[{'personality_type':'INFP','theCount':25}]}},'h')
    async def tallies(self,n): return {'MBTI':{'INFP':25}}
    async def comments(self,n,token):
        if token is None:
            return Page([
                Comment('1000000','42','owner','later creator comment',False,reply_count=0),
                Comment('99999','99','other','other user 1',False,reply_count=1),
                Comment('100000','99','other','other user 2',False,reply_count=1),
                Comment('88888','42','owner','earlier creator comment https://bigfive-test.com/result/64a1b2c3d4e5f60718293a4b',False,reply_count=0),
            ],None,True)
        return Page([],None,True)
    async def replies(self,n,cid,token):
        self.reply_calls.append(cid)
        return Page([Comment('r_'+cid,'42','owner','thanks!',parent_id=cid)],None,True)
    async def user_posts(self,uid,token=None,limit=50):
        return Page([UserPost('p1','42','My reflection','I love analyzing why I react calmly in crises and get drained after big crowds.')],None,True)
    async def listing(self,token):
        return Page([ProfileRef(1,'u1')],None,True)

class NoDocs:
    async def fetch(self,key,refs,n): return Document(key,refs,'UNAVAILABLE',None,'404')

class FakeBigFive:
    def __init__(self): self.fetched=[]
    async def fetch(self,rid,refs,n):
        self.fetched.append((rid,refs,n))
        return BigFiveResult(rid,refs,'AVAILABLE',{'O':95,'C':72,'E':58,'A':88,'N':64},{'O1':18})

async def test_numeric_comment_sort_and_smart_comments():
    client=RichClient()
    comments,truncated=await collect_comments(client,1,max_comments=2,creator_id='42',smart_comments=True,max_top_pages=3)
    assert truncated
    ids={c.comment_id for c in comments}
    assert '88888' in ids and '1000000' in ids  # creator comment at index 3 preserved past max_comments=2!
    assert '100000' not in client.reply_calls   # other user at index 2 skipped for reply expansion!
    snap=await ingest_profile(RichClient(),1,NoDocs(),max_comments=2,smart_comments=True)
    assert [s.source_ref for s in snap.segments]==['88888','1000000','r_99999']

def test_quality_filters():
    assert is_non_self_doc('Chapter 1: Claudio Naranjo Character and Neurosis subtype descriptions ' + 'word '*400)
    assert is_non_self_doc('short text',shared=True)
    assert not is_non_self_doc('I think I am quite introverted and I spend my evenings reading and writing my own thoughts.')
    checklist='\n'.join([f'✅ trait {i} / ❌ opposite {i}' for i in range(8)])
    assert is_emoji_checklist(checklist)
    assert is_banter_comment('tysm!! 💞')
    assert is_banter_comment('haha true same here',is_reply=True)
    assert not is_banter_comment('I actually disagree because whenever I face a sudden deadline I prefer to organize a checklist first.',is_reply=True)
    assert normalize_text('𝐇𝐞𝐥𝐥𝐨 https://example.com/x   world')=='Hello world'

def test_parse_user_posts_and_bigfive_payload():
    page=parse_user_posts({'posts':[{'id':7,'user_id':42,'title':'Hi','content':'Long reflection text'}],'has_more':False},0,50)
    assert page.terminal and len(page.items)==1 and page.items[0].post_id=='7'
    c=Comment('1','42','u','check https://bigfive-test.com/en/result/64a1b2c3d4e5f60718293a4b!')
    assert extract_bigfive_results([c])=={'64a1b2c3d4e5f60718293a4b':['1']}
    payload={'results':[{'domain':d,'score':80+i,'facets':[{'facet':1,'score':15}]} for i,d in enumerate('OCEAN')]}
    doms,facs=parse_bigfive_payload(payload)
    assert doms=={'O':80.0,'C':81.0,'E':82.0,'A':83.0,'N':84.0} and facs['O1']==15.0
    html='<script id="__NEXT_DATA__" type="application/json">'+json.dumps(payload)+'</script>'
    assert parse_bigfive_payload(html)[0]==doms

async def test_process_profile_saves_posts_and_bigfive(tmp_path):
    bf=FakeBigFive()
    with Store(tmp_path/'p.duckdb') as store:
        ok=await process_profile(RichClient(),store,NoDocs(),1,max_comments=2,smart_comments=True,fetch_posts=True,bigfive_client=bf)
        assert ok
        posts=store.load_user_posts(1)
        assert len(posts)==1 and posts[0].post_id=='p1'
        res=store.load_bigfive_results(1)
        assert len(res)==1 and res[0].domains['O']==95
        snap=store.load_snapshot(1)
        cleaned=clean_segments(snap,reply_ids={'r_99999'},include_bio=True,extra_posts=posts)
        refs=[s.source_ref for s in cleaned]
        assert 'bio_quote' in refs and 'post:p1' in refs and 'r_99999' not in refs

async def test_offline_recovery_restores_dropped_comments_and_order(tmp_path):
    cap_dir=tmp_path/'cap'
    rec=Recorder(cap_dir)
    url='https://api.personality-database.com/api/v1/comments/1?'+urlencode(dict(sort='NEW',offset=0,range='all',limit=100,version='W3'))
    rec.record('GET',url,None,200,{'comments':[
        {'id':1000000,'user_id':42,'username':'owner','comment':'newer creator comment','reply_count':0},
        {'id':50000,'user_id':42,'username':'owner','comment':'older dropped creator comment','reply_count':0,'vote_types':'INFP'},
    ],'has_more':False})
    class Cap1(RichClient):
        async def comments(self,n,token):
            return Page([Comment('1000000','42','owner','newer creator comment',False)],None,True)
    with Store(tmp_path/'rec.duckdb') as store:
        await process_profile(Cap1(),store,NoDocs(),1,max_comments=1)
        assert [s.source_ref for s in store.load_snapshot(1).segments]==['1000000']
        dry=recover_from_captures([cap_dir],store,dry_run=True)
        assert dry['comments_recovered']==1 and dry['profiles_updated']==1
        assert len(store.load_snapshot(1).segments)==1
        stats=recover_from_captures([cap_dir],store,dry_run=False)
        assert stats['comments_recovered']==1 and stats['self_votes_added']==1
        snap=store.load_snapshot(1)
        assert [s.source_ref for s in snap.segments]==['50000','1000000']
        assert snap.distributions[0].total_system_votes==24

async def test_assess_clean_corpus_filters_textbook_and_uses_bio_and_posts(tmp_path):
    from pdb_ingest.models import Snapshot,Profile,CreatorMatch,Segment
    seen_prompts=[]
    class FakeLlm:
        model='fake/model'
        async def call_tool(self,messages,tool,*,temperature,seed):
            seen_prompts.append(messages[0]['content'])
            name=tool['function']['name']
            if name=='submit_self_typing':
                return {'arguments':{'mbti':'INFP','enneagram':'4w5','rationale':'ok'},'usage':{}}
            keys=tool['function']['parameters']['properties']['answers']['required']
            val=3 if 'ipip' in name else 'A'
            return {'arguments':{'answers':{k:val for k in keys}},'usage':{}}
    with Store(tmp_path/'a.duckdb') as store:
        prof=Profile(1,'p1','42','owner',bio_quote='I love deep solitary reflection about ethics and creativity.')
        book='Chapter 1 Claudio Naranjo Character and Neurosis subtype descriptions ' + 'text '*400
        good='I tend to overthink social interactions and prefer quiet small-group conversations over loud parties. ' * 25
        segs=[
            Segment('AUTHOR_COMMENT','1',good,good,good,'RAMBLE',300,300),
            Segment('GOOGLE_DOC','doc1',book,book,book,'RAMBLE',408,408),
        ]
        snap=Snapshot(prof,segs,[],[],CreatorMatch([Comment('1','42','owner',good)],'ACCOUNT_ID','MATCHED'),1.0,True,[],'2026-12-29T00:00:00+00:00')
        store.save_snapshot(snap)
        store.save_user_posts(1,[UserPost('p9','42','Journal','I wrote this post because I always plan my week in advance and hate unexpected chaos.')])
        res=await assess(store,FakeLlm(),[1],min_words=50,clean_corpus=True)
        assert res['succeeded']==1
        assert seen_prompts and 'Claudio Naranjo' not in seen_prompts[0]
        assert 'solitary reflection' in seen_prompts[0] and 'plan my week in advance' in seen_prompts[0]
        assert store.completed_runs(1,'fake/model','stage3-v1','raw_clean')==1
        assert store.completed_runs(1,'fake/model','stage3-v1','raw')==0

async def test_bottleneck_removals_creator_replies_fast_skip_and_scope_change(tmp_path):
    from pdb_ingest.pipeline import run_crawl
    client=RichClient()
    comments,_=await collect_comments(client,1,max_comments=2,creator_id='42',smart_comments=True,creator_replies_only=True)
    assert client.reply_calls==[]  # skipped non-creator threads' replies completely!
    class LowVote(RichClient):
        comments_called=0
        async def detail(self,n):
            c=await super().detail(n)
            if n==1: c.payload['breakdown_systems']={'1':[{'personality_type':'INFP','theCount':4}]}
            return c
        async def tallies(self,n): return {'MBTI':{'INFP':4 if n==1 else 25}}
        async def comments(self,n,token):
            self.comments_called+=1
            return await super().comments(n,token)
        async def listing(self,token):
            off=int(token or 0)
            return Page([ProfileRef(1,'u1'),ProfileRef(2,'u2')] if off==0 else [],None,True)
    lv=LowVote()
    with Store(tmp_path/'fast.duckdb') as store:
        stats=await run_crawl(lv,store,NoDocs(),None,max_profiles=1,require_eligible=('MBTI',),fast_skip_ineligible=True,creator_replies_only=True)
        assert lv.comments_called==1  # profile 1 skipped BEFORE fetching comments!
        assert stats['unavailable']==1 and stats['succeeded']==1
        # Expanding max_profiles succeeds cleanly with allow_scope_change=True
        stats2=await run_crawl(lv,store,NoDocs(),None,max_profiles=5,require_eligible=('MBTI',),allow_scope_change=True)
        assert stats2['max_profiles']==5

