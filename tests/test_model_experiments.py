import json
from pathlib import Path
import sys
import pytest

np=pytest.importorskip('numpy')

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import pooling_experiment as pooling
from pdb_ingest import panel


def test_pooling_spearman_averages_ties_and_is_order_invariant():
    a=np.array([0,0,1,2]); b=np.arange(4)
    assert pooling.spear(a,b)==pytest.approx(.9486832980505138)
    order=[1,0,3,2]
    assert pooling.spear(a[order],b[order])==pytest.approx(.9486832980505138)
    assert np.isnan(pooling.spear(np.zeros(4),b))


def test_mil_big5_predictions_return_to_target_units():
    torch=pytest.importorskip('torch')
    rng=np.random.default_rng(9); x=torch.tensor(rng.normal(size=(32,3)),dtype=torch.float32)
    inst={'X':x,'st':np.arange(32),'en':np.arange(1,33)}; tr=np.arange(24)
    y=np.tile(np.arange(24,dtype=float)[:,None],(1,5)); mask=np.ones_like(y,dtype=bool)
    tests=[(x,np.arange(24,32),np.arange(25,33))]
    a,_=pooling.fit_predict_mil('big5',inst,tr,y,mask,tests,False,0)
    b,_=pooling.fit_predict_mil('big5',inst,tr,y+100,mask,tests,False,0)
    assert b[0]-a[0]==pytest.approx(np.full((8,5),100.),abs=.01)
    c,_=pooling.fit_predict_mil('big5',inst,tr,np.full_like(y,75.),mask,tests,False,0)
    assert np.isfinite(c[0]).all() and np.max(np.abs(c[0]-75))<.01


def label_connection():
    import duckdb
    c=duckdb.connect()
    c.execute('CREATE TABLE profiles(profile_num INTEGER,complete BOOLEAN)')
    c.execute('CREATE TABLE crawl_queue(profile_num INTEGER,sample VARCHAR)')
    c.execute('CREATE TABLE vote_distributions(profile_num INTEGER,system_name VARCHAR,vote_counts_json VARCHAR,training_eligible BOOLEAN)')
    c.execute('CREATE TABLE agent_runs(run_id VARCHAR,profile_num INTEGER,complete BOOLEAN,model VARCHAR,prompt_version VARCHAR,text_view VARCHAR,seed INTEGER,finished_at VARCHAR,corpus_sha256 VARCHAR)')
    c.execute('CREATE TABLE psychometric_evaluations(run_id VARCHAR,ipip_domains_json VARCHAR,form_m_mbti VARCHAR,agent_self_enneagram VARCHAR)')
    c.execute("INSERT INTO profiles VALUES(1,true),(2,true)")
    for run,model,view,seed,date,sha,value in [
        ('wrong-model','other','scrubbed',-5,'2026-10-27','a',1),
        ('raw','target','raw',-4,'2026-10-27','a',2),
        ('old','target','scrubbed',0,'2026-10-25','a',40),
        ('new','target','scrubbed',0,'2026-10-27','a',50),
        ('other-corpus','target','scrubbed',1,'2026-10-27','b',60)]:
        c.execute('INSERT INTO agent_runs VALUES(?,1,true,?,\'version\',?,?,?,?)',[run,model,view,seed,date,sha])
        domains={k:{'raw':value,'percentile':value} for k in 'OCEAN'}
        c.execute("INSERT INTO psychometric_evaluations VALUES(?,?,'INTP','5w4')",[run,json.dumps(domains)])
    return c


def test_label_loader_selects_model_view_and_deterministic_run():
    with label_connection() as c:
        rows=panel.load_rows(c,prompt_version='version',model='target',text_view='scrubbed')
        assert rows[1]['ipip']['O']==50
        assert rows[1]['agent_label']['run_id']=='new'
        assert rows[1]['agent_label']['text_view']=='scrubbed'
        assert 'ipip' not in rows[2]
        only=panel.load_rows(c,prompt_version='version',model='target',text_view='scrubbed',corpus_hashes={1:'b'})
        assert only[1]['ipip']['O']==60
        missing=panel.load_rows(c,prompt_version='version',model='missing',text_view='scrubbed')
        assert all('ipip' not in row for row in missing.values())


def test_corpus_filter_rejects_runs_without_an_expected_corpus():
    with label_connection() as c:
        c.execute("INSERT INTO agent_runs VALUES('unknown',2,true,'target','version','scrubbed',0,'2026-10-27',NULL)")
        domains=json.dumps({k:{'raw':30,'percentile':30} for k in 'OCEAN'})
        c.execute("INSERT INTO psychometric_evaluations VALUES('unknown',?,'INTP','5w4')",[domains])
        rows=panel.load_rows(c,prompt_version='version',model='target',text_view='scrubbed',corpus_hashes={1:'b'})
        assert 'ipip' not in rows[2]


def test_comment_bags_exclude_introductions_quotes_and_type_only_text():
    from types import SimpleNamespace
    from comment_experiment import comment_bag
    segments=[SimpleNamespace(source_type=k,source_ref=str(i)) for i,k in enumerate(
        ['PINNED_COMMENT','GOOGLE_DOC','AUTHOR_COMMENT','AUTHOR_COMMENT','AUTHOR_COMMENT'])]
    views=[('introduction',[(0,12)]),('long document',[(0,13)]),
           ('[CTX] INFP what happened [/CTX] I missed the train',[(31,49)]),
           ('[QUOTE] another person [/QUOTE]',[]),('INFP 4w5',[(0,8)])]
    own=views[2][0].index('I missed'); views[2]=(views[2][0],[(own,len(views[2][0]))])
    bag=comment_bag(segments,views)
    assert bag['plain']=='I missed the train'
    assert bag['words']==4 and bag['messages']==1
    assert 'what happened' in bag['context'] and 'INFP' not in bag['context']
    assert 'introduction' not in bag['context'] and 'another person' not in bag['context']


def test_comment_bags_bound_authored_and_context_words_independently():
    from types import SimpleNamespace
    from comment_experiment import comment_bag
    segments=[SimpleNamespace(source_type='AUTHOR_COMMENT',source_ref=str(i)) for i in range(3)]
    text='[Q] one two three four [/Q] alpha beta gamma'
    start=text.index('alpha'); views=[(text,[(start,len(text))])]*3
    bag=comment_bag(segments,views,max_messages=2,max_words=5,context_words=2)
    assert bag['plain']=='alpha beta gamma alpha beta'
    assert bag['words']==5 and bag['messages']==2
    assert 'three' not in bag['context'] and 'one two' in bag['context']


def test_comment_experiment_keeps_creators_in_one_fold():
    from comment_experiment import creator_folds
    fold=creator_folds(['a','b','a','c','d','e'],folds=3)
    assert fold[0]==fold[2] and set(fold)=={0,1,2}
    assert np.array_equal(fold,creator_folds(['a','b','a','c','d','e'],folds=3))


def test_punctuated_type_only_and_emoji_comments_cannot_qualify():
    from types import SimpleNamespace
    from comment_experiment import comment_bag
    segments=[SimpleNamespace(source_type='AUTHOR_COMMENT',source_ref=str(i)) for i in range(60)]
    texts=['[CTX] rich context words [/CTX] INFP, 4w5.']*30+['😂 💀 !!!']*30
    views=[(t,[(t.index('INFP'),len(t))]) if 'INFP' in t else (t,[(0,len(t))]) for t in texts]
    bag=comment_bag(segments,views)
    assert bag['words']==0 and bag['messages']==0 and bag['context']==''


def test_comment_experiment_scores_aligned_predictions_and_masks():
    from comment_experiment import metrics
    y=np.array([[0],[1],[0]]); mask=np.array([True,True,False])
    p=np.array([[.9,.1],[.2,.8],[.1,.9]])
    result=metrics('enneagram',p,y,mask)
    assert result['exact']==1 and result['macro_recall']==1 and result['n']==2
    assert result['log_loss']==pytest.approx(.164252033486018)


def budget_data(n=300,seed=3):
    """Five traits, 4 items each: item = trait + noise, score = sum of the trait's items (all positively keyed)."""
    rng=np.random.default_rng(seed); t=rng.normal(size=(n,5)); X=np.clip(np.rint(3+t.repeat(4,axis=1)+rng.normal(scale=.7,size=(n,20))),1,5)
    return X,np.stack([X[:,d*4:(d+1)*4].sum(1) for d in range(5)],1)


def test_question_budget_greedy_spreads_first_questions_across_traits_and_recovers_scores():
    import question_budget as qb
    X,S=budget_data(); order=qb.greedy(X,S,20)
    assert sorted(order)==list(range(20)) and sorted(j//4 for j in order[:5])==[0,1,2,3,4]
    assert np.allclose(qb.linear(X[:200],S[:200],X[200:],order),S[200:],atol=1e-6)
    one=qb.linear(X[:200],S[:200],X[200:],order[:5])
    assert min(qb.spear(S[200:,d],one[:,d]) for d in range(5))>.7


def test_question_budget_greedy_skips_what_the_text_start_already_explains():
    import question_budget as qb
    X,S=budget_data(); T=S[:,:1]+0.   # the text start already knows trait 0 exactly
    assert all(j//4!=0 for j in qb.greedy(X,S,16,base=T))


def test_question_budget_adaptive_asks_each_person_their_own_questions_and_improves():
    import question_budget as qb
    X,S=budget_data(400); P,asked=qb.adaptive(X[:300],S[:300],X[300:],8)
    assert P.shape==(9,100,5) and asked.shape==(100,8) and all(len(set(r))==8 for r in asked.tolist())
    assert len({tuple(r) for r in asked.tolist()})>1
    r=[np.mean([qb.spear(S[300:,d],P[q][:,d]) for d in range(5)]) for q in (1,4,8)]
    assert r[0]<r[1]<r[2] and r[2]>.7
    W=qb.text_weights(S[:300],S[:300],S[300:])   # a perfect text start
    P0,_=qb.adaptive(X[:300],S[:300],X[300:],1,weights=W)
    assert np.mean([qb.spear(S[300:,d],P0[0][:,d]) for d in range(5)])>.9


def test_question_budget_random_reference_scores_each_order_separately():
    import question_budget as qb
    X,S=budget_data(300); rng=np.random.default_rng(0); folds=np.arange(300)%5
    T={'full':S+rng.normal(scale=2,size=S.shape),'excerpt':S+rng.normal(scale=6,size=S.shape)}
    qs,P=qb.run_curves(X,S,folds,T,qs=list(range(qb.QMAX+1)),reps=6,adapt=False)
    fixed,random=qb.curve(S,P['fixed']['none']),qb.curve(S,P['random']['none'])
    assert fixed[0] is None and random[0] is None   # no questions and no text: nothing to rank by
    assert random[1]<fixed[1]+.02 and random[5]<fixed[5]+.02   # averaging orders must not act as a longer questionnaire
    assert qb.curve(S,P['fixed']['full'])[0]==pytest.approx(qb.mean_spear(S,T['full']),abs=.03)
