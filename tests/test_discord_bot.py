import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('discord_bot',Path(__file__).resolve().parents[1]/'tools'/'discord_bot.py')
bot=importlib.util.module_from_spec(spec); spec.loader.exec_module(bot)

def test_optins_persist_ids_only(tmp_path):
    f=tmp_path/'optin.json'; o=bot.UserIds(f); o.add(42); o.add(7); o.remove(7)
    assert 42 in bot.UserIds(f) and 7 not in bot.UserIds(f)
    assert f.read_text()=='[42]'

def test_user_text_keeps_own_chat_only():
    msgs=[(1,'I think this is a great plan honestly'),(2,'not mine'),(1,'/typeme'),(1,'https://x.com/y'),(1,''),(1,'second real line')]
    assert bot.user_text(msgs,1)=='I think this is a great plan honestly\nsecond real line'
    assert bot.user_text(msgs,1,limit=1)=='I think this is a great plan honestly'

def pct(**k): return {d:{'percentile':k.get(d,50)} for d in 'OCEAN'}

def test_ship_scores_similarity_and_names_shared_extremes_and_complements():
    same=bot.ship(pct(A=1,N=70),pct(A=2,N=72)); far=bot.ship(pct(O=99,C=1,E=99,A=99,N=1),pct(O=1,C=99,E=1,A=1,N=99))
    assert same['score']>90>10>far['score']
    assert same['shared']==['both very low Agreeableness'] and same['complement']==[]
    assert 'Extraversion' in ' '.join(far['complement'])

def test_card_text_reports_errors_noise_and_readings():
    assert 'No words' in bot.card_text('cat',{'error':'No words left after removing typology labels.'})
    r={'words':120,'short_text':True,'not_self_description':['little first-person language'],'big5':pct(A=0),
       'mbti':{'crowd':reader('INTP',.3,{'EI':.2,'SN':.2,'TF':.8,'JP':.2}),'jev':None,'agent':reader('ENTJ',.4,{'EI':.8,'SN':.2,'TF':.8,'JP':.8})},
       'enneagram':{'cores':['5','2'],'probabilities':[.6,.4]}}
    t=bot.card_text('cat',r)
    assert 'INTP' in t and 'ENTJ (40%)' in t and '5 (60%)' in t and 'A 0' in t and 'noise' in t and 'contested' in t

def reader(t,p,letters): return {'type':t,'top':[{'type':t,'p':p}],'letters':letters}

def test_card_text_shows_best_guess_letters_and_agent_confidence():
    r={'words':242,'big5':pct(A=50),'enneagram':{'cores':[],'probabilities':[]},
       'mbti':{'crowd':reader('ENFJ',.12,{'EI':.48,'SN':.42,'TF':.48,'JP':.61}),'jev':reader('ENFP',.1,{'EI':.51,'SN':.49,'TF':.32,'JP':.55}),
               'agent':reader('INFP',.31,{'EI':.33,'SN':.19,'TF':.26,'JP':.23})}}
    t=bot.card_text('text',r)
    assert 'crowd reader says INFJ' in t and 'jev reader says ENFJ' in t and 'agent reader says INFP (31%)' in t
    assert 'contested' in t   # crowd leans J, agent leans P
    r['mbti']['crowd']['letters']['JP']=.5
    assert 'contested' not in bot.card_text('text',r)   # coin-flip letters never conflict
    r['mbti']['agent']=reader('INFJ',.2,{'EI':.45,'SN':.2,'TF':.2,'JP':.8})
    assert 'agent reader says INFJ (20%)' in bot.card_text('text',r)

def test_card_png_draws_a_chart():
    r={'words':242,'big5':pct(O=80,N=71),'enneagram':{'cores':['6','4','5'],'probabilities':[.18,.17,.1]},
       'mbti':{'crowd':reader('INFJ',.12,{'EI':.48,'SN':.42,'TF':.48,'JP':.61}),'jev':None,'agent':reader('INFP',.31,{'EI':.33,'SN':.19,'TF':.26,'JP':.23})}}
    b=bot.card_png('cat',r).getvalue()
    assert b.startswith(b'\x89PNG') and len(b)>10000

def test_commands_work_as_user_installed_app(tmp_path,monkeypatch):
    discord=__import__('pytest').importorskip('discord')
    (tmp_path/'DISCORD_BOT_TOKEN.txt').write_text('t'); seen={}
    monkeypatch.setattr(bot,'ROOT',tmp_path); monkeypatch.setattr(bot,'load_assessor',lambda db:None); monkeypatch.setattr('sys.argv',['bot'])
    monkeypatch.setattr(discord.Client,'run',lambda self,token:seen.update(tree=self._connection._command_tree))
    bot.main(); cmds={c.name:c for c in seen['tree'].get_commands()}
    assert {'optin','optout','typeme','ship','typetext','doppelganger','Type this message'}<=set(cmds)
    assert all(c.allowed_installs.user and c.allowed_installs.guild and c.allowed_contexts.private_channel for c in cmds.values())

def test_optins_see_ids_written_by_another_process(tmp_path):
    f=tmp_path/'optin.json'; running=bot.UserIds(f); bot.UserIds(f).add(5)
    assert 5 in running; running.add(6); assert bot.UserIds(f).ids=={5,6}

def test_everyone_is_readable_until_they_opt_out(tmp_path):
    class M:
        def __init__(s,i,n): s.id,s.display_name=i,n
    out=bot.UserIds(tmp_path/'optout.json'); out.add(2)
    assert bot.blocked([M(1,'em'),M(2,'LC')],out)==['LC'] and bot.blocked([M(1,'em')],out)==[]

def test_doppelganger_returns_closest_profiles_by_cosine_without_text():
    import numpy as np
    atlas={'vecs':np.array([[1,0,0],[0,1,0],[.8,.6,0]],float),'labels':[{'mbti':'INTJ','core':'5'},{'mbti':'ESFP','core':'7'},{'mbti':'ENTJ','core':'8'}]}
    m=bot.doppelganger([4,3,0],atlas,k=2)
    assert [x['mbti'] for x in m]==['ENTJ','INTJ'] and abs(m[0]['similarity']-1)<1e-9 and m[1]['similarity']<m[0]['similarity']
    assert all(set(x)=={'mbti','core','similarity'} for x in m)
