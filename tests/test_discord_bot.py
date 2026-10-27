import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('discord_bot',Path(__file__).resolve().parents[1]/'tools'/'discord_bot.py')
bot=importlib.util.module_from_spec(spec); spec.loader.exec_module(bot)

def test_optins_persist_ids_only(tmp_path):
    f=tmp_path/'optin.json'; o=bot.OptIns(f); o.add(42); o.add(7); o.remove(7)
    assert 42 in bot.OptIns(f) and 7 not in bot.OptIns(f)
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
       'mbti':{'crowd':{'type':'INTP'},'jev':None,'agent':{'type':'ENTJ'}},'enneagram':{'cores':['5','2'],'probabilities':[.6,.4]}}
    t=bot.card_text('cat',r)
    assert 'INTP' in t and 'ENTJ' in t and '5 (60%)' in t and 'A 0' in t and 'noise' in t and 'contested' in t

def test_commands_work_as_user_installed_app(tmp_path,monkeypatch):
    discord=__import__('pytest').importorskip('discord')
    (tmp_path/'DISCORD_BOT_TOKEN.txt').write_text('t'); seen={}
    monkeypatch.setattr(bot,'ROOT',tmp_path); monkeypatch.setattr(bot,'load_assessor',lambda db:None); monkeypatch.setattr('sys.argv',['bot'])
    monkeypatch.setattr(discord.Client,'run',lambda self,token:seen.update(tree=self._connection._command_tree))
    bot.main(); cmds={c.name:c for c in seen['tree'].get_commands()}
    assert {'optin','optout','typeme','ship','typetext','Type this message'}<=set(cmds)
    assert all(c.allowed_installs.user and c.allowed_installs.guild and c.allowed_contexts.private_channel for c in cmds.values())

def test_optins_see_ids_written_by_another_process(tmp_path):
    f=tmp_path/'optin.json'; running=bot.OptIns(f); bot.OptIns(f).add(5)
    assert 5 in running; running.add(6); assert bot.OptIns(f).ids=={5,6}
