"""A Discord bot that types server members from their recent chat with the panel's local models.

  pip install -e '.[bot]'
  python tools/discord_bot.py --db data/pdb-top.duckdb

Token: put the bot token in DISCORD_BOT_TOKEN.txt (git-ignored); it is never printed. In the Discord developer portal,
enable the Message Content intent and invite the bot with the applications.commands and bot scopes (Read Message History).

Install either way: Add to Server (reads channel history) or Add App to your account (enable User Install under Installation;
it cannot read history in servers it is not in, so use the "Type this message" context menu or /typetext there).

Commands: /optin, /optout, /typeme [member], /ship a b, /doppelganger [member], /typetext text, and the message menu "Type this message". Anyone can be read until they /optout (/optin undoes it). Messages are fetched from the channel the command runs in,
scored in memory and discarded; only opted-out user IDs are written (data/discord/optout.json).
"""
import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))

ROOT=Path(__file__).resolve().parents[1]
NAMES={'O':'Openness','C':'Conscientiousness','E':'Extraversion','A':'Agreeableness','N':'Neuroticism'}
LETTERS=(('E','I'),('S','N'),('T','F'),('J','P'))   # panel.LETTERS; letters[a+b] is P(a)
SKIP=re.compile(r'^\s*(/\S*|https?://\S+)\s*$')

class UserIds:
    """Discord user IDs (the opt-out list), persisted as a JSON list (IDs only) and re-read on every check so edits made outside the bot apply live."""
    def __init__(self,path): self.path=Path(path)
    @property
    def ids(self): return set(json.loads(self.path.read_text())) if self.path.exists() else set()
    def __contains__(self,uid): return uid in self.ids
    def save(self,ids): self.path.parent.mkdir(parents=True,exist_ok=True); self.path.write_text(json.dumps(sorted(ids)))
    def add(self,uid): self.save(self.ids|{uid})
    def remove(self,uid): self.save(self.ids-{uid})

def blocked(members,optouts):
    """Display names of members on the opt-out list."""
    return [m.display_name for m in members if m.id in optouts]

def user_text(messages,uid,limit=200):
    """The user's own chat lines from (author_id, content) pairs, newest-first as given, skipping commands, bare links and empties."""
    out=[c.strip() for a,c in messages if a==uid and c and c.strip() and not SKIP.match(c)]
    return '\n'.join(out[:limit])

def ship(a,b):
    """Compatibility from two big5 dicts ({domain: {'percentile': p}}): similarity score 0-100, shared extremes, complements."""
    from statistics import NormalDist
    z=lambda p:NormalDist().inv_cdf(min(max(p/100,.005),.995))
    pa,pb={d:a[d]['percentile'] for d in NAMES},{d:b[d]['percentile'] for d in NAMES}
    dist=sum((z(pa[d])-z(pb[d]))**2 for d in NAMES)**.5
    shared=[f'both very {"low" if pa[d]<=10 else "high"} {NAMES[d]}' for d in NAMES if (pa[d]<=10 and pb[d]<=10) or (pa[d]>=90 and pb[d]>=90)]
    complement=[f'{NAMES[d]} ({pa[d]:.0f} vs {pb[d]:.0f})' for d in NAMES if abs(pa[d]-pb[d])>=60]
    return {'score':round(100*2.718281828**(-dist/4)),'shared':shared,'complement':complement}

def leaning(m,lo=.4,hi=.6):
    """A reader's letters, with any it is only 40-60% sure of shown as x."""
    return ''.join('x' if lo<=m['letters'][a+b]<=hi else a if m['letters'][a+b]>.5 else b for a,b in LETTERS)

def contested(types):
    """Two readers lean opposite ways on some letter (x letters never conflict)."""
    return any(len(set(t[i] for t in types)-{'x'})>1 for i in range(4))

def card_text(name,r):
    """The panel's reading as a Discord message."""
    if 'error' in r: return f'**{name}**: {r["error"]}'
    m=r['mbti']; reads={k:leaning(m[k],.5,.5) for k in ('crowd','jev','agent') if m.get(k)}
    if 'agent' in reads: t,p=m['agent']['top'][0]['type'],m['agent']['top'][0]['p']; reads['agent']+=f' ({p:.0%})' if t==reads['agent'] else f' ({t} {p:.0%})'
    e=r['enneagram']; top=sorted(zip(e.get('cores',[]),e.get('probabilities',[])),key=lambda x:-x[1])[:2]
    lines=[f'**{name}** ({r["words"]} words)',
           'MBTI: '+', '.join(f'{k} reader says {t}' for k,t in reads.items())+(' — contested territory' if contested([leaning(m[k]) for k in reads]) else ''),
           'Enneagram: '+(', '.join(f'{c} ({p:.0%})' for c,p in top) if top else e.get('unavailable','n/a')),
           'Big Five: '+' '.join(f'{d} {r["big5"][d]["percentile"]:.0f}' for d in NAMES)]
    if r.get('short_text') or r.get('not_self_description'): lines.append('_Mostly chat noise, not self-description; take this as astrology._')
    return '\n'.join(lines)

def card_png(name,r):
    """The panel's reading as a PNG chart (BytesIO): MBTI letter odds per reader, Enneagram cores, Big Five percentiles."""
    import io,matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    bg,fg,dim='#1e1f22','#dbdee1','#80848e'; col={'crowd':'#5865f2','jev':'#eb459e','agent':'#57f287'}
    m=r['mbti']; reads=[k for k in ('crowd','jev','agent') if m.get(k)]
    fig,ax=plt.subplots(3,1,figsize=(8,10),gridspec_kw={'height_ratios':[4,2.2,2.2]},facecolor=bg)
    for a in ax:
        a.set_facecolor(bg); a.tick_params(colors=fg); [sp.set_visible(False) for sp in a.spines.values()]
    a=ax[0]; h=.8/max(len(reads),1)
    for j,k in enumerate(reads):
        v=[.5-m[k]['letters'][x+y] for x,y in LETTERS]; y=[i+j*h-.4+h/2 for i in range(4)]
        a.barh(y,v,h*.9,color=col[k],label=f'{k}: {leaning(m[k],.5,.5)}')
        for yy,vv in zip(y,v): a.text(vv+(.01 if vv>=0 else -.01),yy,f'{abs(vv)+.5:.0%}',va='center',ha='left' if vv>=0 else 'right',color=fg,fontsize=8)
    a.axvline(0,color=dim,lw=1); a.set_xlim(-.55,.55); a.set_yticks(range(4)); a.set_yticklabels([x for x,_ in LETTERS]); a.invert_yaxis()
    t=a.secondary_yaxis('right'); t.set_yticks(range(4)); t.set_yticklabels([y for _,y in LETTERS]); t.tick_params(colors=fg); t.spines['right'].set_visible(False)
    a.set_xticks([-.5,-.25,0,.25,.5]); a.set_xticklabels(['100%','75%','50%','75%','100%'])
    a.set_title('MBTI: how sure each reader is per letter',color=fg,loc='left'); a.legend(facecolor=bg,edgecolor=dim,labelcolor=fg,loc='upper center',bbox_to_anchor=(.5,-.1),ncol=3,fontsize=9)
    e=r['enneagram']; top=sorted(zip(e.get('cores',[]),e.get('probabilities',[])),key=lambda x:-x[1])
    a=ax[1]
    if top:
        a.bar([c for c,_ in top],[p for _,p in top],color=['#fee75c']+['#4e5058']*(len(top)-1))
        a.axhline(1/len(top),color=dim,ls='--',lw=1); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,0))
    else: a.text(.5,.5,e.get('unavailable','n/a'),ha='center',color=dim,transform=a.transAxes)
    a.set_title('Enneagram core (dashed = chance)',color=fg,loc='left')
    a=ax[2]; pc=[r['big5'][d]['percentile'] for d in NAMES]
    a.barh(list(NAMES.values()),pc,color=['#ed4245' if p>=80 or p<=20 else '#5865f2' for p in pc]); a.axvline(50,color=dim,ls='--',lw=1)
    for i,p in enumerate(pc): a.text(p+1,i,f'{p:.0f}',va='center',color=fg,fontsize=9)
    a.set_xlim(0,105); a.invert_yaxis(); a.set_title('Big Five percentile vs PDB profiles',color=fg,loc='left')
    fig.suptitle(f'{name} ({r["words"]} words)',color=fg,fontsize=14,x=.02,ha='left'); fig.tight_layout()
    b=io.BytesIO(); fig.savefig(b,format='png',dpi=110,facecolor=bg); plt.close(fig); b.seek(0); return b

def doppelganger(vec,atlas,k=3):
    """The k PDB profiles closest to vec by cosine: their crowd-voted MBTI type and Enneagram core only, never their text."""
    import numpy as np
    V=atlas['vecs']; s=V@np.asarray(vec,float)/(np.linalg.norm(V,axis=1)*np.linalg.norm(vec))
    return [{**atlas['labels'][i],'similarity':float(s[i])} for i in np.argsort(-s)[:k]]

def encoder_dir(enc): from pdb_ingest import embed; return ROOT/'data/stage2/emb'/embed.model_slug(enc[2]['model'])/'main'

def load_atlas(db,enc):
    """Cached profile embeddings of crowd-typed PDB profiles with their modal MBTI and Enneagram votes (labels only)."""
    import hashlib,numpy as np
    from run_stage2 import readonly_store
    from pdb_ingest.encoder_text import encoder_view
    from pdb_ingest.panel import load_rows,modal
    store=readonly_store(db); vecs=[]; labels=[]
    for n,r in load_rows(store.connection,('top','top2')).items():
        if not r.get('mbti_counts'): continue
        sha=hashlib.sha256(__import__('json').dumps(encoder_view(store,n),ensure_ascii=False).encode('utf-8')).hexdigest()
        f=encoder_dir(enc)/f'{n}_{sha[:16]}.npy'
        if f.exists(): vecs.append(np.load(f)); labels.append({'mbti':modal(r['mbti_counts']),'core':(modal(r['ennea_counts']) or '?')[0] if r.get('ennea_counts') else '?'})
    return {'vecs':np.array(vecs,float),'labels':labels}

def load_assessor(db):
    from run_stage2 import readonly_store
    from pdb_ingest import embed,panel
    enc=embed.hf_encoder()
    return panel.cached_assessor(readonly_store(db),enc,db,('top','top2'),encoder_dir(enc))

def main():
    import discord
    from discord import app_commands
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--db',type=Path,default=ROOT/'data/pdb-top.duckdb'); p.add_argument('--scan',type=int,default=3000,help='channel messages to scan')
    args=p.parse_args()
    token=(ROOT/'DISCORD_BOT_TOKEN.txt').read_text().strip(); optouts=UserIds(ROOT/'data/discord/optout.json')
    print('loading panel models...'); assessor=load_assessor(args.db); atlas=load_atlas(args.db,assessor.encoder) if assessor else None
    intents=discord.Intents.default(); intents.message_content=True
    client=discord.Client(intents=intents); tree=app_commands.CommandTree(client)

    anywhere=lambda c:app_commands.allowed_installs(guilds=True,users=True)(app_commands.allowed_contexts(guilds=True,dms=True,private_channels=True)(c))
    NO_HISTORY=("I can't read this channel: as an account-installed app I'm not a member here. "
                "Right-click a message → Apps → Type this message, or /typetext, or add me to the server.")
    async def history(channel,member):
        """The member's recent messages here as one text; None when the bot cannot read this channel's history."""
        try: msgs=[(m.author.id,m.content) async for m in channel.history(limit=args.scan)]
        except (discord.Forbidden,discord.NotFound,AttributeError): return None
        return user_text(msgs,member.id) or ' '
    async def read(channel,member):
        """The panel's reading of the member's recent messages here; None when the bot cannot read this channel's history."""
        t=await history(channel,member)
        return None if t is None else await asyncio.to_thread(assessor.assess,t)
    async def send_card(it,name,r):
        if not r or 'error' in r: return await it.followup.send(card_text(name,r) if r else NO_HISTORY)
        await it.followup.send(card_text(name,r),file=discord.File(await asyncio.to_thread(card_png,name,r),'card.png'))
    async def gate(it,*members):
        out=blocked(members,optouts)
        if out: await it.response.send_message(', '.join(out)+' opted out of being typed.',ephemeral=True)
        return not out

    @anywhere
    @tree.command(description='Let the bot type you again (undo /optout)')
    async def optin(it:discord.Interaction): optouts.remove(it.user.id); await it.response.send_message('You can be typed again. /optout any time.',ephemeral=True)
    @anywhere
    @tree.command(description='Stop anyone typing you with this bot')
    async def optout(it:discord.Interaction): optouts.add(it.user.id); await it.response.send_message('Nobody can type you now. /optin to undo.',ephemeral=True)
    @anywhere
    @tree.command(description='Type someone from their recent messages in this channel')
    async def typeme(it:discord.Interaction,member:discord.User=None):
        member=member or it.user
        if not await gate(it,member): return
        await it.response.defer(); await send_card(it,member.display_name,await read(it.channel,member))
    @anywhere
    @tree.command(name='ship',description='Big Five compatibility of two people')
    async def ship_(it:discord.Interaction,a:discord.User,b:discord.User):
        if not await gate(it,a,b): return
        await it.response.defer(); ra=await read(it.channel,a); rb=await read(it.channel,b) if ra else None
        if not ra or not rb: return await it.followup.send(NO_HISTORY)
        if 'error' in ra or 'error' in rb: return await it.followup.send('Not enough words from one of them.')
        s=ship(ra['big5'],rb['big5'])
        await it.followup.send('\n'.join([f'**{a.display_name} x {b.display_name}: {s["score"]}%**']+[f'Shared: {x}' for x in s['shared']]+[f'Complementary: {x}' for x in s['complement']]))
    @anywhere
    @tree.command(description='Type a block of text you paste (yours, or a character you write)')
    async def typetext(it:discord.Interaction,text:str):
        await it.response.defer(); await send_card(it,'your text',await asyncio.to_thread(assessor.assess,text))
    @anywhere
    @tree.command(name='doppelganger',description='Find the PDB strangers whose writing is closest to someone\'s recent messages')
    async def doppelganger_(it:discord.Interaction,member:discord.User=None):
        member=member or it.user
        if not await gate(it,member): return
        await it.response.defer(); t=await history(it.channel,member)
        if t is None: return await it.followup.send(NO_HISTORY)
        from pdb_ingest.encoder_text import clean
        s=clean(t,True)
        if not s.strip(): return await it.followup.send('Not enough words to find a doppelganger.')
        vec=await asyncio.to_thread(lambda:assessor.embed_fn([(s,[(0,len(s))])]))
        m=doppelganger(vec,atlas)
        await it.followup.send('\n'.join([f'**{member.display_name}\'s PDB doppelgangers** (anonymous strangers, crowd-voted types)']+
                                          [f'{i+1}. {x["mbti"]} {x["core"]} — similarity {x["similarity"]:.3f}' for i,x in enumerate(m)]))
    @anywhere
    @tree.context_menu(name='Type this message')
    async def type_message(it:discord.Interaction,message:discord.Message):
        if not await gate(it,message.author): return
        await it.response.defer(); await send_card(it,message.author.display_name,await asyncio.to_thread(assessor.assess,message.content or ' '))

    @client.event
    async def on_ready(): await tree.sync(); print(f'ready as {client.user}')
    client.run(token)

if __name__=='__main__': main()
