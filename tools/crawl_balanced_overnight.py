"""Overnight balanced 16-type PDB Community crawler + DeepSeek auto-labeler.

Uses PDB's server-side `type=1..16` MBTI filter + listing-level `min_listing_votes=15` pre-filtering
to balance underrepresented Sensing/Judging/Extraverted types (then top up N types), labeling each
batch with DeepSeek under a strict cumulative USD budget cap. Never touches cloud GPUs.
"""
import asyncio
import json
from pathlib import Path
import sys
import time
import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from pdb_ingest.battery import assess
from pdb_ingest.bigfive_links import BigFiveSource
from pdb_ingest.browser import browser_session
from pdb_ingest.client import PdbClient
from pdb_ingest.llm import DEFAULT_MODEL, DEFAULT_PROVIDER, OpenRouter, load_api_key
from pdb_ingest.models import AccessBlocked
from pdb_ingest.pipeline import DocumentSource, run_crawl
from pdb_ingest.store import Store
from pdb_ingest.transport import JsonTransport

DB_PATH = ROOT / 'data/pdb-top.duckdb'
SESSION_DIR = ROOT / 'data/browser'
CAP_DIR = ROOT / 'data/run-balanced'

# Priority order: rarest Sensing + Judging + Extraverted types first, then N types to scale up corpus!
# (api_type_id, sample_tag, target_new_usable_profiles)
PLAN = [
    (2,  'bal_estj', 140),  # ESTJ
    (1,  'bal_istj', 140),  # ISTJ
    (3,  'bal_isfj', 140),  # ISFJ
    (7,  'bal_estp', 130),  # ESTP
    (5,  'bal_esfp', 130),  # ESFP
    (4,  'bal_esfj', 130),  # ESFJ
    (8,  'bal_istp', 120),  # ISTP
    (10, 'bal_enfj', 120),  # ENFJ
    (6,  'bal_isfp', 110),  # ISFP
    (16, 'bal_entj', 100),  # ENTJ
    (12, 'bal_enfp',  90),  # ENFP
    (9,  'bal_infj',  90),  # INFJ
    (15, 'bal_intj',  80),  # INTJ
    (13, 'bal_intp',  80),  # INTP
    (14, 'bal_entp',  80),  # ENTP
    (11, 'bal_infp',  80),  # INFP
]

MAX_OVERNIGHT_USD = 11.50  # Strict ceiling on top of ~$3.15 already spent (~$14.65 max out of $20)


async def run_one_type(api_type: int, sample: str, target: int):
    print(f'\n=== CRAWL {sample} (api_type={api_type}, target={target}) ===', flush=True)
    for attempt in range(2):
        with Store(DB_PATH) as store:
            async with browser_session(SESSION_DIR, headless=False) as request:
                transport = JsonTransport(request, CAP_DIR, interval=2.0)
                client = PdbClient(transport, comment_limit=20, reply_limit=20, post_limit=20, sort='top', api_type=api_type)
                async with httpx.AsyncClient() as http:
                    docs = DocumentSource(http, CAP_DIR)
                    bf = BigFiveSource(http, CAP_DIR)
                    try:
                        stats = await run_crawl(
                            client, store, docs, limit=None,
                            max_profiles=target, max_comments=25, sample=sample,
                            min_words=200, require_eligible=('MBTI',),
                            smart_comments=True, max_top_pages=6,
                            creator_replies_only=True, fetch_posts=True, max_post_pages=2,
                            bigfive_client=bf, fast_skip_ineligible=True, allow_scope_change=True,
                            min_listing_votes=18, max_low_vote_pages=2,
                        )
                        print(f'  DONE {sample}: {json.dumps(stats)}', flush=True)
                        return stats, None
                    except AccessBlocked as e:
                        msg = str(e)
                        if '5 consecutive profile failures' in msg and attempt == 0:
                            print(f'  TRANSIENT PAUSE {sample}: {msg} — cooling down 90s then retrying once...', flush=True)
                        else:
                            print(f'  BLOCKED {sample}: {msg}', flush=True)
                            return None, f'AccessBlocked: {msg}'
                    except RuntimeError as e:
                        if 'HTTP 400' in str(e):
                            print(f'  OFFSET CAP reached for {sample} (normal at offset=2100), continuing to label!', flush=True)
                            return {'offset_cap': True}, None
                        print(f'  RUNTIME ERR {sample}: {e}', flush=True)
                        return None, str(e)
        await asyncio.sleep(90)
    return None, 'Transient retry exhausted'


async def label_pending(remaining_budget: float):
    if remaining_budget <= 0.10:
        return 0.0, 0
    with Store(DB_PATH) as store:
        async with httpx.AsyncClient() as http:
            llm = OpenRouter(http, load_api_key(), DEFAULT_MODEL, provider=DEFAULT_PROVIDER)
            res = await assess(
                store, llm, (), runs=1, view='raw', temperature=0.7, seed=0,
                min_words=200, concurrency=8, limit=None, prompt_version='stage3-v1',
                clean_corpus=True, max_words=4000, max_budget=remaining_budget, skip_any_assessed=True,
            )
            print(f'  LABEL BATCH: succeeded={res["succeeded"]} failed={res["failed"]} cost=${res["cost_usd"]:.4f} stopped={res["stopped"]}', flush=True)
            return float(res['cost_usd']), int(res['succeeded'])


async def main():
    t0 = time.time()
    spent = 0.0
    total_labeled = 0
    for api_type, sample, target in PLAN:
        if spent >= MAX_OVERNIGHT_USD - 0.15:
            print(f'Reached overnight budget ceiling (${spent:.2f} / ${MAX_OVERNIGHT_USD:.2f}). Stopping cleanly.', flush=True)
            break
        _, err = await run_one_type(api_type, sample, target)
        # Always label whatever we just crawled before moving on (or stopping if blocked)
        cost, n_ok = await label_pending(MAX_OVERNIGHT_USD - spent)
        spent += cost
        total_labeled += n_ok
        if err and 'AccessBlocked' in err:
            # Stop only on real auth/Cloudflare blocks, not transient per-type issues
            if any(k in err.lower() for k in ('401', '403', 'login', 'challenge', 'cloudflare', 'browser session closed')):
                print(f'Stopping crawl loop due to session block: {err}. Total labeled={total_labeled}, spent=${spent:.4f}', flush=True)
                break
            print(f'Continuing to next type after non-auth error on {sample}: {err}', flush=True)
    print(f'\n=== OVERNIGHT FINISHED in {(time.time()-t0)/60:.1f} min | newly_labeled={total_labeled} | spent=${spent:.4f} ===', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
