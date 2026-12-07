"""Read-only salary screening against cached public SalarySwish contract tables.

No source corrections, payroll aggregation or models. Exact amounts corroborate
observations, not actual payments or date-specific roster eligibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
import xml.etree.ElementTree as ET

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import pandas as pd
import requests
import bs4
from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parent
SEASONS = ['2020-21', '2021-22', '2022-23', '2023-24', '2024-25']
# Explicit discovery candidates, not automatic proof of player identity.
ALIAS_CANDIDATES = {
    'Alex Sarr':'alexandre-sarr', 'BJ Boston':'brandon-boston-jr',
    'Bones Hyland':'nahshon-bones-hyland', 'Cam Christie':'cameron-christie',
    'Cam Reynolds':'cameron-reynolds', 'Cameron Payne':'cam-payne',
    'Cameron Whitmore':'cam-whitmore', 'Cui Yongxi':'yongxi-cui',
    'Dennis Schroeder':'dennis-schroder', 'Emmanuel Mudiay':'emmanual-mudiay',
    'Enes Kanter':'enes-kanter-freedom', 'Herb Jones':'herbert-jones',
    'Ishmael Smith':'ish-smith', 'Ishmail Wainright':'ish-wainright',
    'Jeenathan Williams':'nate-williams', 'Jose Juan Barea':'jj-barea',
    'Josh Primo':'joshua-primo', 'Juan Hernangomez':'juancho-hernangomez',
    'KJ Martin':'kenyon-martin-jr', 'Louis Williams':'lou-williams',
    'Moe Harkless':'maurice-harkless', 'Patrick Mills':'patty-mills',
    'Robert Woodard':'robert-anthony-woodard-ii', 'Santiago Aldama':'santi-aldama',
    'Sasha Vezenkov':'aleksandar-vezenkov', 'Sean Chris Smith':'chris-smith',
    'Shake Milton':'malik-shake-milton', 'Timothe Luwawu':'timothe-luwawucabarrot',
    'Tre Scott':'trevon-scott', 'Wesley Iwundu':'wes-iwundu',
    'Brian Bowen':'brian-bowenii', 'Dennis Smith':'dennis-smithjr',
    'Derrick Jones':'derrick-jonesjr', 'Harry Giles':'harry-gilesiii',
    'James Ennis':'james-ennisiii', 'Kelly Oubre':'kelly-oubrejr',
    'Kevin Porter':'kevin-porterjr', 'Lonnie Walker':'lonnie-walkeriv',
    'Marvin Bagley':'marvin-bagleyiii', 'Melvin Frazier':'melvin-frazierjr',
    'Michael Porter':'michael-porterjr', 'Otto Porter':'otto-porterjr',
    'Robert Williams':'robert-williamsiii', 'Troy Brown':'troy-brownjr',
    'Wendell Carter':'wendell-carterjr',
    'Scottie Pippen Jr':'scotty-pippen-jr',
    'Xavier Tillman':'xavier-tillman-sr',
    'Jabari Smith':'jabari-smith-jr', 'Kevin Knox':'kevin-knox-ii',
}
TEAM_CODES = dict(zip([
    'Atlanta Hawks','Boston Celtics','Brooklyn Nets','Charlotte Hornets','Chicago Bulls',
    'Cleveland Cavaliers','Dallas Mavericks','Denver Nuggets','Detroit Pistons','Golden State Warriors',
    'Houston Rockets','Indiana Pacers','Los Angeles Clippers','Los Angeles Lakers','Memphis Grizzlies',
    'Miami Heat','Milwaukee Bucks','Minnesota Timberwolves','New Orleans Pelicans','New York Knicks',
    'Oklahoma City Thunder','Orlando Magic','Philadelphia 76ers','Phoenix Suns','Portland Trail Blazers',
    'Sacramento Kings','San Antonio Spurs','Toronto Raptors','Utah Jazz','Washington Wizards'],
    'ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL PHI PHX POR SAC SAS TOR UTA WAS'.split()))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalized(s):
    s = re.sub(r'#\s*\d+', '', str(s))
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = re.sub('[^a-z0-9]', '', s)
    return s


def prior_text(table):
    parts = []
    for element in table.previous_elements:
        if isinstance(element, Tag):
            if element.name == 'table':
                break
        elif str(element).strip():
            if element.find_parent('table') is not None:
                break
            parts.append(str(element).strip())
        if len(parts) > 200:
            break
    return ' '.join(reversed(parts))[-10000:]


def parse_player(html, url):
    soup = BeautifulSoup(html, 'html.parser')
    h1 = soup.find('h1')
    if h1 is None:
        raise ValueError('No player heading')
    name = h1.get_text(' ', strip=True)
    section, contract_type, records, ordinal = '', '', [], 0
    for tag in soup.find_all(['h4', 'h6', 'table']):
        if tag.name == 'h4':
            section = tag.get_text(' ', strip=True).upper()
        elif tag.name == 'h6' and 'sw_playerContract__title' in tag.get('class', []):
            contract_type = tag.get_text(' ', strip=True)
        elif tag.name == 'table':
            ordinal += 1
            trs = tag.find_all('tr')
            if not trs:
                continue
            headers = [c.get_text(' ', strip=True).upper() for c in trs[0].find_all(['th', 'td'], recursive=False)]
            if 'BASE SALARY' not in headers or 'CAP HIT' not in headers:
                continue
            # Some headings contain tooltip text: retain exact table provenance.
            base_i = headers.index('BASE SALARY')
            cap_i = headers.index('CAP HIT')
            context = prior_text(tag)
            dead = section == 'DEAD CAP'
            match = re.search(r'(?:TEAM|Signing Team)\s*:?\s*(ATL|BOS|BKN|BRK|CHA|CHO|CHI|CLE|DAL|DEN|DET|GSW|HOU|IND|LAC|LAL|MEM|MIA|MIL|MIN|NOP|NYK|OKC|ORL|PHI|PHX|PHO|POR|SAC|SAS|TOR|UTA|WAS)\b', context)
            team = match.group(1) if match else ''
            if dead:
                liable = re.search(r'\bTEAM\s*:\s*(.*?)\s+LENGTH\s*:',context)
                team_label = liable.group(1).strip() if liable else ''
                team = TEAM_CODES.get(team_label, {'LA Clippers':'LAC'}.get(team_label,team_label if team_label in TEAM_CODES.values() else ''))
            team = {'BRK':'BKN','CHO':'CHA','PHO':'PHX'}.get(team, team)
            for tr in trs[1:]:
                cells = [c.get_text(' ', strip=True) for c in tr.find_all(['th','td'], recursive=False)]
                if len(cells) <= max(base_i, cap_i):
                    continue
                season_match = re.match(r'^(20\d\d-\d\d)', cells[0])
                if not season_match or season_match.group(1) not in SEASONS:
                    continue
                def money(value):
                    m = re.search(r'\$([\d,]+)', value)
                    return int(m.group(1).replace(',', '')) if m else None
                records.append({'source_url':url, 'source_player_name':name,
                    'table_ordinal':ordinal, 'section':section,
                    'contract_type': 'Dead Cap component' if dead else contract_type,
                    'source_team_code':team, 'team_role':'liable_team' if dead else 'signing_team',
                    'season':season_match.group(1), 'base_salary':money(cells[base_i]),
                    'cap_hit':money(cells[cap_i]), 'row_text':' | '.join(cells),
                    'context_text':context})
    return name, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--resume', action='store_true', help='Reuse source snapshots; regenerate audit tables only.')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('.','..'):
        raise ValueError('Unsafe run ID')
    out = ROOT/'results'/args.run_id
    out.mkdir(parents=True, exist_ok=args.resume)
    sources = out/'sources'
    sources.mkdir(exist_ok=args.resume)
    readme = out/'README.md'
    if not readme.exists():
        readme.write_text('# Public salary audit\n\nCollection in progress. See summary.json for completion. No model training.\n', encoding='utf-8')
    manifest_path = out/'manifest.json'
    if args.resume:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        protected = {str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*')
                     if p.is_file() and 'cache' not in p.parts and '__pycache__' not in p.parts
                     and out not in p.parents and p.suffix.lower() in {'.csv','.ipynb','.py','.png','.json','.zip'}}
        manifest = {'started_utc':utc(),'status':'in_progress','sources':[], 'protected_sha256':protected,
            'python':sys.version,'interpreter':sys.executable,'cpu_threads':1,
            'scope':SEASONS,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'git_status_before':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
            'requests_version':requests.__version__,'pandas_version':pd.__version__}
    def save_manifest():
        manifest['script_sha256']=sha(Path(__file__))
        manifest['requirements_sha256']=sha(ROOT.parent/'requirements-nba.txt')
        manifest['beautifulsoup4_version']=bs4.__version__
        manifest['last_command']=subprocess.list2cmdline([sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:]])
        manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    save_manifest()
    session = requests.Session()
    session.headers['User-Agent']='ASML-NBA-academic-audit/1.0 (single-worker; cached public pages)'
    def fetch(url, filename):
        path = sources/filename
        if path.exists():
            return path.read_text(encoding='utf-8')
        if args.offline:
            raise FileNotFoundError(filename)
        response = session.get(url,timeout=(10,25))
        if response.status_code in (403,429):
            raise RuntimeError(f'Site access/rate limit: {response.status_code}; stopping requests, no bypass')
        response.raise_for_status()
        with path.open('x',encoding='utf-8') as f:
            f.write(response.text)
        manifest['sources'].append({'url':url,'retrieved_utc':utc(),'file':str(path.relative_to(out)),'sha256':sha(path)})
        save_manifest()
        time.sleep(0.75)
        return response.text
    try:
        robots = fetch('https://www.salaryswish.com/robots.txt','robots.txt')
        rp = RobotFileParser(); rp.parse(robots.splitlines())
        if not rp.can_fetch(session.headers['User-Agent'],'https://www.salaryswish.com/players/john-wall'):
            raise RuntimeError('robots.txt disallows player pages')
        sitemap = fetch('https://www.salaryswish.com/sitemap.xml','sitemap.xml')
        urls = [e.text for e in ET.fromstring(sitemap).iter() if e.tag.endswith('loc') and e.text and '/players/' in e.text]
        urls = sorted(set(u for u in urls if re.fullmatch(r'/players/[^/]+',urlparse(u).path)) |
                      {'https://www.salaryswish.com/players/kevin-knox-ii'})
        manifest['public_url_discovery_overrides']={'https://www.salaryswish.com/players/kevin-knox-ii':
            'Public web search on 2026-11-30; sitemap kevin-knox returns Player not found. Identity still pending.'}
        lookup = {}
        for url in urls:
            lookup.setdefault(normalized(url.rsplit('/',1)[1].replace('-',' ')), []).append(url)
        raw_path = ROOT/'data/raw/player_salaries_external.csv'
        raw = pd.read_csv(raw_path)
        raw['source_row_number'] = range(2,len(raw)+2)
        data = raw[raw.season.isin(SEASONS)].copy()
        data['raw_record_id']=[f'{sha(raw_path)}:{i}' for i in data.source_row_number]
        data['source_file']='data/raw/player_salaries_external.csv'
        data['normalized_name']=data.player.map(normalized)
        unique = sorted(data.normalized_name.unique())
        print(f'Scope: {len(data)} rows, {len(unique)} normalized players, {len(urls)} source URLs',flush=True)
        evidence, mapping, errors = [], {}, []
        for i, key in enumerate(unique,1):
            candidates=lookup.get(key,[])
            alias = False
            explicit={f'https://www.salaryswish.com/players/{slug}' for name,slug in ALIAS_CANDIDATES.items() if normalized(name)==key}
            if explicit:
                candidates=sorted(explicit.intersection(urls)); alias=True
            elif len(candidates)!=1:
                proposed=set()
                # Suffix expansion is discovery only: identity remains pending.
                proposed.update(u for suffix in ('jr','ii','iii','iv') for u in lookup.get(key+suffix,[]))
                candidates=sorted(proposed.intersection(urls))
                alias=bool(candidates)
            if len(candidates)!=1:
                mapping[key]={'url':'','identity_status':'no_unique_slug','source_name':''}
                continue
            url=candidates[0]
            try:
                html=fetch(url,url.rsplit('/',1)[1]+'.html')
                source_name, rows=parse_player(html,url)
                identity='alias_candidate_identity_pending' if alias else ('normalized_name_match' if normalized(source_name)==key else 'heading_name_mismatch')
                mapping[key]={'url':url,'identity_status':identity,'source_name':source_name}
                if identity in ('normalized_name_match','alias_candidate_identity_pending'):
                    evidence.extend(rows)
            except (requests.RequestException, ValueError, FileNotFoundError) as exc:
                errors.append({'normalized_name':key,'url':url,'error':str(exc)})
                mapping[key]={'url':url,'identity_status':'fetch_or_parse_error','source_name':''}
            if i%20==0:
                print(f'Players processed: {i}/{len(unique)}, evidence rows: {len(evidence)}, fetch errors: {len(errors)}',flush=True)
        ev=pd.DataFrame(evidence)
        if ev.empty:
            raise ValueError('No parsed salary evidence; do not claim an audit')
        # Two raw name variants can resolve to one cached page. This removes
        # repeated parsing of the same source row, never raw salary observations.
        ev=ev.drop_duplicates(['source_url','table_ordinal','season','row_text']).reset_index(drop=True)
        ev['evidence_id']=[f'E{i:06d}' for i in range(1,len(ev)+1)]
        # Preserve parser context to allow review of signing vs liable team.
        ev.to_csv(out/'public_contract_evidence.csv',index=False)
        indexed={}
        for row in ev.to_dict('records'):
            indexed.setdefault((row['source_url'],row['season']),[]).append(row)
        results=[]
        for row in data.to_dict('records'):
            key=row.pop('normalized_name'); match=mapping[key]
            candidates=indexed.get((match['url'],row['season']),[])
            exact=[e for e in candidates if e['base_salary']==row['salary']]
            cap=[e for e in candidates if e['cap_hit']==row['salary']]
            team=TEAM_CODES[row['team']]
            dead=[e for e in exact if e['section']=='DEAD CAP' and e['source_team_code']==team]
            same=[e for e in exact if e['section']!='DEAD CAP' and e['source_team_code']==team]
            if match['identity_status']!='normalized_name_match':
                status=match['identity_status']
            elif dead:
                status='exact_dead_cap_amount_liable_team'
            elif same:
                status='exact_base_salary_signing_team_only'
            elif exact:
                status='exact_base_salary_team_attribution_pending'
            elif cap:
                status='exact_cap_hit_only_basis_review'
            elif candidates:
                status='amount_difference_or_proration_review'
            else:
                status='no_season_evidence'
            row.update({'public_url':match['url'],'source_player_name':match['source_name'],
                'identity_status':match['identity_status'],'audit_status':status,
                'exact_base_evidence_ids':'|'.join(e['evidence_id'] for e in exact),
                'exact_cap_evidence_ids':'|'.join(e['evidence_id'] for e in cap),
                'season_evidence_ids':'|'.join(e['evidence_id'] for e in candidates),
                'source_base_candidates':'|'.join(str(v) for v in sorted({e['base_salary'] for e in candidates if e['base_salary'] is not None})),
                'has_exact_base_candidate':bool(exact), 'has_exact_cap_candidate':bool(cap),
                'amount_basis_raw':'unspecified_salary','payment_verified':False,
                'roster_effective_dates_verified':False,'fully_verified':False})
            results.append(row)
        checked=pd.DataFrame(results)
        checked.to_csv(out/'salary_record_audit.csv',index=False)
        checked.groupby(['season','audit_status']).size().rename('rows').reset_index().to_csv(out/'coverage_by_season.csv',index=False)
        # Review all rows, not only exact amount matches. Missing position is not a salary error.
        pos=pd.read_csv(ROOT/'data/raw/player_salary_positions.csv')
        pos=pos[pos.season.isin(SEASONS)].copy()
        pos['normalized_name']=pos.player.map(normalized)
        pset=set(map(tuple,pos.loc[pos.position.notna(),['season','team','normalized_name']].values))
        checked['has_cached_position']=[(r.season,r.team,normalized(r.player)) in pset for r in checked.itertuples()]
        # A separate, previously cached public source is supplementary evidence.
        # It is not a fresh fetch or proof of source independence from all vendors.
        bref_path=ROOT/'data/raw/player_salary_positions_bref.csv'
        bref=pd.read_csv(bref_path)
        bref['salary_numeric']=pd.to_numeric(bref.salary.astype(str).str.replace(r'[^0-9.]','',regex=True),errors='coerce')
        bref_lookup={}
        for r in bref.itertuples():
            if pd.notna(r.salary_numeric):
                bref_lookup.setdefault((r.season,r.team,normalized(r.player)),set()).add(int(r.salary_numeric))
        checked['cached_bref_salary_candidates']=['|'.join(map(str,sorted(bref_lookup.get((r.season,r.team,normalized(r.player)),set())))) for r in checked.itertuples()]
        checked['cached_bref_exact_amount']=[int(r.salary) in bref_lookup.get((r.season,r.team,normalized(r.player)),set()) for r in checked.itertuples()]
        checked.to_csv(out/'salary_record_audit.csv',index=False)
        checked.groupby('season').agg(rows=('player','size'),unique_players=('player_id','nunique'),
            cached_position_rows=('has_cached_position','sum')).reset_index().to_csv(out/'input_quality_by_season.csv',index=False)
        checked[checked.player_id.isna()].to_csv(out/'missing_player_id_records.csv',index=False)
        pd.DataFrame(errors,columns=['normalized_name','url','error']).to_csv(out/'fetch_errors.csv',index=False)
        checked[~checked.audit_status.str.startswith('exact_')].to_csv(out/'priority_review_queue.csv',index=False)
        # The new audit script itself can be corrected during collection;
        # its final version is hashed separately. Existing research code is protected.
        altered=[p for p,h in manifest['protected_sha256'].items()
                 if (ROOT/p).resolve()!=Path(__file__).resolve()
                 and (not (ROOT/p).exists() or sha(ROOT/p)!=h)]
        if altered:
            raise RuntimeError(f'Protected files changed: {altered}')
        assert len(checked)==len(data) and checked.raw_record_id.is_unique
        summary={'finished_utc':utc(),'scope':SEASONS,'raw_rows':len(data),
            'unique_normalized_players':len(unique),'unique_player_ids':int(data.player_id.nunique()),
            'source_player_pages':len([x for x in manifest['sources'] if '/players/' in x['url']]),
            'evidence_rows':len(ev),'status_counts':checked.audit_status.value_counts().to_dict(),
            'missing_raw_player_id_rows':int(checked.player_id.isna().sum()),
            'negative_salary_rows':int(checked.salary.lt(0).sum()),
            'zero_salary_rows':int(checked.salary.eq(0).sum()),
            'exact_base_candidate_rows':int(checked.has_exact_base_candidate.sum()),
            'exact_cap_candidate_rows':int(checked.has_exact_cap_candidate.sum()),
            'cached_bref_exact_amount_rows':int(checked.cached_bref_exact_amount.sum()),
            'fully_verified_rows':0,'protected_files_checked':len(manifest['protected_sha256']),
            'protected_files_changed':altered,'model_training':False,
            'meaning':'All input rows screened; amount agreement is not full salary/roster/payment verification.'}
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        manifest.update(status='screening_complete_manual_review_required',finished_utc=utc())
        manifest['outputs_sha256']={str(p.relative_to(out)):sha(p) for p in out.iterdir() if p.is_file() and p.name not in {'manifest.json','README.md'}}
        save_manifest()
        print(json.dumps(summary,indent=2),flush=True)
    except BaseException as exc:
        manifest.update(status='incomplete',last_error=repr(exc),last_update_utc=utc())
        save_manifest()
        raise


if __name__=='__main__':
    main()
