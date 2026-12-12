"""Bounded external-package audit and post-test exploration; never modify inputs.

Uses original six files and cached, published CSV snapshots as read-only inputs.
No external CLI, downloaded imports, installation, GPU, parallel download or Push.
"""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
EXTERNAL=ROOT/'data/nba_followup'
OLD=ROOT/'results/external_followup_audit_20261211_v1'
RUN_ID=os.environ.get('NBA_FOLLOWUP_RUN_ID','external_followup_audit_20261212_v1')
assert re.fullmatch(r'[A-Za-z0-9_-]+',RUN_ID)
OUT=ROOT/'results'/RUN_ID
S1=ROOT/'results/prediction_stage1_20261206_v2'
DATA=ROOT/'data/datasets/course_research_20261206_v6'
SEED=42

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return p.read_text(encoding='utf-8-sig')
def csv(p,**kw):return pd.read_csv(p,float_precision='round_trip',low_memory=False,**kw)
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def save(name,d):d.to_csv(OUT/name,index=False)
def table(d):
    def v(x):
        if pd.isna(x):return 'NA'
        if isinstance(x,float):return f'{x:.6f}'
        return str(x).replace('|','/').replace('\n',' ')
    return '| '+' | '.join(d.columns)+' |\n|'+'|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(v(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))+'\n'
def norm(s):
    import unicodedata
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()
    s=re.sub(r'\b(jr|sr|ii|iii|iv)\b','',s)
    return re.sub(r'[^a-z0-9]','',s)

def initialize():
    OUT.mkdir(exist_ok=False)
    for n in ['logs','sources','figures']: (OUT/n).mkdir()
    (OUT/'README.md').write_text('# External Injury Audit and Post-test Exploratory Extension\n\nRead-only external package inspection, cached source validation, bounded official sampling and independent offline analysis. Originals, frozen models and old audit files are preserved. CPU1, seed42. No installation, Push or presentation work.\n\nUse a NEW process-local NBA_FOLLOWUP_RUN_ID for a replay. From Repository root run `.venv-nba/Scripts/python.exe -B nba_payroll_roster_project/audit_external_followup_v2.py --phase audit`, then `--phase standardize`, then `--phase official_extra`. Next run analyze_nba_followup_exploratory.py, reproduce_external_injury_csv.py, finalize_external_followup_audit.py and verify_external_followup_audit_v2.py with the same interpreter and run ID. Only the official sampling phase requests PDFs; the others use local hashed caches. Audit refuses an existing output directory.\n',encoding='utf-8')
    dump(OUT/'logs/external_original_sha256.json',{p.name:sha(p) for p in EXTERNAL.iterdir() if p.is_file()})
    dump(OUT/'logs/old_archive_sha256.json',{p.relative_to(OLD).as_posix():sha(p) for p in OLD.rglob('*') if p.is_file()})
    dump(OUT/'logs/frozen_artifact_sha256.json',{str(p.relative_to(ROOT)):sha(p) for base in [S1,ROOT/'results/prediction_phase2_20261206_v3',ROOT/'results/prediction_phase3_20261207_v2'] for p in base.rglob('*') if p.is_file()})
    (OUT/'logs/audit_external_followup_v2.py').write_bytes(Path(__file__).read_bytes())

def audit():
    initialize()
    stats=[];payload={}
    for p in EXTERNAL.iterdir():
        if not p.is_file():continue
        text=read(p);payload[p.name]={'sha256':sha(p),'bytes':p.stat().st_size,'read_complete':True}
        if p.suffix=='.csv':
            d=csv(p);payload[p.name].update(rows=len(d),columns=list(d),missing=d.isna().sum().to_dict(),exact_duplicate_rows=int(d.duplicated().sum()))
            for col in d:stats.append(dict(file=p.name,rows=len(d),column=col,missing=int(d[col].isna().sum()),nonmissing_unique=int(d[col].nunique())))
    code=ast.parse(read(EXTERNAL/'nba_feature_followup.py'))
    imports=[ast.unparse(n) for n in ast.walk(code) if isinstance(n,(ast.Import,ast.ImportFrom))]
    calls=[dict(line=n.lineno,call=ast.unparse(n.func)) for n in ast.walk(code) if isinstance(n,ast.Call)]
    dump(OUT/'logs/static_code_audit.json',dict(files=payload,imports=imports,calls=calls,original_cli_executed=False,
      extra_dependency_unavailable='pyarrow/fastparquet (no installed Parquet reader)',
      unsafe_for_direct_run=['8 download threads','downloads then dynamically imports code','does not enforce supplied expected SHA','creates existing output directory and overwrites CSV','no numeric thread guard','Out and Doubtful conflated','no explicit T-60 rule','no-report versus no-player-listing indistinguishable']))
    save('external_csv_schema_audit.csv',pd.DataFrame(stats))
    expected=csv(EXTERNAL/'nba_input_manifest.csv');rows=[]
    files=[p for folder in [ROOT/'data/datasets/public_dataset_20261206_v1/sources',OLD/'sources'] for p in folder.rglob('*') if p.is_file()]+list(ROOT.glob('*.py'))
    by_name={}
    for p in files:by_name.setdefault(p.name,[]).append(p)
    for x in expected.itertuples():
        paths=by_name.get(x.file,[])
        if x.file=='salaries.csv':paths=by_name.get('NBA Player Salaries_2000-2025.csv',[])
        matches=[p for p in paths if sha(p)==x.sha256]
        rows.append(dict(file=x.file,source_url=x.url,expected_sha256=x.sha256,local_candidates=';'.join(p.relative_to(ROOT).as_posix() for p in paths),matching_local_paths=';'.join(p.relative_to(ROOT).as_posix() for p in matches),hash_verified=bool(matches),format=Path(x.file).suffix,readable_with_existing_environment=bool(matches) and not x.file.endswith('.parquet')))
    save('input_manifest_verification.csv',pd.DataFrame(rows))
    access=json.loads(read(OLD/'sources/access_log.json'));manifest=[]
    for x in access:
        p=OLD/'sources'/x['file']
        manifest.append(dict(source_url=x['url'],local_path=p.relative_to(ROOT).as_posix(),sha256=sha(p) if p.exists() else None,recorded_sha256=x.get('sha256'),cache_sha_verified=p.exists() and sha(p)==x.get('sha256'),http_status=x.get('status'),retrieved_utc=x.get('retrieved_utc'),reused_existing_cache=True))
    save('injury_source_manifest.csv',pd.DataFrame(manifest))
    dump(OUT/'logs/environment.json',dict(python=sys.version,executable_relative='.venv-nba/Scripts/python.exe',seed=SEED,cpu_threads=1,parquet_reader_available=any(importlib.util.find_spec(n) for n in ['pyarrow','fastparquet']),packages={n:__import__('importlib.metadata',fromlist=['version']).version(n) for n in ['numpy','pandas','scikit-learn','statsmodels','requests']}))
    print('External six files read completely; static review complete; inputs hash verified',sum(r['hash_verified'] for r in rows),'of',len(rows))

def games_and_times():
    games=csv(DATA/'game_level_dataset.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
    schedules=[]
    for year in range(2021,2026):
        p=(OLD/'sources'/f'{year}_schedule.json.gz') if year<2025 else ROOT/'data/datasets/public_dataset_20261206_v1/sources/A_json/2025_schedule.json.gz'
        with gzip.open(p,'rt',encoding='utf-8') as f:x=json.load(f)
        for day in x['leagueSchedule']['gameDates']:
            for g in day['games']:schedules.append(dict(game_id=g['gameId'],scheduled_tipoff_utc=g['gameDateTimeUTC']))
    times=pd.DataFrame(schedules).drop_duplicates();assert not times.game_id.duplicated().any()
    games=games[['game_id','season_end_year','game_date','home_team_id','away_team_id','home_team','away_team','home_win']].merge(times,on='game_id',how='left',validate='one_to_one')
    games.scheduled_tipoff_utc=pd.to_datetime(games.scheduled_tipoff_utc,utc=True);assert games.scheduled_tipoff_utc.notna().all()
    return games

def standardize():
    games=games_and_times();save('regular_games_and_tipoffs.csv',games)
    roster=csv(DATA/'player_salary_position.csv',dtype={'player_id':str,'team_id':str})
    ref=roster.drop(columns='season').rename(columns={'season_end_year':'season','player_name':'reference_player_name'})[['season','player_id','team_id','reference_player_name','player_salary']]
    assert not ref.duplicated(['season','player_id']).any()
    coverage=[];validations=[];selected=[];game_features=[];all_samples=[]
    for year in range(2021,2026):
        d=csv(OLD/'sources'/f'hoopr_injury_report_{year}.csv',dtype={'game_id':str,'team_id':str,'person_id':str});source_n=len(d);exactdup=int(d.duplicated().sum())
        d['source_row']=np.arange(2,len(d)+2)
        d=d.drop_duplicates(subset=[c for c in d if c!='source_row'])
        d['person_id']=d.person_id.str.replace(r'\.0$','',regex=True)
        d['team_id']=d.team_id.str.replace(r'\.0$','',regex=True)
        d['game_id']=d.game_id.str.replace(r'\.0$','',regex=True).str.zfill(10)
        missing_game=int(d.game_id.isna().sum());raw_id_cov=float(d.game_id.isin(games.game_id).mean())
        d=d[d.game_id.isin(games.loc[games.season_end_year.eq(year),'game_id'])].copy()
        d=d.rename(columns={'person_id':'player_id','current_status':'injury_status','team':'team_name','report_player_name':'player_name','game_date':'reported_game_date'})
        parsed=pd.to_datetime(d.report_datetime,errors='coerce')
        d['report_timestamp_utc']=parsed.dt.tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
        d=d.merge(games,on='game_id',how='left',validate='many_to_one')
        d['team_matches_game']=d.team_id.eq(d.home_team_id)|d.team_id.eq(d.away_team_id)
        d['game_date_matches']=pd.to_datetime(d.reported_game_date,errors='coerce').dt.date.eq(pd.to_datetime(d.game_date).dt.date)
        d['named_player']=d.player_name.notna() & ~d.player_name.str.contains('NOT YET SUBMITTED|NO INJUR',case=False,na=False)
        status=d.injury_status.fillna('Unknown').str.strip()
        notsubmitted=d.astype(str).apply(lambda c:c.str.contains('NOT YET SUBMITTED',case=False,na=False)).any(axis=1)
        d['team_report_state']=np.where(notsubmitted,'Not Yet Submitted',np.where(d.named_player,'Submitted Player Listings','Unknown'))
        d['injury_status']=status.where(status.isin(['Out','Doubtful','Questionable','Probable','Available']),'Unknown')
        d.loc[notsubmitted,'injury_status']='Not Yet Submitted'
        d=d.merge(ref,left_on=['season','player_id','team_id'],right_on=['season','player_id','team_id'],how='left',validate='many_to_one')
        d['salary_mapping_known']=d.player_salary.notna()
        d['same_season_final_roster_match']=d.reference_player_name.notna()
        # Final-roster mismatch does not prove a trade mapping error; do not reassign to final team.
        d['player_name_identity_agrees']=pd.NA
        for idx in d.index[d.reference_player_name.notna() & d.player_name.notna()]:
            name=d.at[idx,'player_name'];parts=name.split(',');name=' '.join(parts[::-1]) if len(parts)==2 else name
            a,b=norm(name),norm(d.at[idx,'reference_player_name'])
            d.at[idx,'player_name_identity_agrees']=(a==b) or (a,b) in {('nicolasclaxton','nicclaxton'),('nicclaxton','nicolasclaxton')}
        d['source_url']=f'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/nba_stats_injury_report/nba_stats_injury_report_{year}.csv'
        local=d.report_timestamp_utc.dt.tz_convert('America/New_York')
        d['official_report_url']='https://ak-static.cms.nba.com/referee/injury/Injury-Report_'+local.dt.strftime('%Y-%m-%d_%I%p')+'.pdf'
        temporal_ok=d.report_timestamp_utc.notna() & d.team_matches_game & d.game_date_matches
        named=d.named_player
        validations.append(dict(season_end_year=year,source_rows=source_n,exact_duplicate_rows=exactdup,regular_cohort_rows=len(d),excluded_rows=source_n-exactdup-len(d),missing_game_ids=missing_game,wrong_team_rows=int((~d.team_matches_game).sum()),date_conflict_rows=int((~d.game_date_matches).sum()),timestamp_missing=int(d.report_timestamp_utc.isna().sum()),post_tipoff_rows=int((d.report_timestamp_utc>=d.scheduled_tipoff_utc).sum()),player_id_missing=int((named & d.player_id.isna()).sum()),final_roster_unmatched_named_rows=int((named & ~d.same_season_final_roster_match).sum()),name_mismatch_rows=int(d.player_name_identity_agrees.eq(False).sum())))
        for mode,minutes,strict in [('T60',60,False),('T0_strict',0,True)]:
            d['prediction_cutoff_utc']=d.scheduled_tipoff_utc-pd.Timedelta(minutes=minutes)
            candidate=d[temporal_ok & (d.report_timestamp_utc.lt(d.prediction_cutoff_utc) if strict else d.report_timestamp_utc.le(d.prediction_cutoff_utc))].copy()
            # Deduplicate after join, reject genuinely conflicting status rows at a snapshot.
            # Missing IDs must not collapse different named players into one NaN group.
            candidate['player_identity_key']=candidate.player_id.where(candidate.player_id.notna(),'unresolved_name:'+candidate.player_name.fillna('').map(norm))
            key=['game_id','team_id','report_timestamp_utc','player_identity_key']
            conflict=candidate[candidate.named_player].groupby(key,dropna=False).injury_status.nunique().gt(1)
            conflict_games=set(conflict[conflict].index.get_level_values('game_id'))
            candidate=candidate[~candidate.game_id.isin(conflict_games)]
            candidate=candidate[candidate.report_timestamp_utc.eq(candidate.groupby(['game_id','team_id']).report_timestamp_utc.transform('max'))]
            candidate=candidate.drop_duplicates(['game_id','team_id','player_id','player_name','injury_status'])
            candidate['prediction_mode']=mode
            # Per-team last observation carried forward is explicit; age of report remains visible.
            candidate['minutes_before_tipoff']=(candidate.scheduled_tipoff_utc-candidate.report_timestamp_utc).dt.total_seconds()/60
            feat=games[games.season_end_year.eq(year)].copy()
            groups=[]
            for (gid,tid),g in candidate.groupby(['game_id','team_id']):
                state='Not Yet Submitted' if g.team_report_state.eq('Not Yet Submitted').any() else 'Submitted Player Listings' if g.named_player.any() else 'Unknown'
                row=dict(game_id=gid,team_id=tid,report_timestamp_utc=g.report_timestamp_utc.max(),team_report_state=state,valid_report=state=='Submitted Player Listings',report_age_minutes=g.minutes_before_tipoff.iloc[0])
                for stat in ['Out','Doubtful','Questionable','Probable','Available','Unknown']:
                    row[stat.lower()+'_count']=int((g.named_player & g.injury_status.eq(stat)).sum()) if state=='Submitted Player Listings' else np.nan
                groups.append(row)
            teams=pd.DataFrame(groups)
            for side in ['home','away']:
                block=teams.rename(columns={'team_id':side+'_team_id',**{c:side+'_'+c for c in teams if c not in ['game_id','team_id']}})
                feat=feat.merge(block,on=['game_id',side+'_team_id'],how='left',validate='one_to_one')
                feat[side+'_valid_report']=feat[side+'_valid_report'].eq(True)
                feat[side+'_team_report_state']=feat[side+'_team_report_state'].fillna('Unknown')
            feat['both_valid_reports']=feat.home_valid_report & feat.away_valid_report
            feat['prediction_mode']=mode
            for stat in ['out','doubtful','questionable','probable','available','unknown']:
                feat[stat+'_count_difference']=feat['home_'+stat+'_count']-feat['away_'+stat+'_count']
            feat['out_or_doubtful_difference']=feat.out_count_difference+feat.doubtful_count_difference
            coverage.append(dict(season_end_year=year,prediction_cutoff=mode,games_expected=len(feat),games_with_any_candidate_report=feat.home_report_timestamp_utc.notna().sum()+0 if False else int((feat.home_report_timestamp_utc.notna()|feat.away_report_timestamp_utc.notna()).sum()),home_valid_reports=int(feat.home_valid_report.sum()),away_valid_reports=int(feat.away_valid_report.sum()),both_valid_reports=int(feat.both_valid_reports.sum()),teams_covered=teams.loc[teams.valid_report,'team_id'].nunique(),player_id_coverage=float(candidate.loc[candidate.named_player,'player_id'].notna().mean()),report_timestamp_coverage=float(candidate.report_timestamp_utc.notna().mean()),injury_status_coverage=float(candidate.loc[candidate.named_player,'injury_status'].ne('Unknown').mean()),salary_mapping_coverage=float(candidate.loc[candidate.named_player,'salary_mapping_known'].mean()),raw_rows_game_id_mapping_rate=raw_id_cov,conflicting_snapshot_games_excluded=len(conflict_games),coverage_denominator='selected player listings for player/status/salary coverage; all regular games for home/away/both'))
            game_features.append(feat)
            save(f'injury_listings_{year}_{mode}.csv',candidate)
            if mode=='T60':selected.append(candidate)
    save('injury_data_coverage.csv',pd.DataFrame(coverage));save('injury_validation_results.csv',pd.DataFrame(validations))
    save('standardized_injury_listings_T60.csv',pd.concat(selected,ignore_index=True));save('standardized_injury_game_features.csv',pd.concat(game_features,ignore_index=True))
    print('Standardized cached CSV snapshots, both cutoffs; per-team statuses separate; no unlisted=Available inference.')

def official(extra=False):
    import requests,time
    rows=csv(OUT/'standardized_injury_listings_T60.csv',dtype={'game_id':str,'player_id':str,'team_id':str})
    rows=rows[rows.season_end_year.isin([2024,2025]) & rows.named_player & rows.injury_status.isin(['Out','Questionable','Doubtful','Probable','Available'])]
    samples=[]
    for year,g in rows.groupby('season_end_year'):
        choices=[('high_paid',g[g.player_salary.notna()].sort_values('player_salary',ascending=False).head(2)),('final_roster_mismatch_or_transfer',g[~g.same_season_final_roster_match].sample(n=min(2,(~g.same_season_final_roster_match).sum()),random_state=SEED)),('uncertain',g[g.injury_status.isin(['Questionable','Doubtful'])].sample(n=2,random_state=SEED)),('random',g.sample(n=3,random_state=SEED))]
        for reason,sel in choices:
            h=sel.copy();h['sample_reason']=reason;samples.append(h)
    selected=pd.concat(samples).drop_duplicates(['official_report_url','player_name','team_id'])
    if extra:
        games=csv(OUT/'regular_games_and_tipoffs.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
        td=pd.concat([games[['game_id','game_date',s+'_team_id']].rename(columns={s+'_team_id':'team_id'}) for s in ['home','away']]).sort_values(['team_id','game_date'])
        td['gap']=td.groupby('team_id').game_date.transform(lambda a:pd.to_datetime(a).diff().dt.days)
        b2b=set(map(tuple,td[td.gap.eq(1)][['game_id','team_id']].to_numpy()))
        additions=[]
        for year,g in rows.groupby('season_end_year'):
            raw=csv(OLD/'sources'/f'hoopr_injury_report_{year}.csv',dtype={'game_id':str,'team_id':str,'person_id':str})
            states=raw.groupby(['game_id','team_id','person_id']).current_status.nunique()
            changed=set(states[states.gt(1)].index)
            for reason,mask in [('within_game_status_change',[(a,b,c) in changed for a,b,c in zip(g.game_id,g.team_id,g.player_id)]),('back_to_back',[(a,b) in b2b for a,b in zip(g.game_id,g.team_id)])]:
                h=g[mask].sample(n=1,random_state=SEED).copy();h['sample_reason']=reason;additions.append(h)
        selected=pd.concat([selected,*additions]).drop_duplicates(['official_report_url','player_name','team_id'])
    save('official_sample_plan.csv',selected)
    results=[];log=[];session=requests.Session()
    for url,group in selected.groupby('official_report_url',sort=False):
        name=url.split('/')[-1];p=OUT/'sources'/name
        try:
            cached=p.exists()
            if cached:body=p.read_bytes();status=200
            else:
                res=session.get(url,timeout=(15,45));status=res.status_code;body=res.content
            log.append(dict(source_url=url,http_status=status,bytes=len(body),retrieved_utc=datetime.now(timezone.utc).isoformat() if not cached else None,reused_local_cache=cached,sha256=hashlib.sha256(body).hexdigest() if status==200 else None))
            if status in [403,429]:raise RuntimeError('Provider access restriction; stop official fetches without bypass')
            if status==200 and body.startswith(b'%PDF'):
                if not cached:p.write_bytes(body)
                text=subprocess.check_output(['pdftotext','-layout',str(p),'-']).decode('utf-8',errors='replace')
                (OUT/'sources'/(name+'.txt')).write_text(text,encoding='utf-8')
                header=re.search(r'Injury Report:\s*(\d{2}/\d{2}/\d{2})\s+(\d{1,2}:\d{2})\s*(AM|PM)',text)
                reported=pd.Timestamp(datetime.strptime(' '.join(header.groups()),'%m/%d/%y %I:%M %p'),tz='America/New_York').tz_convert('UTC') if header else pd.NaT
                for x in group.itertuples():
                    line=next((ln for ln in text.splitlines() if x.player_name.casefold() in ln.casefold()),'')
                    match=bool(line and re.search(r'\b'+re.escape(x.injury_status)+r'\b',line))
                    team_context=x.team_name in text
                    results.append(dict(season_end_year=x.season_end_year,game_id=x.game_id,player_name=x.player_name,team_name=x.team_name,status=x.injury_status,source_url=url,sample_reason=x.sample_reason,pdf_http_status=status,pdf_header_utc=reported,source_report_utc=x.report_timestamp_utc,prediction_cutoff_utc=x.prediction_cutoff_utc,header_matches_source=pd.notna(reported) and reported==pd.Timestamp(x.report_timestamp_utc),header_before_cutoff=pd.notna(reported) and reported<=pd.Timestamp(x.prediction_cutoff_utc),player_status_same_line=match,team_name_in_pdf=team_context,result='Verified Sample' if match and team_context and reported==pd.Timestamp(x.report_timestamp_utc) and reported<=pd.Timestamp(x.prediction_cutoff_utc) else 'Manual Review Required',evidence_line=line[:220]))
            else:
                for x in group.itertuples():results.append(dict(game_id=x.game_id,player_name=x.player_name,source_url=url,pdf_http_status=status,result='Insufficient Evidence'))
        except requests.RequestException as exc:
            dump(OUT/'logs/network_failure.json',dict(url=url,error=type(exc).__name__))
            raise
        time.sleep(.2)
    save('official_sample_validation.csv',pd.DataFrame(results));save('official_pdf_source_manifest.csv',pd.DataFrame(log))
    print('Official PDF sample checks:',len(results),pd.DataFrame(results).result.value_counts().to_dict())

def official_extra():official(extra=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--phase',required=True,choices=['audit','standardize','official','official_extra']);args=a.parse_args()
    if args.phase!='audit' and (OUT/'audit_manifest.json').exists():raise FileExistsError('Completed run is immutable; choose a new NBA_FOLLOWUP_RUN_ID')
    with threadpool_limits(1):globals()[args.phase]()

if __name__=='__main__':main()
