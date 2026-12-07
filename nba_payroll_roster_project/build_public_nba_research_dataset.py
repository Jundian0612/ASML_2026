"""Assemble a course-ready dataset from downloaded public datasets; no model fits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
from importlib.metadata import version
import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import unicodedata
import zipfile
import numpy as np
import pandas as pd
from audit_salary_public_sources import ALIAS_CANDIDATES

ROOT=Path(__file__).resolve().parent
ACQUISITION=ROOT/'data/datasets/public_dataset_20261206_v1'
SOURCES=ACQUISITION/'sources'
SEASONS=range(2021,2026)
RULE_VERSION='course-public-dataset-1.0'
SALARY_BASIS='C_published_annual_salary_reference_not_verified_base_cap_or_cash'
PAYROLL_BASIS='observed_historical_final_roster_annual_salary_reference_sum'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value):
    with path.open('x',encoding='utf-8') as f: json.dump(value,f,ensure_ascii=False,indent=2,default=str,sort_keys=True)
def normal(value):
    text=unicodedata.normalize('NFKD',str(value)).encode('ascii','ignore').decode().lower()
    text=re.sub(r'\s+(jr|sr|iii|ii|iv)\.?$','',text.replace('.',''))
    return re.sub(r'[^a-z0-9]','',text)

def alias_dictionary():
    # Reuse already documented name variants only; never import prior salaries or verification labels.
    groups=[(k,v.replace('-',' ')) for k,v in ALIAS_CANDIDATES.items()]
    groups += [('Nicolas Claxton','Nic Claxton'),('Enes Freedom','Enes Kanter Freedom'),
               ('Svi Mykhailiuk','Sviatoslav Mykhailiuk')]
    graph=defaultdict(set)
    for left,right in groups:
        a,b=normal(left),normal(right); graph[a].add(b); graph[b].add(a)
    canonical={}
    for start in graph:
        pending=[start]; found=set()
        while pending:
            x=pending.pop()
            if x in found: continue
            found.add(x); pending.extend(graph[x]-found)
        for x in found: canonical[x]=min(found)
    return canonical,groups

def position_weights(raw):
    pieces=re.findall(r'PG|SG|SF|PF|G|F|C',str(raw).upper())
    groups=set('guard' if p in ('PG','SG','G') else 'forward' if p in ('SF','PF','F') else 'center' for p in pieces)
    return {g:1/len(groups) if g in groups else 0.0 for g in ('guard','forward','center')}|{'unknown_position':float(not groups)}

def read_a(year):
    data=json.loads(gzip.decompress((SOURCES/f'A_json/{year}_team_rosters.json.gz').read_bytes()))
    rows=[]
    for team,response in data['rosters'].items():
        table=next(r for r in response['resultSets'] if r['name']=='CommonTeamRoster')
        for values in table['rowSet']:
            r=dict(zip(table['headers'],values))
            rows.append({'season_end_year':year,'season':f'{year-1}-{str(year)[2:]}',
                'player_id':str(r['PLAYER_ID']),'player_name':r['PLAYER'],'team_id':str(r['TeamID']),
                'position_raw':r.get('POSITION'),'roster_fetched_at':data.get('fetched'),
                'roster_source':f'A_json/{year}_team_rosters.json.gz'})
    data=json.loads(gzip.decompress((SOURCES/f'A_json/{year}_team_game_logs_base.json.gz').read_bytes()))
    table=data['resultSets'][0]; logs=pd.DataFrame(table['rowSet'],columns=table['headers'])
    logs['GAME_ID']=logs.GAME_ID.astype(str).str.zfill(10)
    total=len(logs); logs=logs[logs.GAME_ID.str.startswith('002')].copy()
    logs['season_end_year']=year; logs['season']=f'{year-1}-{str(year)[2:]}'
    logs['TEAM_ID']=logs.TEAM_ID.astype(str); logs['home']=logs.MATCHUP.str.contains(' vs. ',regex=False)
    logs['home_assignment_source']='A_game_log_matchup'
    logs['neutral_site']=pd.NA
    bad=logs.groupby('GAME_ID').home.sum(); bad_ids=set(bad[bad.ne(1)].index)
    schedule_path=SOURCES/f'A_json/{year}_schedule.json.gz'
    if schedule_path.exists():
        schedule=json.loads(gzip.decompress(schedule_path.read_bytes()))
        index={r['gameId']:r for day in schedule['leagueSchedule']['gameDates'] for r in day['games']}
        for gid in logs.GAME_ID.unique():
            if gid in index: logs.loc[logs.GAME_ID.eq(gid),'neutral_site']=bool(index[gid].get('isNeutral',False))
        for gid in bad_ids:
            assert gid in index,'No schedule designation for ambiguous game '+gid
            r=index[gid]; home_id=str(r['homeTeam']['teamId']); away_id=str(r['awayTeam']['teamId'])
            assert set(logs.loc[logs.GAME_ID.eq(gid),'TEAM_ID'])=={home_id,away_id}
            logs.loc[logs.GAME_ID.eq(gid),'home']=logs.loc[logs.GAME_ID.eq(gid),'TEAM_ID'].eq(home_id)
            logs.loc[logs.GAME_ID.eq(gid),'home_assignment_source']='A_existing_schedule_designation'
    assert logs.groupby('GAME_ID').home.sum().eq(1).all()
    assert logs.WL.isin(['W','L']).all() and not logs.duplicated(['GAME_ID','TEAM_ID']).any()
    return pd.DataFrame(rows),logs,{'season_end_year':year,'raw_team_game_rows':total,'regular_team_game_rows':len(logs),'excluded_other_game_type_rows':total-len(logs)}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-id',required=True); args=parser.parse_args()
    out=ROOT/'data/datasets'/args.run_id; out.mkdir(parents=True,exist_ok=False)
    (out/'README.md').write_text('# Public NBA Research Dataset\n\nBuild in progress.\n',encoding='utf-8')
    protected={str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and out not in p.parents
        and ACQUISITION not in p.parents and '__pycache__' not in p.parts and p.suffix.lower() in {'.csv','.json','.py','.ipynb','.png','.zip','.gz','.html'}}
    inputs={str(p.relative_to(ROOT)):sha(p) for p in SOURCES.rglob('*') if p.is_file()}
    for p in (ACQUISITION/'download_log.json',ROOT/'data/raw/salary_caps.csv',ROOT/'audit_salary_public_sources.py'):
        inputs[str(p.relative_to(ROOT))]=sha(p)
    acquisition_log=json.loads((ACQUISITION/'download_log.json').read_text(encoding='utf-8'))
    for entry in acquisition_log:
        if entry.get('status')==200: assert sha(SOURCES/entry['file'])==entry['sha256']
    aliases,pairs=alias_dictionary()
    dump(out/'identity_aliases.json',{'policy':'Exact normalized names or documented alias components, unique season salary row and unique NBA roster ID; no fuzzy matches, no external identity verification claim.', 'documented_pairs':pairs,'canonical_keys':aliases})
    canon=lambda v:aliases.get(normal(v),normal(v))
    salary_path=SOURCES/'edwinjeon_NBA-Salary-Prediction/data/NBA Player Salaries_2000-2025.csv'
    salary=pd.read_csv(salary_path); salary['source_row_number']=np.arange(2,len(salary)+2)
    salary=salary[salary.Season.isin(SEASONS)].copy(); salary['name_key']=salary.Player.map(canon)
    salary['exact_name_key']=salary.Player.map(normal)
    salary_conflicts=salary[salary.duplicated(['Season','name_key'],keep=False)]
    salary_conflicts.to_csv(out/'salary_join_conflicts.csv',index=False)
    safe=salary[~salary.duplicated(['Season','name_key'],keep=False)].copy()
    assert pd.to_numeric(safe.Salary,errors='coerce').gt(0).all()
    rosters=[]; logs=[]; game_filters=[]
    for year in SEASONS:
        r,g,f=read_a(year); rosters.append(r); logs.append(g); game_filters.append(f)
    roster=pd.concat(rosters,ignore_index=True); game_logs=pd.concat(logs,ignore_index=True)
    assert not roster.duplicated(['season_end_year','player_id']).any()
    roster['name_key']=roster.player_name.map(canon); roster['exact_name_key']=roster.player_name.map(normal)
    ambiguous=roster.duplicated(['season_end_year','name_key'],keep=False)
    ambiguous_keys=set(zip(roster.loc[ambiguous,'season_end_year'],roster.loc[ambiguous,'name_key']))
    safe=safe[[key not in ambiguous_keys for key in zip(safe.Season,safe.name_key)]]
    player=roster.merge(safe[['Season','name_key','Player','Salary','source_row_number','exact_name_key']],
        left_on=['season_end_year','name_key'],right_on=['Season','name_key'],how='left',validate='many_to_one',suffixes=('','_salary'))
    names=game_logs[['season_end_year','TEAM_ID','TEAM_NAME','TEAM_ABBREVIATION']].drop_duplicates()
    assert not names.duplicated(['season_end_year','TEAM_ID']).any()
    player=player.merge(names.rename(columns={'TEAM_ID':'team_id','TEAM_NAME':'team_name','TEAM_ABBREVIATION':'team_abbreviation'}),on=['season_end_year','team_id'],validate='many_to_one')
    player=player.rename(columns={'Salary':'player_salary','Player':'salary_source_player_name','source_row_number':'salary_source_row_number'})
    player['unknown_salary']=player.player_salary.isna()
    player['salary_join_method']=np.where(player.unknown_salary,'unmatched_or_ambiguous',np.where(player.exact_name_key==player.exact_name_key_salary,'unique_normalized_name_season','documented_alias_unique_name_season'))
    player['identity_status']='NBA_ID_provided_by_A_name_join_to_C_not_individual_external_verification'
    player['salary_definition']=SALARY_BASIS; player['salary_source']='edwinjeon/C_annual_salary_csv'
    player['dead_cap_status']='not_provided'; player['two_way_status']='not_provided'
    player['roster_definition']='provider_historical_final_roster_snapshot_not_game_date_membership'
    weights=pd.DataFrame(player.position_raw.map(position_weights).tolist())
    for g in ('guard','forward','center','unknown_position'): player[g+'_weight']=weights[g]
    player['unknown_position']=player.unknown_position_weight.eq(1)
    player['primary_position_group']=[next((g for g in ('guard','forward','center') if r[g+'_weight']==1),'mixed' if not r['unknown_position'] else 'unknown') for r in player.to_dict('records')]
    player=player.drop(columns=['Season','name_key','exact_name_key','exact_name_key_salary'])
    player.to_csv(out/'player_salary_position.csv',index=False)
    matched=set(zip(player.loc[~player.unknown_salary,'season_end_year'],player.loc[~player.unknown_salary,'salary_source_row_number'].astype(int)))
    salary[[key not in matched for key in zip(salary.Season,salary.source_row_number)]].to_csv(out/'salary_records_outside_roster.csv',index=False)
    standing=game_logs.groupby(['season_end_year','season','TEAM_ID']).agg(games=('GAME_ID','size'),wins=('WL',lambda v:int(v.eq('W').sum()))).reset_index().rename(columns={'TEAM_ID':'team_id'})
    standing['losses']=standing.games-standing.wins; standing['winning_percentage']=standing.wins/standing.games
    caps=pd.read_csv(ROOT/'data/raw/salary_caps.csv')
    teams=[]; scenarios=[]
    for (year,season,tid),g in player.groupby(['season_end_year','season','team_id']):
        known=g[~g.unknown_salary]; amount=known.player_salary.sum(min_count=1); count=len(g); missing=int(g.unknown_salary.sum())
        r={'season_end_year':year,'season':season,'team_id':tid,'team_name':g.team_name.iloc[0],
            'team_abbreviation':g.team_abbreviation.iloc[0],'roster_count':count,'known_salary_count':len(known),
            'unknown_salary_count':missing,'salary_player_coverage':len(known)/count,
            'position_player_coverage':1-g.unknown_position.mean(),'team_payroll':amount,
            'team_payroll_complete_case':amount if not missing else np.nan,'salary_missing_amount':np.nan if missing else 0,
            'payroll_definition':PAYROLL_BASIS,'complete_payroll_known':not missing,
            'all_financial_obligations_covered':False,'asof_pregame_available':False}
        for pos in ('guard','forward','center','unknown_position'):
            # A structural zero for a fully observed empty group is not a missing salary imputation.
            target=known[known[pos+'_weight']>0]
            r[pos+'_salary']=float((target.player_salary*target[pos+'_weight']).sum()) if len(known) else np.nan
            r[pos+'_salary_share']=r[pos+'_salary']/amount if pd.notna(amount) and amount>0 else np.nan
            r[pos+'_roster_proportion']=float(g[pos+'_weight'].sum()/count)
            r[pos+'_unknown_salary_weight']=float(g.loc[g.unknown_salary,pos+'_weight'].sum())
        r['known_salary_position_coverage']=1-r['unknown_position_salary']/amount if amount>0 else np.nan
        teams.append(r)
        sameyear=player[(player.season_end_year==year)&~player.unknown_salary]
        for quantile in (.1,.5,.9):
            # Scenario only, not a fill-in of player_salary and not a monetary confidence bound.
            hypothetical=sameyear.player_salary.quantile(quantile)
            scenario={'season':season,'team_id':tid,'quantile_scenario':quantile,'unknown_salary_count':missing,
                'observed_salary_reference_sum':amount,'hypothetical_salary_per_unknown':hypothetical,
                'scenario_extra_salary':missing*hypothetical,'scenario_total_reference':amount+missing*hypothetical,
                'scenario_is_observed_data':False,'scenario_is_valid_bound':False}
            for pos in ('guard','forward','center','unknown_position'):
                scenario[pos+'_salary_share']=(r[pos+'_salary']+r[pos+'_unknown_salary_weight']*hypothetical)/scenario['scenario_total_reference']
            scenarios.append(scenario)
    team=pd.DataFrame(teams).merge(standing,on=['season_end_year','season','team_id'],validate='one_to_one')
    team=team.merge(caps,on='season',how='left',validate='many_to_one')
    team['payroll_ratio']=team.team_payroll/team.groupby('season').team_payroll.transform('mean')
    team['salary_cap_ratio']=team.team_payroll/team.salary_cap
    team['eligible_primary']=team.salary_player_coverage.ge(.8)&team.position_player_coverage.ge(.95)
    team['eligible_sensitivity_90']=team.salary_player_coverage.ge(.9)&team.position_player_coverage.ge(.95)
    team['eligible_sensitivity_complete']=team.unknown_salary_count.eq(0)&team.unknown_position_roster_proportion.eq(0)
    team['eligible_four_season_core']=team.season_end_year.le(2024)&team.eligible_sensitivity_90
    team=team.sort_values(['season_end_year','team_id'])
    team.to_csv(out/'team_season_dataset.csv',index=False)
    pd.DataFrame(scenarios).to_csv(out/'salary_missingness_scenarios.csv',index=False)
    home=game_logs[game_logs.home].copy(); away=game_logs[~game_logs.home].copy()
    assert home.GAME_ID.is_unique and away.GAME_ID.is_unique
    games=home[['GAME_ID','season','season_end_year','GAME_DATE','TEAM_ID','TEAM_NAME','PTS','WL','neutral_site','home_assignment_source']].merge(
        away[['GAME_ID','TEAM_ID','TEAM_NAME','PTS','WL']],on='GAME_ID',suffixes=('_home','_away'),validate='one_to_one')
    assert len(games)==6000 and games.WL_home.ne(games.WL_away).all()
    games=games.rename(columns={'GAME_ID':'game_id','GAME_DATE':'game_date','TEAM_ID_home':'home_team_id',
        'TEAM_ID_away':'away_team_id','TEAM_NAME_home':'home_team','TEAM_NAME_away':'away_team',
        'PTS_home':'home_points','PTS_away':'away_points'})
    games['home_win']=games.WL_home.eq('W').astype(int); games['game_date']=games.game_date.str[:10]
    games=games.drop(columns=['WL_home','WL_away'])
    features=['team_payroll','payroll_ratio','salary_cap_ratio','guard_salary','forward_salary','center_salary',
        'guard_salary_share','forward_salary_share','center_salary_share','unknown_position_salary_share',
        'guard_roster_proportion','forward_roster_proportion','center_roster_proportion','unknown_position_roster_proportion',
        'salary_player_coverage','unknown_salary_count','eligible_primary','eligible_sensitivity_90','eligible_sensitivity_complete']
    for side in ('home','away'):
        data=team[['season','team_id']+features].rename(columns={'team_id':side+'_team_id',**{f:side+'_'+f for f in features}})
        games=games.merge(data,on=['season',side+'_team_id'],validate='many_to_one')
    for f in features[:14]: games[f+'_difference']=games['home_'+f]-games['away_'+f]
    games['eligible_primary']=games.home_eligible_primary&games.away_eligible_primary
    games['eligible_sensitivity_90']=games.home_eligible_sensitivity_90&games.away_eligible_sensitivity_90
    games['eligible_four_season_core']=games.season_end_year.le(2024)&games.eligible_sensitivity_90
    games['analysis_type']='retrospective_final_roster_annual_salary_configuration_association'
    games=games.sort_values(['game_date','game_id']); games.to_csv(out/'game_level_dataset.csv',index=False)
    quality=validate(player,team,games)
    quality.update(source_game_filters=game_filters,
        normalized_name_join_rows=int(player.salary_join_method.eq('unique_normalized_name_season').sum()),
        documented_alias_join_rows=int(player.salary_join_method.eq('documented_alias_unique_name_season').sum()),
        ambiguous_salary_name_rows=len(salary_conflicts),outside_roster_salary_rows=len(salary)-int((~player.unknown_salary).sum()))
    dump(out/'quality_summary.json',quality)
    comparisons=compare_sources(player,game_logs)
    pd.DataFrame(comparisons).to_csv(out/'dataset_comparison.csv',index=False)
    perseason=team.groupby('season').agg(teams=('team_id','size'),players=('roster_count','sum'),unknown_salary=('unknown_salary_count','sum'),
        minimum_team_salary_coverage=('salary_player_coverage','min'),primary_teams=('eligible_primary','sum'),
        sensitivity90_teams=('eligible_sensitivity_90','sum'),complete_case_teams=('eligible_sensitivity_complete','sum')).reset_index()
    perseason.to_csv(out/'quality_by_season.csv',index=False)
    write_reports(out,quality,comparisons,perseason,player,team,games)
    dump(out/'feature_allowlists.json',{
        'team_season_target':'winning_percentage','team_season_primary_features':['salary_cap_ratio','guard_salary_share','forward_salary_share','guard_roster_proportion','forward_roster_proportion','salary_player_coverage'],
        'team_season_reference_feature':'team_payroll','game_target':'home_win',
        'game_primary_features':['salary_cap_ratio_difference','guard_salary_share_difference','forward_salary_share_difference','guard_roster_proportion_difference','forward_roster_proportion_difference','home_salary_player_coverage','away_salary_player_coverage'],
        'excluded_predictors':['wins','losses','winning_percentage','home_points','away_points','home_win','game_id','team_id','season','game_date'],
        'composition_rule':'Omit one complete composition component; do not jointly include all shares with intercept. Money and share alternatives are separate feature blocks.'})
    snap=out/'source_code'; snap.mkdir(); shutil.copyfile(__file__,snap/Path(__file__).name)
    (snap/'README.md').write_text('# Build source snapshot\n\nRestore to the original NBA project-root location in a reproduction copy. Downloaded sources are hash-locked in the parent manifest; this builder is offline.\n',encoding='utf-8')
    assert not [p for p,h in protected.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    manifest={'status':'complete','dataset_version':args.run_id,'rule_version':RULE_VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
        'scope':['2020-21','2021-22','2022-23','2023-24','2024-25'],'python':sys.version,'interpreter':sys.executable,
        'cpu_threads':1,'models_trained':False,'network_used_by_builder':False,'packages':{n:version(n) for n in ['pandas','numpy','scikit-learn','statsmodels','xgboost']},
        'salary_basis':SALARY_BASIS,'payroll_basis':PAYROLL_BASIS,'quality':quality,
        'salary_data_sources':['C GitHub annual salary supplement'],'roster_and_game_source':'A existing published JSON snapshots',
        'license_notes':{'C_Kaggle':'CC0: Public Domain per downloaded metadata; GitHub supplement has no separate explicit license detected',
            'A':'No repository-wide data license found in pinned tree; preserve provenance, do not imply unrestricted redistribution',
            'D':'No repository-wide data license found; bundled chart license does not license data'},
        'inputs_sha256':inputs,'protected_files_sha256':protected,'protected_files_changed':[],
        'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'git_dirty_status':subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        'outputs_sha256':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}}
    dump(out/'dataset_manifest.json',manifest); print(json.dumps(quality,indent=2))

def validate(player,team,games):
    assert len(player)==2583 and len(team)==150 and len(games)==6000
    assert not player.duplicated(['season','player_id']).any() and not team.duplicated(['season','team_id']).any() and games.game_id.is_unique
    assert player.player_id.notna().all() and team.team_id.notna().all()
    assert player.loc[player.unknown_salary,'player_salary'].isna().all()
    assert player.loc[~player.unknown_salary,'player_salary'].gt(0).all()
    assert games.home_win.eq((games.home_points>games.away_points).astype(int)).all()
    assert games.game_id.str.startswith('002').all() and team.groupby('season').team_id.nunique().eq(30).all()
    assert team.loc[team.season=='2020-21','games'].eq(72).all() and team.loc[team.season!='2020-21','games'].eq(82).all()
    money=[p+'_salary' for p in ('guard','forward','center','unknown_position')]
    shares=[p+'_salary_share' for p in ('guard','forward','center','unknown_position')]
    proportions=[p+'_roster_proportion' for p in ('guard','forward','center','unknown_position')]
    assert np.allclose(team[money].sum(axis=1),team.team_payroll)
    assert np.allclose(team[shares].sum(axis=1),1) and np.allclose(team[proportions].sum(axis=1),1)
    assert team.wins.sum()==6000 and team.losses.sum()==6000
    assert team.team_payroll.notna().all() and team.salary_cap.notna().all()
    return {'player_rows':len(player),'team_season_rows':len(team),'regular_season_games':len(games),
        'known_salary_rows':int((~player.unknown_salary).sum()),'unknown_salary_rows':int(player.unknown_salary.sum()),
        'salary_player_coverage':float((~player.unknown_salary).mean()),'position_coverage':float((~player.unknown_position).mean()),
        'nba_player_id_coverage':1.0,'primary_team_seasons':int(team.eligible_primary.sum()),'primary_games':int(games.eligible_primary.sum()),
        'sensitivity90_team_seasons':int(team.eligible_sensitivity_90.sum()),'sensitivity90_games':int(games.eligible_sensitivity_90.sum()),
        'complete_case_team_seasons':int(team.eligible_sensitivity_complete.sum()),'models_trained':False}

def compare_sources(player,logs):
    rows=[]
    a={'dataset':'A prepared JSON','actual_read':True,'target_player_rows':len(player),'team_seasons':150,'games':6000,
       'player_id_coverage':1.0,'position_coverage':float((~player.unknown_position).mean()),'salary_coverage':None,
       'salary_basis':'No salary values read from A; Parquet financial tables not used',
       'transfer_handling':'Historical final roster snapshot; no reconstruction of game-date membership',
       'dead_cap':'not included in roster cohort','two_way':'may be on roster; contract flag not provided',
       'license':'No root data license in downloaded tree','decision':'Select IDs/rosters/positions/games; JSON avoids installing Parquet engine'}
    rows.append(a)
    rows.append({'dataset':'B Kaggle/Hugging Face','actual_read':False,'salary_basis':'not assessable','decision':'Kaggle 403 / HF 401; no bypass and no quality claims'})
    z=zipfile.ZipFile(SOURCES/'C_kaggle.zip'); c=pd.read_csv(z.open(z.namelist()[0])); target=c[c.Year.isin(SEASONS)]
    git=SOURCES/'edwinjeon_NBA-Salary-Prediction/data/NBA Player Stats and Salaries_2000-2025.csv'
    assert hashlib.sha256(z.read(z.namelist()[0])).hexdigest()==sha(git)
    rows.append({'dataset':'C Kaggle merged = GitHub merged','actual_read':True,'all_rows':len(c),'target_player_rows':len(target),
        'team_seasons':target.groupby('Year').Team.nunique().sum(),'games':0,'players':target.Player.nunique(),
        'player_id_coverage':0.0,'position_coverage':float(target.Pos.notna().mean()),'salary_coverage':float(target.Salary.notna().mean()),
        'missing_cells':int(target.isna().sum().sum()),'duplicate_player_season':int(target.duplicated(['Year','Player']).sum()),
        'salary_basis':'Published annual salary, financial accounting basis unspecified',
        'transfer_handling':'One Player/Year row and one team; no all-stint roster history','dead_cap':'no separate field','two_way':'no separate field',
        'license':'Kaggle metadata CC0; identical GitHub copy is not an independent source','decision':'Comparison and sensitivity alternative; not roster census; do not add missing salaries as zero'})
    salary=pd.read_csv(SOURCES/'edwinjeon_NBA-Salary-Prediction/data/NBA Player Salaries_2000-2025.csv'); salary=salary[salary.Season.isin(SEASONS)]
    rows.append({'dataset':'C GitHub annual salary supplement','actual_read':True,'target_player_rows':len(salary),
        'players':salary.Player.nunique(),'player_id_coverage':0.0,'position_coverage':0.0,'salary_coverage':float(salary.Salary.notna().mean()),
        'duplicate_player_season':int(salary.duplicated(['Season','Player']).sum()),'salary_basis':SALARY_BASIS,
        'transfer_handling':'Annual amount attached to final-roster NBA ID, not allocated cash liability',
        'dead_cap':'no separate field; off-roster salary rows kept separately','two_way':'no separate field; unknown retained',
        'license':'Same publisher links GitHub from CC0 Kaggle metadata; supplement itself has no explicit standalone license',
        'decision':'Select as sole salary source; larger coverage than merged C; no mixing with old salaries'})
    base=SOURCES/'com-480-data-visualization_HoopViz/src/data'
    dp=pd.read_csv(base/'player_seasons.csv'); dt=pd.read_csv(base/'team_seasons.csv'); dg=pd.read_csv(base/'team_games.csv'); dm=pd.read_csv(base/'players_metadata.csv')
    dp=dp[dp.season.between(2020,2024)&dp.gameType.eq('Regular Season')]; dt=dt[dt.season.between(2020,2024)&dt.gameType.eq('Regular Season')]; dg=dg[dg.season.between(2020,2024)&dg.gameType.eq('Regular Season')]
    dp=dp.merge(dm[['personId','position']],on='personId',how='left',validate='many_to_one')
    rows.append({'dataset':'D HoopViz','actual_read':True,'target_player_rows':len(dp),'players':dp.personId.nunique(),
        'team_seasons':len(dt),'games':dg.gameId.nunique(),'player_id_coverage':float(dp.personId.notna().mean()),
        'position_coverage':float(dp.position.notna().mean()),'salary_coverage':float(dp.salary.notna().mean()),
        'duplicate_player_season':int(dp.duplicated(['season','personId']).sum()),'missing_cells':int(dp.isna().sum().sum()),
        'salary_basis':'Documented average salary; no clear cap/base/dead split',
        'transfer_handling':'Player-season aggregation lacks team ID; metadata position is not historical stint',
        'dead_cap':'no separate field','two_way':'no separate field','license':'No root data license found; chart license is not dataset license',
        'decision':'Not selected: incomplete season/game counts and ambiguous team salary aggregation'})
    dt.groupby('season').agg(teams=('teamId','nunique'),team_game_sum=('gamesPlayed','sum'),salary_known=('salary','count')).to_csv(ACQUISITION/'D_actual_season_coverage.csv') if not (ACQUISITION/'D_actual_season_coverage.csv').exists() else None
    return rows

def table(df):
    return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns)]+['| '+' | '.join(str(v) for v in r)+' |' for r in df.itertuples(index=False,name=None)])

def write_reports(out,q,comparisons,perseason,player,team,games):
    comparison=pd.DataFrame(comparisons)
    (out/'dataset_comparison.md').write_text('# Existing Dataset Comparison\n\n實際下載與讀取後比較；B 未能下載，不從網站描述臆測品質。\n\n'+
        table(comparison[['dataset','actual_read','target_player_rows','team_seasons','games','player_id_coverage','position_coverage','salary_coverage']].fillna('not available'))+
        '\n\n完整 missing、duplicate、transfer、Dead Cap、Two-Way、license、選擇理由見 dataset_comparison.csv。\n\n'
        'A：實際使用已發布 JSON roster／game logs，不安裝 Parquet 套件；沒有讀取 A 的 bbref_salaries Parquet，也沒有採用其薪資。B：Kaggle 403／HF 401，停止該 dataset，不繞過。\n\n'
        'C：Kaggle merged CSV 與固定 commit 的 GitHub merged CSV SHA-256 相同；不是兩份獨立證據。Merged C 有 Year／Team／Pos／Salary，但缺 Player ID、Game ID，且只是統計與薪資交集；其 100% salary completeness 是條件式樣本完整，不代表全球員 coverage。GitHub salary-only 補充檔較大，以其作唯一薪資來源。\n\n'
        'D：實際資料的部分目標賽季比賽數不足，player-season 沒 team_id，team salary 定義為 average；因此不直接用其勝率或薪資總額。A、D 無 repository-wide 資料授權，不能把公開存取當成任意再散布許可。C Kaggle metadata 標 CC0，但 GitHub supplement 未另列獨立授權；此為本地課程研究版本，未公開上傳。\n\n'
        '來源：[A](https://github.com/llimllib/nba_data/)、[A dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)、[B Kaggle](https://www.kaggle.com/datasets/mrbridge/nba-salary-cap-contracts-2016-2026)、[B HF](https://huggingface.co/datasets/Mr-Bridge/nba-salary-cap-contracts-2016-2026)、[C Kaggle](https://www.kaggle.com/datasets/ratin21/nba-player-stats-and-salaries-2000-2025)、[C GitHub](https://github.com/edwinjeon/NBA-Salary-Prediction)、[D](https://github.com/com-480-data-visualization/HoopViz/tree/main/data)。\n',encoding='utf-8')
    (out/'dataset_selection_report.md').write_text('# Dataset Selection\n\n選擇 A 的既有歷史名單／位置／比賽 JSON ＋ C 的 GitHub 年度薪資補充 CSV。完整保留 2020-21 至 2024-25、150 team-season、6,000 場，沒有重做合約／交易歷史或舊薪資查核。\n\n'
        f'整合 {q["player_rows"]:,} 個 roster player-season；薪資姓名連結成功 {q["known_salary_rows"]:,} 列，未知 {q["unknown_salary_rows"]:,} 列。NBA ID 由 A 提供；姓名連結只用重音／標點／後綴正規化及既有明列別名，要求同季唯一來源列與唯一 roster ID，不用 fuzzy matching，也不宣稱個別外部身分驗證。\n\n'
        '**必要研究變數調整：** Team Payroll 改為「已觀測季末名單年度薪資參考總額」；同一 cohort 的 Guard／Forward／Center 金額與 share 分母一致。不是 Cap Hit、實付、Tax Payroll 或包含 Dead Cap 的完整 Team Payroll。Salary Cap Ratio 僅為此薪資參考總額／同季 cap；Payroll Ratio 為同季平均參考總額的倍數。\n\n'
        '轉隊球員按 A 的唯一歷史 final-roster snapshot 歸屬一次，不重建逐場在隊日期，不按出場場次分攤年薪。名單外 C 薪資另存 salary_records_outside_roster.csv，不硬塞到球隊、不判為錯誤或 0。位置採 A 的歷史名單欄位，混合 G-F／F-C 等平均分配到不同大類；Unknown 保留。\n\n'
        f'主分析預先採球員數薪資 coverage ≥80%、位置 coverage ≥95%：{q["primary_team_seasons"]} team-season／{q["primary_games"]} games；敏感度採 ≥90% 與完整列，不能根據模型結果調整門檻。這些門檻不是全球員真實薪資金額 coverage。\n\n'
        '**立即實驗建議：** 先以 2020-21 至 2023-24 的四季高 coverage core（120 team-season、4,770 games）開始；五季 ≥80% 視為 extension。2024-25 有 74 個未知薪資，≥90% 只剩 1 隊，因此不能宣稱嚴格 coverage 的 2024-25 game holdout 仍可用。五季 extension 的 2024-25 排除 Detroit，保留 29 隊／1,148 場；不以測試結果挑選門檻。\n\n'
        '年度特徵重複到所有單場僅支持 retrospective association；沒有當場 roster／availability／薪資期間，不能說賽前預測或球員薪資的因果效果。最重要限制是季末 roster 的選擇與當季結果可能共同決定；更多場次不增加獨立的年度財務樣本數。\n',encoding='utf-8')
    (out/'data_quality_report.md').write_text('# Data Quality Report\n\n'+table(perseason)+'\n\n'
        f'薪資列 coverage：{q["salary_player_coverage"]:.2%}；Position coverage：{q["position_coverage"]:.2%}；NBA Player ID coverage：100%。這些分母是 A 的 final roster，不是全季所有曾出賽／領薪的人。\n\n'
        '已檢查：player-season、team-season、game_id 唯一；30 隊 × 5 季；72／82 場及總勝負對帳；一場一列、主客結果相反；6,000 場只含 002 Regular Season，排除其他前綴；位置金額／share 與同口徑分母對帳，含 Unknown 後總和為 1；合併以 many-to-one／one-to-one 驗證，不將薪資乘開。2024-25 有 5 場雙方都標客隊的中立場，改用 A 已發布 schedule 的官方主客 designation；沒有任意指定。neutral_site 僅 2024-25 由該 schedule 完整確認，其他年度留 Unknown，不推定為 False。\n\n'
        '缺少薪資的 player_salary 維持空白。team_payroll 是已知列小計；只要有未知薪資，team_payroll_complete_case 與 salary_missing_amount 留空，不宣稱完整。各位置另有 unknown_salary_weight；沒有 unknown position 並不代表沒有薪資缺漏。Known-position share 是已知薪資內的份額，不是完整真實 Payroll 份額。\n\n'
        'salary_missingness_scenarios.csv 提供三種純假設情境：每個未知球員的薪資等於同季已知名單薪資的 P10／P50／P90，計算總額與位置 share 可能變動。不是原資料補值、不是實際金額、不是上下界／信賴區間，也不直接當模型 features。未知值仍留空。\n\n'
        'D 的實際 season team-game sums 已記於來源評估，不能因檔名含完整季便信任勝率。A 首次試取錯誤檔名（多了 regular_season）收到 object-store 403，改用供應者程式明列的正確檔名後成功；不是繞過存取控制。B 的 401／403 保留且未重試。\n\n'
        '本輪不要求任何舊薪資驗證率，不使用先前 salary-validation 通過／失敗標記過濾新薪資，也不逐人核對來源。限制包括薪資 basis 未明、Two-Way／Dead Cap 未獨立提供、姓名連結可有誤差、季末名單不等於逐場陣容、未知薪資金額無法從筆數推知。\n',encoding='utf-8')
    dictionary={'season':'NBA season label; end-year table convention is explicit','season_end_year':'2021 means 2020-21',
        'player_id':'NBA ID provided by A; string, no synthetic number','player_name':'A historical roster name',
        'team_id':'NBA franchise ID from A; string','team_name':'Historical full name from A game logs',
        'player_salary':SALARY_BASIS+'; USD, missing stays blank','position_raw':'A historical CommonTeamRoster POSITION',
        'team_payroll':PAYROLL_BASIS+'; USD known-value subtotal, not full economic payroll',
        'winning_percentage':'Regular-season wins / games reconstructed from A game logs','payroll_ratio':'Observed reference sum / same-season league mean observed reference sum',
        'salary_cap_ratio':'Observed annual salary reference sum / existing same-season salary_cap; not official cap charge ratio',
        'game_id':'10-digit NBA identifier; only 002 prefix included','game_date':'NBA game date as published, first ISO date component',
        'home_team':'A home-designated team name','away_team':'A away-designated team name','home_win':'1 if home points > away points; target only',
        'home_points':'Outcome audit only; forbidden predictor','away_points':'Outcome audit only; forbidden predictor',
        'salary_player_coverage':'Known salary players / final-roster players, not monetary coverage',
        'unknown_salary_count':'Number of roster players with no uniquely joinable salary','unknown_salary':'True if player_salary missing',
        'complete_payroll_known':'True only when all sampled roster salaries known; does not include all financial obligations',
        'team_payroll_complete_case':'Null when any sampled salary missing; otherwise same subtotal',
        'salary_missing_amount':'Unknown if any salary missing; known zero only when no missing players',
        'eligible_primary':'Coverage >= .80 and position coverage >= .95; both teams required for a game',
        'eligible_sensitivity_90':'Coverage >= .90 and position coverage >= .95',
        'eligible_sensitivity_complete':'No unknown salary or position in sampled team roster',
        'dead_cap_status':'Not provided; never infer zero dead cap','two_way_status':'Not provided; no automatic classification'}
    lines=['# Data Dictionary','',table(pd.DataFrame([{'field':k,'definition':v} for k,v in dictionary.items()])),
        '', '## 系列欄位','',
        '- guard／forward／center／unknown_position_weight：每球員位置權重，合計 1；PG／SG 為 Guard，SF／PF 為 Forward。混合大類平均分配。',
        '- *_salary：同一 final-roster cohort 內已知 player_salary × position weight 的總和；未知球員未補 0。無已知符合者的 0 是結構性已知小計，另報未知權重。',
        '- *_salary_share：上述金額／team_payroll，表示已知薪資配置；*_roster_proportion：全體 unique final-roster players 的位置權重占比。',
        '- home_*／away_*：連到同季球隊特徵；*_difference＝home−away。分析單位仍是一場一列。',
        '- salary_source_row_number／salary_source_player_name：C CSV 原始行與原名；salary_join_method 記錄 unique normalized／documented alias／unmatched。',
        '- roster_fetched_at：A 供應者取得快照時間，不是賽前可得日期。asof_pregame_available=False。',
        '- home_assignment_source：一般由 A game-log matchup，5 場例外由同一供應者現成 schedule 的官方 designation；不等於實際主場優勢。neutral_site 僅 2024-25 有 schedule 佐證，其他年度留空。',
        '- analysis_type：完整年度／季末配置的回溯性關聯；不得宣稱當日可用薪資、Actual Cash Paid 或完整合約責任。',
        '', '完整欄名清單另見 column_inventory.json；SHA-256、來源固定 Git tree、下載日期／狀態及套件版本見 dataset_manifest.json 與原始 download_log.json。']
    (out/'data_dictionary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(out/'column_inventory.json',{'player_salary_position.csv':player.columns.tolist(),'team_season_dataset.csv':team.columns.tolist(),'game_level_dataset.csv':games.columns.tolist()})
    (out/'model_experiment_plan.md').write_text('# 可直接開始的模型實驗計畫（未訓練）\n\n'
        '研究資料：本 run；seed=42，CPU threads=1，RF／XGBoost n_jobs=1，XGBoost device=cpu、tree_method=hist。先套預先宣告的 eligibility，再凍結樣本與 feature blocks。\n\n'
        'Team-season：target winning_percentage。Baseline 為訓練平均勝率；依序比較 Linear Regression、Random Forest Regression、XGBoost Regression。Money block 用 salary_cap_ratio；配置 block 用 Guard／Forward salary share、Guard／Forward roster proportion 及 salary coverage。保留 Center／Unknown 作參考，不能全套 share、金額、sum 同時丟入含 intercept 的線性模型。報 MAE、RMSE、Out-of-sample R²，並檢查殘差與超出 [0,1] 的預測比例。\n\n'
        'Game-level：target home_win。Baseline 為訓練主場勝率；Logistic Regression、Random Forest Classifier、XGBoost Classifier 使用 A−B 的同口徑財務／位置差值與 coverage。報 ROC-AUC、PR-AUC、Accuracy、F1、Log Loss、Brier／calibration；0.5 threshold 預先固定，不依 test 調整。比分、當季最終勝率、wins／losses 不作 features。\n\n'
        'Split：2020-21～2022-23 development train，2023-24 validation，2024-25 為已曾檢視的固定 evaluation season，不能重新稱全新未見 holdout。可用前四季 rolling-origin 檢查穩定性，再凍結主模型評估最後一季；如需嚴格 untouched test，要另外保留未使用期間。不得隨機拆 games 當唯一評估，scaling／imputation／調參只 fit training folds。\n\n'
        '避免複雜搜尋：首輪固定 LR／Logistic；RF n_estimators=300、max_depth=3、min_samples_leaf=5（回歸）或 50（分類）；XGBoost n_estimators=200、max_depth=2、learning_rate=.03、subsample=.8、colsample_bytree=.8、reg_lambda=10。這些為預設待測設定，未選為最佳參數。以時間及 team-season 相依性解讀，不給 iid-game 的虛假精準區間。\n\n'
        'Sensitivity：coverage .80／.90／完整名單、只用 normalized-name joins、移除所有 alias joins、改用 C merged 的單隊年度 sample（另建 run、不混薪資）、對 missingness 情境的總額／位置排名變動。主結果先研究 observed roster salary configuration；若其與官方 Team Payroll 不同，不改名稱掩蓋。全程 retrospective association，不做因果或賽前預測聲明。\n',encoding='utf-8')
    with (out/'model_experiment_plan.md').open('a',encoding='utf-8') as f:
        f.write('\n## 資料 coverage 後的可行實驗順序\n\n先使用 eligible_four_season_core：2020-21～2021-22 訓練、2022-23 validation、2023-24 固定 evaluation；最終模型可合併前三季再評估第四季。這是已檢視的歷史評估，不聲稱全新 untouched test。四季含 120 team-season／4,770 games；regression 初始 train 60 rows，需限制複雜度並以簡單模型為主。\n\n2024-25 僅作五季 extension 的固定 retrospective 評估，coverage ≥80% 為 29 隊／1,148 games。≥90% 僅 1 隊、可配對 games 為 0；complete-case 為 0 隊，不能在該季硬算這兩種敏感度的分類分數或 regression R²。四季與五季的模型分數不可冒稱同一測試樣本比較。5 場由 schedule 指定主隊的中立場可另作排除敏感度，不能將行政 home designation 解釋為實際主場優勢。\n')
    (out/'README.md').write_text('# ASML 課程研究 Dataset：2020-21 至 2024-25\n\n'
        '選擇 A 的已整理 JSON 名單／比賽及 C 的年度薪資 CSV；完整保留舊 raw、baseline、查核結果，不重建合約交易資料庫。主要輸出：player_salary_position.csv、team_season_dataset.csv、game_level_dataset.csv。\n\n'
        '先讀 [選擇報告](./dataset_selection_report.md)、[資料比較](./dataset_comparison.md)、[品質報告](./data_quality_report.md)、[欄位定義](./data_dictionary.md)、[模型實驗計畫](./model_experiment_plan.md)。\n\n'
        '重現：先保留 hash-locked acquisition folder，從 ASML_2026 根目錄執行，新 run ID 不得重複：\n\n```powershell\n.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\build_public_nba_research_dataset.py --run-id NEW_UNIQUE_RUN_ID\n```\n\n'
        'Python 3.14、CPU 單執行緒、離線 builder、未安裝套件或訓練模型。team_payroll 為 observed final-roster annual salary reference subtotal，不是完整 Cap／cash Payroll；未知保留，所有逐場特徵僅作 retrospective association。\n',encoding='utf-8')

if __name__=='__main__': main()
