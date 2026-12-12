"""Read-only scientific checks for completed extension; never fit or predict."""
from complete_extension_verification import *
import re

def main(preflight=False):
    protected=json.loads((OUT/'logs/protected_inputs_before.json').read_text(encoding='utf8'))
    for key,value in protected.items():assert sha(ROOT/key)==value,key
    comparisons=0
    for predfile,metricfile in [('feature_block_predictions.csv','feature_block_metrics.csv'),('remaining16_predictions.csv','remaining16_reproduction.csv'),('exact_upstream_retention_predictions.csv','exact_upstream_retention_diagnostic.csv')]:
        p=read(OUT/predfile);m=read(OUT/metricfile)
        for (task,year,name),g in p.groupby(['task','evaluation_season_end','model']):
            assert not g.row_id.duplicated().any()
            row=m[(m.task==task)&m.evaluation_season_end.eq(year)&m.model.eq(name)].iloc[0]
            assert len(g)==row.n_evaluation
            vals=dict(rmse=np.sqrt(np.mean((g.actual.to_numpy()-g.prediction.to_numpy())**2)),mae=np.mean(np.abs(g.actual-g.prediction))) if task=='A' else cmetrics(g.actual,g.prediction)
            for k,v in vals.items():
                if k in row and pd.notna(row[k]):assert abs(v-row[k])<1e-12,(name,year,k,v,row[k]);comparisons+=1
    p=read(PRIOR/'exploratory_model_predictions.csv');m=read(OUT/'T60_full_metrics.csv')
    for r in m.itertuples():
        g=p[p.model.eq(r.model)&p.evaluation_season_end.eq(r.evaluation_season_end)]
        for k,v in cmetrics(g.actual,g.prediction).items():assert abs(v-getattr(r,k))<1e-12;comparisons+=1
    orig=read(OUT/'external40_final_verification.csv');assert len(orig)==40
    assert orig.primary_loss_reproduced_9dp.all() and orig.reproduced_9dp.sum()==39
    annual=read(OUT/'salary_concentration_enriched.csv')
    assert len(annual)==150 and annual.groupby('season_end_year').size().eq(30).all()
    assert annual[['hhi','normalized_hhi','gini']].ge(0).all().all()
    assert annual[['hhi','normalized_hhi','gini']].le(1).all().all()
    assert (annual.top1_salary_share<=annual.top3_salary_share).all() and (annual.top3_salary_share<=annual.top5_salary_share).all()
    players=read(OUT/'player_salary_exact_minutes.csv');assert len(players)==2583 and players.player_salary.isna().sum()==78
    assert players.loc[players.season_end_year.eq(2025),'minutes_share'].isna().all()
    assert np.allclose(annual.normalized_hhi,(annual.hhi-1/annual.known_salary_players)/(1-1/annual.known_salary_players))
    c=read(OUT/'consolidated_research_comparison.csv')
    scored=c.baseline_performance.notna()
    assert np.allclose(c.loc[scored,'absolute_improvement'],c.loc[scored,'baseline_performance']-c.loc[scored,'extended_performance'])
    assert np.allclose(c.loc[scored,'relative_improvement'],c.loc[scored,'absolute_improvement']/c.loc[scored,'baseline_performance'])
    # Independently verify latest pre-cutoff timestamp against raw CSV (not just
    # check that already-selected timestamps happen to precede the cutoff).
    games=read(PRIOR/'regular_games_and_tipoffs.csv',dtype={'game_id':str,'home_team_id':str,'away_team_id':str})
    selected=read(PRIOR/'standardized_injury_listings_T60.csv',dtype={'game_id':str,'team_id':str})
    for year in [2024,2025]:
        raw=read(OLD/'sources'/f'hoopr_injury_report_{year}.csv',dtype={'game_id':str,'team_id':str},usecols=['game_id','team_id','report_datetime','game_date'])
        raw.game_id=raw.game_id.str.replace(r'\.0$','',regex=True).str.zfill(10)
        raw.team_id=raw.team_id.str.replace(r'\.0$','',regex=True)
        raw=raw[raw.game_id.isin(games.loc[games.season_end_year.eq(year),'game_id'])]
        raw=raw.rename(columns={'game_date':'reported_game_date'}).merge(games,on='game_id',validate='many_to_one')
        raw['rt']=pd.to_datetime(raw.report_datetime).dt.tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
        cutoff=pd.to_datetime(raw.scheduled_tipoff_utc,utc=True)-pd.Timedelta(minutes=60)
        raw=raw[raw.rt.le(cutoff)&(raw.team_id.eq(raw.home_team_id)|raw.team_id.eq(raw.away_team_id))&pd.to_datetime(raw.reported_game_date).dt.date.eq(pd.to_datetime(raw.game_date).dt.date)]
        expected=raw.groupby(['game_id','team_id']).rt.max().sort_index()
        actual=selected[selected.season_end_year.eq(year)].assign(rt=lambda d:pd.to_datetime(d.report_timestamp_utc,utc=True)).groupby(['game_id','team_id']).rt.max().sort_index()
        assert expected.equals(actual),('Latest available pre-cutoff timestamp mismatch',year)
    missinglinks=[]
    for p in OUT.glob('*.md'):
        s=p.read_text(encoding='utf8');assert s.count('$$')%2==0,p.name
        for link in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)',s):
            if link.startswith(('http:','https:','#')):continue
            target=link.split('#')[0]
            if preflight and target=='completion_manifest.json':continue
            if target and not (p.parent/target).exists():missinglinks.append([p.name,link])
    assert not missinglinks,missinglinks
    manifest=OUT/'completion_manifest.json'
    if manifest.exists():
        d=json.loads(manifest.read_text(encoding='utf8'))
        for path,h in d['outputs_sha256'].items():assert sha(OUT/path)==h,path
    print(json.dumps(dict(status='PASS',saved_prediction_metric_checks=comparisons,protected_files=len(protected),external_primary=40,external_all_metrics=39,links='PASS',salary_missing_preserved=78,fit_calls=0),indent=2))

if __name__=='__main__':
    with threadpool_limits(1):main()
