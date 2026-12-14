from common import *
from scenario_analysis import support_for

DELTAS=np.round(np.arange(-.15,.15001,.01),10)

def b_sample(d):
    complete=d.dropna(subset=['lag_winning_percentage_difference','pregame_cumulative_wp_difference','pregame_recent5_wp_difference','pregame_recent10_wp_difference','rest_days_difference'])
    return complete.groupby(['target_season_end_year','home_team_id'],group_keys=False,sort=True).sample(n=1,random_state=42).sort_values('row_id')

def curve_frame(task,d,models,support,minutes=False):
    features=models[0]['features'];xs=[];info=[];supframes=[]
    for _,row in d.iterrows():
        keys=(MINUTE if task=='A' else ['home_'+c for c in MINUTE]) if minutes else (RC if task=='A' else ['home_'+c for c in RC])
        raw=row[keys].to_numpy(float);u=float(row['lag_unknown_position_minute_share' if task=='A' else 'home_lag_unknown_position_minute_share']) if minutes else 0.
        q0=raw/(1-u) if minutes else raw
        for name,direction in PATHS.items():
            qq=q0[None,:]+DELTAS[:,None]*direction
            x=scenario_features(row,qq,features,task,minutes)
            if minutes:
                sup=support.evaluate(qq,x[features])
            else:sup=support_for(task,qq,x[features] if task=='A' else x,support)
            x['_reference_id']=row.row_id;x['_path']=name;x['_delta']=DELTAS;x['_supported']=sup.supported.to_numpy();x['_valid']=sup.simplex_valid.to_numpy()
            x['_qg']=qq[:,0];x['_qf']=qq[:,1];x['_qc']=qq[:,2];x['_unknown']=u
            xs.append(x);supframes.append(sup)
    allx=pd.concat(xs,ignore_index=True);output=[]
    for model in models:
        valid=allx._valid.to_numpy(bool);p=np.full(len(allx),np.nan);p[valid]=predict(model,allx.loc[valid])
        dd=allx[['_reference_id','_path','_delta','_supported','_valid','_qg','_qf','_qc','_unknown']].copy()
        dd.columns=['reference_row_id','path','delta','supported','simplex_valid','g','f','c','unknown_share']
        dd['prediction']=p;dd['task']=task;dd['model']=model['name'];dd['representation']='Minutes conditional on Unknown' if minutes else 'Roster F7'
        base=dd[dd.delta.eq(0)].set_index(['reference_row_id','path']).prediction
        dd['reference_prediction']=[base.loc[(r.reference_row_id,r.path)] for r in dd.itertuples()]
        dd['difference']=dd.prediction-dd.reference_prediction;dd['difference_pp']=100*dd.difference
        dd['raw_reallocated_share']=dd.delta*(1-dd.unknown_share)
        output.append(dd)
    return pd.concat(output,ignore_index=True)

def summarize_ice(d):
    out=[]
    for key,g in d.groupby(['task','representation','model','path'],sort=False):
        center=g[g.delta.abs().le(.05000001)]
        eligibility=center.groupby('reference_row_id').supported.all();eligible=set(eligibility[eligibility].index)
        for delta,gg in g.groupby('delta',sort=True):
            valid=gg[gg.supported];common=gg[gg.reference_row_id.isin(eligible)&gg.supported]
            out.append(dict(task=key[0],representation=key[1],model=key[2],path=key[3],delta=delta,supported_n=len(valid),total_n=len(gg),available_profile_mean_difference_pp=valid.difference_pp.mean(),available_profile_median_difference_pp=valid.difference_pp.median(),balanced_cohort_n=len(eligible),balanced_mean_difference_pp=common.difference_pp.mean() if abs(delta)<=.05000001 else np.nan))
    return pd.DataFrame(out)

def run_ice(dev,models,support,enriched,minute_models):
    bs=b_sample(dev['B']);assert len(bs)==90
    rosters=[];minutes=[];minute_support={}
    for task in ['A','B']:
        d=dev['A'] if task=='A' else bs
        rosters.append(curve_frame(task,d,models[task],support,False))
        md=enriched[task]
        cols=MINUTE if task=='A' else ['home_'+c for c in MINUTE]
        u=md['lag_unknown_position_minute_share' if task=='A' else 'home_lag_unknown_position_minute_share'].to_numpy(float)
        qq=md[cols].to_numpy(float)/(1-u[:,None]);ms=Support(qq,md[minute_models[task]['features']]);minute_support[task]=ms
        select=md[md.row_id.isin(d.row_id)].copy()
        minutes.append(curve_frame(task,select,[minute_models[task]],ms,True))
    roster=pd.concat(rosters,ignore_index=True);minute=pd.concat(minutes,ignore_index=True)
    save('roster_composition_ice_values.csv',roster);save('minutes_composition_ice_values.csv',minute)
    averages=summarize_ice(pd.concat([roster,minute],ignore_index=True));save('average_scenario_responses.csv',averages)
    sens=roster[np.isclose(roster.delta,.05)].copy();save('sensitivity_results.csv',sens)
    # Matched baseline profiles, identical abstract replacement paths. Specifications
    # differ, and minute raw changes are multiplied by non-Unknown mass.
    comparisons=[]
    for task,name in [('A','Linear Regression'),('B','LDA')]:
        r=roster[(roster.task==task)&(roster.model==name)&np.isclose(roster.delta,.05)]
        m=minute[(minute.task==task)&np.isclose(minute.delta,.05)]
        dd=r.merge(m,on=['task','reference_row_id','path','delta'],suffixes=('_roster','_minutes'),validate='one_to_one')
        dd['common_supported']=dd.supported_roster & dd.supported_minutes
        comparisons.append(dd)
    comp=pd.concat(comparisons,ignore_index=True);save('roster_vs_minutes_matched_sensitivity.csv',comp)
    summary=[]
    for (task,path),g in comp.groupby(['task','path']):
        valid=g[g.common_supported]
        summary.append(dict(task=task,path=path,total_profiles=len(g),common_supported_n=len(valid),roster_mean_difference_pp=valid.difference_pp_roster.mean(),minutes_mean_difference_pp=valid.difference_pp_minutes.mean(),roster_mean_absolute_difference_pp=valid.difference_pp_roster.abs().mean(),minutes_mean_absolute_difference_pp=valid.difference_pp_minutes.abs().mean(),mean_unknown_share=valid.unknown_share_minutes.mean(),minutes_controls_payroll=False,interpretation='Different frozen specifications; sensitivity difference is not pure Feature Effect'))
    save('roster_vs_minutes_summary.csv',pd.DataFrame(summary))
    save('classification_ice_profile_selection.csv',bs[['row_id','game_id','game_date','home_team_id','away_team_id','target_season_end_year']])
    return roster,minute,averages,minute_support,pd.DataFrame(summary)

def minute_grids(enriched,minute_models,profiles,minute_support):
    griddef=grid();q=griddef[['g','f','c']].to_numpy(float);out=[]
    for task in ['A','B']:
        row=enriched[task].set_index('row_id').loc[profiles[task]['reference'].row_id]
        model=minute_models[task];x=scenario_features(row,q,model['features'],task,True)
        sup=minute_support[task].evaluate(q,x[model['features']]);p=predict(model,x)
        d=griddef.copy();d['task']=task;d['model']=model['name'];d['profile_id']='reference';d['prediction']=p;d['supported']=sup.supported.to_numpy();d['unknown_share']=float(row['lag_unknown_position_minute_share' if task=='A' else 'home_lag_unknown_position_minute_share']);d['raw_g']=d.g*(1-d.unknown_share);d['raw_f']=d.f*(1-d.unknown_share);d['raw_c']=d.c*(1-d.unknown_share);out.append(d)
    d=pd.concat(out,ignore_index=True);save('minutes_conditional_ternary_grid.csv',d);return d
