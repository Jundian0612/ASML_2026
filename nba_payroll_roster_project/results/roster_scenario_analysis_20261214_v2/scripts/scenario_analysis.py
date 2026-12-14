from common import *
from scipy.stats import spearmanr,rankdata
from itertools import combinations

def profiles_and_support(dev,models,minutes):
    cols={t:models[t][0]['features'] for t in ['A','B']}
    profiles={'A':{},'B':{}}
    profiles['A']['reference']=medoid_row(dev['A'],cols['A']);profiles['B']['reference']=medoid_row(dev['B'],cols['B'])
    qbudget=np.quantile(dev['A'].lag_payroll_ratio,[.25,.5,.75]);labels=['low_P25','median_P50','high_P75']
    for label,v in zip(labels,qbudget):
        row=profiles['A']['reference'].copy();row.lag_payroll_ratio=v
        # Administrative dollar subtotal uses the same source league mean.
        league_mean=float(row.lag_team_payroll/float(profiles['A']['reference'].lag_payroll_ratio))
        row.lag_team_payroll=v*league_mean
        profiles['A']['budget_'+label]=row
    for label,v in zip(labels,np.quantile(dev['A'].lag_winning_percentage,[.25,.5,.75])):
        row=profiles['A']['reference'].copy();row.lag_winning_percentage=v;profiles['A']['history_'+label]=row
    teams={'GSW':'Golden State Warriors','PHX':'Phoenix Suns','OKC':'Oklahoma City Thunder','BOS':'Boston Celtics'}
    for code,name in teams.items():
        aa=dev['A'][(dev['A'].team_name==name)&(dev['A'].target_season_end_year==2024)]
        assert len(aa)==1;profiles['A'][code]=aa.iloc[0].copy();team=str(aa.iloc[0].team_id)
        bb=dev['B'][(dev['B'].home_team_id==team)&(dev['B'].target_season_end_year==2024)]
        profiles['B'][code]=medoid_row(bb,cols['B'])
    support={}
    for task in ['A','B']:
        rc=RC if task=='A' else ['home_'+c for c in RC]
        q=dev[task][rc].to_numpy(float)
        assert np.allclose(q.sum(axis=1),1) and (q>=0).all()
        support[task]=Support(q,dev[task][cols[task]])
    support['home_annual']=support['A']
    logs=[]
    for task,pp in profiles.items():
        for key,row in pp.items():
            selection='Only payroll ratio changed from same actual reference' if key.startswith('budget') else 'Only historical WP changed from same actual reference' if key.startswith('history') else 'Actual Development row'
            d=row.to_dict();d.update(task=task,profile_id=key,selection=selection,reference_row_id=row.row_id);logs.append(d)
    save('reference_profiles.csv',pd.DataFrame(logs))
    save('budget_quantiles.csv',pd.DataFrame({'quantile':[.25,.5,.75],'profile_id':labels,'payroll_ratio':qbudget}))
    save('scenario_definitions.csv',pd.DataFrame([dict(scenario_id=x[0],name=x[1],guard_slots=x[2],forward_slots=x[3],center_slots=x[4],total_slots=15,g=x[2]/15,f=x[3]/15,c=x[4]/15,actual_player_roster=False) for x in SCENARIOS]))
    return profiles,support

def support_for(task,q,x,support):
    d=support[task].evaluate(q,x[support[task].columns])
    if task=='B':
        annual_cols=['home_'+c for c in ['lag_winning_percentage','lag_payroll_ratio','lag_guard_roster_proportion','lag_forward_roster_proportion','lag_guard_salary_share','lag_forward_salary_share']]
        h=support['home_annual'].evaluate(q,x[annual_cols].to_numpy(float));d['home_annual_joint_near']=h.joint_near.to_numpy()
        d['supported']=d.supported & h.joint_near.to_numpy()
    else:d['home_annual_joint_near']=True
    return d

def transition_diagnostics(model,x,x0):
    est=base_pipeline(model['estimator']);z=est[:-1].transform(x[model['features']]);z0=est[:-1].transform(x0[model['features']]);last=est[-1]
    if hasattr(last,'kneighbors'):
        neighbors=last.kneighbors(z,return_distance=False);base=last.kneighbors(z0,return_distance=False)[0];base=set(base)
        return [{'leaf_change_fraction':np.nan,'knn_changed_fraction':1-len(base&set(v))/len(base)} for v in neighbors]
    if hasattr(last,'apply'):
        leaf=np.asarray(last.apply(z));zero=np.asarray(last.apply(z0))[0]
        if leaf.ndim==1:leaf=leaf[:,None];zero=np.atleast_1d(zero)
        diff=(leaf!=zero).reshape(len(x),-1).mean(axis=1)
        return [{'leaf_change_fraction':float(v),'knn_changed_fraction':np.nan} for v in diff]
    return [{'leaf_change_fraction':np.nan,'knn_changed_fraction':np.nan} for _ in range(len(x))]

def run_scenarios(dev,models,profiles,support):
    qgrid=grid();save('simplex_grid_definitions.csv',qgrid)
    q=qgrid[['g','f','c']].to_numpy(float);allgrid=[];scenarios=[];support_rows=[];ranges=[];analytic=[]
    for task in ['A','B']:
        feature_names=models[task][0]['features']
        for profile,row in profiles[task].items():
            x=scenario_features(row,q,feature_names,task);sup=support_for(task,q,x[feature_names] if task=='A' else x,support)
            diagnostics=pd.concat([qgrid.reset_index(drop=True),sup],axis=1);diagnostics['task']=task;diagnostics['profile_id']=profile;support_rows.append(diagnostics)
            q0=row[RC if task=='A' else ['home_'+c for c in RC]].to_numpy(float)
            xx0=scenario_features(row,q0[None,:],feature_names,task)
            definitions=[('Reference','Observed reference',*q0)]+[(sid,name,g/15,f/15,c/15) for sid,name,g,f,c in SCENARIOS]
            ssq=np.asarray([r[2:] for r in definitions],float);ssx=scenario_features(row,ssq,feature_names,task)
            ssd=support_for(task,ssq,ssx[feature_names] if task=='A' else ssx,support)
            for model in models[task]:
                pred=predict(model,x);p0=float(predict(model,xx0)[0]);sp=predict(model,ssx)
                d=qgrid.copy();d['task']=task;d['profile_id']=profile;d['model']=model['name'];d['candidate_id']=model['candidate_id'];d['feature_set']='F7';d['prediction']=pred;d['reference_prediction']=p0;d['difference']=pred-p0;d['difference_pp']=100*(pred-p0);d['supported']=sup.supported.to_numpy();d['outside_0_1']=(pred<0)|(pred>1);d['target']='Next-season winning percentage' if task=='A' else 'Home win probability';allgrid.append(d)
                transition=transition_diagnostics(model,ssx,xx0)
                for i,(sid,label,*qq) in enumerate(definitions):
                    rec=dict(task=task,profile_id=profile,reference_row_id=row.row_id,source_season=row.get('feature_season',row.get('home_feature_season','')),model=model['name'],candidate_id=model['candidate_id'],feature_set='F7',scenario_id=sid,scenario_name=label,g=qq[0],f=qq[1],c=qq[2],prediction=float(sp[i]),reference_prediction=p0,difference=float(sp[i]-p0),difference_pp=float(100*(sp[i]-p0)),supported=bool(ssd.supported.iloc[i]),extrapolation=not bool(ssd.supported.iloc[i]),outside_0_1=bool(sp[i]<0 or sp[i]>1),target=d.target.iloc[0],**transition[i])
                    for col in ['within_observed_ranges','in_composition_hull','composition_nn_distance','composition_distance_threshold','joint_nn_distance','joint_distance_threshold','home_annual_joint_near']:rec[col]=ssd.iloc[i][col]
                    scenarios.append(rec)
                use=pred[sup.supported.to_numpy()]
                ranges.append(dict(task=task,profile_id=profile,model=model['name'],grid_points=len(pred),supported_points=len(use),supported_min=float(np.min(use)) if len(use) else np.nan,supported_max=float(np.max(use)) if len(use) else np.nan,supported_prediction_range=float(np.ptp(use)) if len(use) else np.nan,unrestricted_min=float(pred.min()),unrestricted_max=float(pred.max()),outside_0_1=int(((pred<0)|(pred>1)).sum())))
                if task=='A' and model['name']=='Linear Regression':
                    pipe=model['estimator'];raw=pipe[-1].coef_/pipe[1].scale_;bg=raw[feature_names.index(RC[0])];bf=raw[feature_names.index(RC[1])]
                    for i,(sid,label,*qq) in enumerate(definitions):
                        delta=bg*(qq[0]-q0[0])+bf*(qq[1]-q0[1]);error=float(sp[i]-p0-delta)
                        assert abs(error)<1e-10
                        analytic.append(dict(profile_id=profile,scenario_id=sid,beta_guard_raw=bg,beta_forward_raw=bf,analytical_difference=delta,pipeline_difference=float(sp[i]-p0),absolute_error=abs(error),percentage_points=100*delta))
    grids=pd.concat(allgrid,ignore_index=True);ss=pd.DataFrame(scenarios)
    save('ternary_prediction_grid.csv',grids);save('historical_support_diagnostics.csv',pd.concat(support_rows,ignore_index=True));save('prediction_ranges.csv',pd.DataFrame(ranges));save('analytical_pipeline_verification.csv',pd.DataFrame(analytic))
    save('regression_scenario_predictions.csv',ss[ss.task.eq('A')]);save('classification_scenario_predictions.csv',ss[ss.task.eq('B')]);save('budget_level_predictions.csv',ss[ss.profile_id.str.startswith('budget_')]);save('team_specific_predictions.csv',ss[ss.profile_id.isin(['GSW','PHX','OKC','BOS'])])
    agreement=[];spreads=[]
    for (task,profile),d in grids.groupby(['task','profile_id'],sort=False):
        names=MAIN_A if task=='A' else MAIN_B;d=d[d.model.isin(names)];wide=d.pivot(index='grid_id',columns='model',values='prediction');valid=d.groupby('grid_id').supported.first();w=wide[valid.reindex(wide.index)]
        for m1,m2 in combinations(names,2):
            x=w[m1].to_numpy();y=w[m2].to_numpy();constant=(len(x)<2 or np.ptp(x)<1e-14 or np.ptp(y)<1e-14)
            rho=float(spearmanr(x,y).statistic) if not constant else np.nan
            agreement.append(dict(task=task,profile_id=profile,model_1=m1,model_2=m2,n_common_supported=len(w),spearman=rho,reason='Constant predictions or insufficient points' if constant else 'Common supported grid; not a confidence interval'))
        spread=w.max(axis=1)-w.min(axis=1)
        spreads.append(dict(task=task,profile_id=profile,n_common_supported=len(w),mean_across_model_spread=spread.mean(),max_across_model_spread=spread.max(),interpretation='Model disagreement, not uncertainty CI'))
    save('model_agreement.csv',pd.DataFrame(agreement));save('model_prediction_spread.csv',pd.DataFrame(spreads))
    interactions=[]
    for family in ['budget','history']:
        dd=grids[(grids.task=='A')&grids.profile_id.str.startswith(family+'_')]
        for model,g in dd.groupby('model'):
            w=g.pivot(index='grid_id',columns='profile_id',values='difference_pp');ok=g.pivot(index='grid_id',columns='profile_id',values='supported').all(axis=1)
            variability=w.max(axis=1)-w.min(axis=1);common=variability[ok]
            interactions.append(dict(varied_fixed_feature=family,model=model,common_supported_points=int(ok.sum()),max_response_variation_pp=common.max(),mean_response_variation_pp=common.mean(),all_simplex_max_response_variation_pp=variability.max(),interpretation='Difference of scenario-minus-own-reference response across three fixed feature levels; not causal'))
    save('fixed_feature_interaction_diagnostics.csv',pd.DataFrame(interactions))
    rank=ss[ss.scenario_id.isin(list('ABCD'))].copy();rank['rank_among_ABCD']=rank.groupby(['task','profile_id','model']).prediction.rank(method='average',ascending=False)
    save('scenario_ranking_comparison.csv',rank)
    return grids,ss,pd.DataFrame(ranges),support_rows
