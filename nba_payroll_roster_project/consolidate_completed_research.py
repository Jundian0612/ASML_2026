"""Consolidate existing results and saved predictions. No model fit or download.

Writes new aggregate documentation only. Prior scientific artifacts are immutable.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import json,hashlib,re,subprocess,ast
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score,log_loss,roc_auc_score,brier_score_loss,precision_score,recall_score,f1_score,confusion_matrix
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'docs/research_consolidation_20261212_v1'
PRIVATE=ROOT/'docs/local_consolidation_audit_20261212_v1'
P2=ROOT/'results/prediction_phase2_20261206_v3'
P3=ROOT/'results/prediction_phase3_20261207_v2'
E1=ROOT/'results/external_followup_audit_20261212_v1'
E2=ROOT/'results/extension_completion_20261212_v2'
METRICS_A=['RMSE','MAE','R_squared']
METRICS_B=['Log_Loss','Accuracy','ROC_AUC','Brier_Score','Precision','Recall','F1_score']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,**kw):return pd.read_csv(p,float_precision='round_trip',low_memory=False,**kw)
def save(name,d):
    with (OUT/name).open('x',encoding='utf8',newline='') as f:d.to_csv(f,index=False)
def write(name,s):
    with (OUT/name).open('x',encoding='utf8') as f:f.write(s)
def table(d):
    q=d.copy()
    for c in q.select_dtypes(include='number'):q[c]=q[c].round(6)
    q=q.fillna('NA')
    return '| '+' | '.join(q.columns)+' |\n|'+'|'.join(['---']*len(q.columns))+'|\n'+'\n'.join('| '+' | '.join(str(x).replace('|','/') for x in r)+' |' for r in q.itertuples(index=False,name=None))
def cm(y,p):
    y=np.asarray(y,int);p=np.asarray(p,float);c=p>=.5;tn,fp,fn,tp=confusion_matrix(y,c,labels=[0,1]).ravel()
    return dict(Log_Loss=log_loss(y,p),Accuracy=float(np.mean(y==c)),ROC_AUC=roc_auc_score(y,p),Brier_Score=brier_score_loss(y,p),Precision=precision_score(y,c,zero_division=0),Recall=recall_score(y,c,zero_division=0),F1_score=f1_score(y,c,zero_division=0),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))
def metrics(task,g):
    y=g.actual.to_numpy(float);p=g.prediction.to_numpy(float)
    return dict(RMSE=np.sqrt(mean_squared_error(y,p)),MAE=mean_absolute_error(y,p),R_squared=r2_score(y,p)) if task=='A' else cm(y,p)

FSETS={'F0':'Historical Performance','F1':'F0 + Team Payroll','F2':'F0 + Roster Composition','F3':'F0 + Position Salary Share','F4':'F0 + Team Payroll + Roster','F5':'F0 + Team Payroll + Salary Share','F6':'F0 + Roster + Salary Share','F7':'All Original Features'}
FORMS={
 'F0':r'A: previous WP; B: lag WP difference + shifted cumulative/recent5/recent10 WP difference + rest difference + history flags',
 'F1':r'F0 + P_ty / mean_t(P_ty)',
 'F2':r'F0 + (sum_i w_iG / N, sum_i w_iF / N)',
 'F3':r'F0 + (sum_K s_i w_iG / S_K, sum_K s_i w_iF / S_K)',
 'F4':r'F0 + Payroll + Roster','F5':r'F0 + Payroll + Position Salary Share','F6':r'F0 + Roster + Position Salary Share','F7':r'F0 + Payroll + Roster + Position Salary Share',
 'top1_salary_share':r's_[1]/S_K','top3_salary_share':r'sum_(i=1..3) s_[i]/S_K','top5_salary_share':r'sum_(i=1..5) s_[i]/S_K',
 'hhi':r'sum_K (s_i/S_K)^2','normalized_hhi':r'(HHI-1/n)/(1-1/n)','gini':r'2 sum_i i*s_(i)/(n*S_K)-(n+1)/n',
 'position_salary_concentration':r'HHI_p=sum_K (s_i*w_ip/sum_K(s_j*w_jp))^2; p=G,F,C',
 'minutes':r'MS_p=sum_i(m_ity*w_ip)/sum_i(m_ity); G,F; unknown-position minutes retained in denominator',
 'historical_retention':r'sum_i m_it,y-1 * 1(i in final_roster_ty)/sum_i m_it,y-1; predictor for y+1',
 'injury':r'home-away counts of Out, Doubtful, Questionable at latest team report <= tipoff-60min',
 'original_injury':r'home-away Out-or-Doubtful and Questionable counts; global latest report < tipoff',
 'salary_weighted_availability':r'NA point; reference bounds A_L=sum_(K intersect Available)salary/S_K; A_U=1-sum_(K intersect Out)salary/S_K'}

def common(task,year,model,block,definition,formula,scope,source,ntrain,n,params,positioning):
    return dict(task=task,model=model,feature_block=block,feature_definition=definition,mathematical_formula=formula,evaluation_season_end=year,n_training=ntrain,n_evaluation=n,hyperparameters=params,comparison_scope=scope,research_positioning=positioning,EDA_status='Completed; see figure inventory',statistical_analysis_status='Descriptive statistics/correlations; no independent significance claim',ML_status='Completed',interpretation='Observed incremental loss only; no causal effect, no Test reselection',limitations='Reference salary subtotal, snapshot vintage, small dependent sample; different scopes not ranked together',actual_result_file=source)

def formal():
    f=read(P3/'final_feature_set_comparison.csv');f['_source_path']='results/prediction_phase3_20261207_v2/final_feature_set_comparison.csv'
    families=read(P3/'final_model_comparison.csv');missing=families[~families.candidate_id.isin(f.candidate_id)].copy()
    missing['_source_path']='results/prediction_phase3_20261207_v2/final_model_comparison.csv'
    f=pd.concat([f,missing],ignore_index=True);assert len(f)==132
    rows=[]
    for r in f.to_dict('records'):
        task=r['experiment'];base=f[(f.experiment==task)&f.model.eq(r['model'])&f.feature_set.eq('F0')]
        b=base.iloc[0] if len(base) else pd.Series(r)
        for year,prefix,ntrain in [(2024,'phase2_validation_',60 if task=='A' else 2460),(2025,'test_',90 if task=='A' else 3690)]:
            x=common(task,year,r['model'],r['feature_set'],FSETS.get(r['feature_set'],'Feature-free/fixed baseline'),FORMS.get(r['feature_set'],'Training mean/prior or previous WP'),
               'Same family, same evaluation sample; hyperparameters may differ across feature sets',r['_source_path'],ntrain,int(r[prefix+'n']),r['hyperparameters'],'Original formal protocol: Validation' if year==2024 else 'Original frozen Final Test')
            x.update(candidate_id=r['candidate_id'],baseline_model=b['model'],baseline_feature_set=b['feature_set'],baseline_hyperparameters=b['hyperparameters'],same_hyperparameters=r['hyperparameters']==b['hyperparameters'],primary_selected=r['primary_selected'])
            for k in METRICS_A if task=='A' else METRICS_B:x[k]=r.get(prefix+k,np.nan);x['baseline_'+k]=b.get(prefix+k,np.nan)
            loss='RMSE' if task=='A' else 'Log_Loss';x['primary_metric']=loss;x['absolute_improvement']=x['baseline_'+loss]-x[loss];x['relative_improvement']=x['absolute_improvement']/x['baseline_'+loss]
            rows.append(x)
    return rows

def exploratory():
    sources=[(E1/'exploratory_model_predictions.csv',E1/'exploratory_model_metrics.csv'),(E2/'remaining16_predictions.csv',E2/'remaining16_reproduction.csv'),(E2/'feature_block_predictions.csv',E2/'feature_block_metrics.csv')]
    rows=[];count=0
    for path,mpath in sources:
        p=read(path);m=read(mpath)
        for (task,year,name),g in p.groupby(['task','evaluation_season_end','model'],sort=False):
            mr=m[(m.task==task)&m.evaluation_season_end.eq(year)&m.model.eq(name)].iloc[0]
            vals=metrics(task,g);basefile=path
            if 'T60_' in name:
                bn='T60_F0_matched_report_age_180' if 'age_180' in name else 'T60_F0_matched'
            elif 'retention' in name:bn='F0_retention_matched'
            elif 'availability' in name:bn='F0_availability_matched'
            elif 'complete_salary' in name:bn='F1_complete_salary'
            elif name.startswith('F1_plus'):bn='F1_payroll'
            else:bn='F0'
            bg=p[(p.task==task)&p.evaluation_season_end.eq(year)&p.model.eq(bn)]
            if bg.empty:
                basefile=E1/'exploratory_model_predictions.csv';bp=read(basefile);bg=bp[(bp.task==task)&bp.evaluation_season_end.eq(year)&bp.model.eq(bn)]
            assert set(bg.row_id)==set(g.row_id),(name,task,year,bn)
            bm=metrics(task,bg);count+=len(vals)
            for k,old in [('RMSE','rmse'),('MAE','mae'),('Log_Loss','log_loss'),('Accuracy','accuracy'),('ROC_AUC','auc'),('Brier_Score','brier')]:
                if k in vals and old in mr and pd.notna(mr[old]):assert abs(vals[k]-mr[old])<1e-12,(name,k)
            if name=='F0':formula=FORMS['F0']
            elif name=='F2_headcount':formula=FORMS['F2']
            elif 'T60' in name:formula=FORMS['injury']
            elif 'availability' in name:formula=FORMS['original_injury']
            elif 'retention' in name:formula=FORMS['historical_retention']
            elif 'minutes' in name:formula=FORMS['minutes']
            else:
                key=name.removeprefix('F0_plus_');formula=FORMS.get(key,FORMS['F1']+'; Top3/HHI/Gini as named')
            x=common(task,year,'Linear Regression' if task=='A' else 'LDA',name,str(mr.get('features',name)),formula,
              'Matched row IDs; '+str(mr.get('scope','original fixed feature block')),str(mpath.relative_to(ROOT)).replace('\\','/'),int(mr.n_training),len(g),'OLS default' if task=='A' else 'lsqr, shrinkage=auto; threshold=.5','Post-test Exploratory Extension')
            x.update(vals);x.update({'baseline_'+k:v for k,v in bm.items()});x['baseline_model']=bn;x['baseline_result_file']=str(basefile.relative_to(ROOT)).replace('\\','/');x['same_hyperparameters']=True
            loss='RMSE' if task=='A' else 'Log_Loss';x['primary_metric']=loss;x['absolute_improvement']=bm[loss]-vals[loss];x['relative_improvement']=x['absolute_improvement']/bm[loss]
            rows.append(x)
    for task in ['A','B']:
        x=common(task,np.nan,'Not fitted','Salary-weighted Availability / high-paid point features','Incomplete game-date membership/status; reference bounds only',FORMS['salary_weighted_availability'],'Not a comparable ML point feature','results/external_followup_audit_20261212_v1/high_paid_player_availability_T60.csv',np.nan,0,'NA','Post-test Exploratory Extension')
        x.update(ML_status='Not performed: insufficient evidence',EDA_status='Reference-cohort status and bounds only',interpretation='NA is not zero/Available',limitations='Unlisted, Unknown and Not Yet Submitted cannot establish availability; annual final roster is not game-day roster');rows.append(x)
    return rows,count

def metadata():
    descriptions={
     1:('Publisher Abstract/indexed excerpt only; full-text access failed','NBA game-level panel; active/regular/all-player cohorts; exact seasons not confirmed from available abstract','Three dispersion measures and panel analysis','Available excerpt confirms cohort-based investigation; complete results not verified, so no directional claim is imported','Direct motivation for distinct cohorts; not our frozen temporal incremental-loss protocol','2011 volume43(10); publisher online2009 differs from issue year; no author/title mismatch'),
     2:('Author-hosted full text available; abstract/method/results selections read','NBA/EPL/MLB/IPL and Dota2; NBA past seasons2002-03..2012-13, outcomes2013-14','Prior successful teammate interactions, skill controls, outcome/Logit models and team effects','Authors report added association/predictive information from prior shared success','Historical Retention is NOT pairwise shared success; our null retention result does not contradict that different construct','2019 volume3(1),74-81; online2018-12-03 from Crossref. Preserve both dates, not an assumed incorrect 2019 citation'),
     3:('Open-access full text; abstract/method/results selections read','6567 NBA games2013-14..2017-18; different game inclusion from our regular-only set','Historical efficiency, optimal time windows and rolling updates','Reported overall accuracy65.9% with variation by window; not same-cohort benchmark','Distinguish retrospective efficiency fit from pregame prediction; compare horizon/protocol not headline accuracy','Author names and2023 DOI verified; no correction needed'),
     4:('Original article PDF available; abstract/data/analysis/conclusion selections read','2010..March2020;11225 missed-game records,8667 injury/pathology-related and2558 other','Injury categorization, descriptive/multivariate associations, Pearson analysis and weighted indicators','Reports weak aggregate injury-performance association and heterogeneous injuries; not our pregame loss estimate','Supports injury definitions and reason separation; does not validate T60 snapshot completeness or salary weighting','Full authors: Vangelis Sarlis, Vasilis Chatziilias, Christos Tjortjis, Dimitris Mandalidis; preserve original spelling; Information Systems99:101750'),
     5:('Official publisher metadata plus previously recorded textbook selections','Methods textbook, not one NBA dataset','Supervised learning, regularization, classifiers, trees, ensembles and model assessment','Theoretical principles, not an NBA empirical finding','Core loss/risk/bias-variance/assessment framework; recorded course mapping retained','Second edition2009, Trevor Hastie/Robert Tibshirani/Jerome Friedman verified'),
     6:('Author-hosted full text available; abstract/definitions/quadratic-score selections read','Theory and probabilistic forecasting examples, not NBA-specific empirical data','Strict propriety, scoring rules and estimation','Truthful predictive distribution optimizes expected strictly proper score','Supports LogLoss/Brier as probability-quality criteria; lower finite-season score is not causal proof','JASA102(477),359-378,2007; later publisher online timestamp is not issue-year replacement'),
     7:('Original article PDF on author ResearchGate profile available; abstract/sections2-4 selections read','Methodological analysis/review of time-series evaluations and forecasting competitions','Fixed/rolling origins, updating versus parameter recalibration, windows, multiple test periods','Recommends care in origin/window design and several evaluation periods','Season split and shifted histories are related; our fixed model with updated inputs is not repeated parameter refitting','Leonard J. Tashman,2000,IJF16(4):437-450 verified')}
    rows=[]
    for i in range(1,8):
        p=PRIVATE/f'crossref_{i}.json';m=json.loads(p.read_text(encoding='utf8'))['message'];scope,data,method,finding,relationship,note=descriptions[i]
        authors='; '.join(' '.join([a.get('given',''),a.get('family','')]).strip() for a in m.get('author',[]))
        rows.append(dict(reference_number=i,doi=m['DOI'],title=m['title'][0],authors=authors,citation_year=2019 if i==2 else m['published']['date-parts'][0][0],crossref_published=m.get('published',{}).get('date-parts'),published_print=m.get('published-print',{}).get('date-parts'),published_online=m.get('published-online',{}).get('date-parts'),journal='; '.join(m.get('container-title',[])),volume=m.get('volume',''),issue=m.get('issue',''),pages=m.get('page',''),objective='See thematic study description and method',dataset=data,method=method,main_findings=finding,relationship_to_our_research=relationship,availability_and_reading_scope=scope,correction_or_clarification=note,limitations='No imported significance/accuracy ranking; only stated reading scope reviewed',doi_url='https://doi.org/'+m['DOI'],metadata_url='https://api.crossref.org/works/'+m['DOI'],metadata_sha256=sha(p)))
    d=pd.DataFrame(rows);save('verified_seven_references.csv',d)
    return d

def inventory():
    # Full read inventory is private: no internal instructions/source texts are republished.
    roots=[ROOT/'results/prediction_stage1_20261206_v2',P2,P3,E1,E2,ROOT/'docs/final_report_preparation']
    paths=set()
    for folder in roots:
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix.lower() in ['.md','.py','.csv','.json','.png','.pdf']:paths.add(p)
    for n in ['AGENTS.md','docs/RESEARCH_RULES.md','docs/RESEARCH_STATUS.md','RESEARCH_REPORT.md','README.md','prepare_prediction_stage1.py','run_prediction_phase2.py','run_prediction_phase3.py','audit_external_followup_v2.py','analyze_nba_followup_exploratory.py','complete_extension_verification.py','document_extension_completion.py','diagnose_external_auc_ties.py','verify_extension_completion.py']:
        p=ROOT/n
        if p.exists():paths.add(p)
    rows=[]
    for p in sorted(paths):
        b=p.read_bytes();r=dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),review='Full text/data parsed; figures metadata inventoried separately')
        if p.suffix=='.csv':
            q=read(p);r.update(rows=len(q),columns=json.dumps(q.columns.tolist()),missing_cells=int(q.isna().sum().sum()))
        elif p.suffix=='.json':json.loads(b.decode('utf-8-sig'))
        elif p.suffix=='.py':ast.parse(b.decode('utf-8-sig'))
        rows.append(r)
    with (PRIVATE/'full_research_read_inventory.csv').open('x',encoding='utf8',newline='') as f:pd.DataFrame(rows).to_csv(f,index=False)
    return rows

def main():
    OUT.mkdir(parents=True,exist_ok=False);PRIVATE.mkdir(exist_ok=True)
    inv=inventory();rows=formal();ext,count=exploratory();rows+=ext
    d=pd.DataFrame(rows)
    save('complete_regression_results.csv',d[d.task.eq('A')]);save('complete_classification_results.csv',d[d.task.eq('B')]);save('all_research_results.csv',d)
    main=d[(d.model.isin(['Linear Regression','LDA'])) & d.feature_block.isin(list(FSETS)+['F0_plus_top1_salary_share','F0_plus_top3_salary_share','F0_plus_top5_salary_share','F0_plus_hhi','F0_plus_normalized_hhi','F0_plus_gini','F0_plus_position_salary_concentration','F0_plus_minutes','F0_plus_historical_retention','T60_F0_plus_separate_status_counts'])]
    main=main[~(main.feature_block.eq('F0')&main.research_positioning.eq('Post-test Exploratory Extension'))]
    save('core_feature_block_results.csv',main)
    f=read(P3/'final_model_comparison.csv');save('frozen_model_family_comparison.csv',f[['experiment','model','feature_set','primary_selected','phase2_validation_RMSE','test_RMSE','test_MAE','test_R_squared','phase2_validation_Log_Loss','test_Log_Loss','test_Accuracy','test_ROC_AUC','test_Brier_Score','test_Precision','test_Recall','test_F1_score']])
    refs=metadata()
    write('README.md','# Final Research Consolidation\n\nRead-only aggregation of completed formal and exploratory research; no model fitting, tuning, new predictions or downloads.\n\n- [Full report](../../RESEARCH_REPORT.md)\n- [Regression](complete_regression_results.csv), [Classification](complete_classification_results.csv), [Core feature blocks](core_feature_block_results.csv)\n- [Seven references](SEVEN_REFERENCES_VERIFICATION.md)\n- [Figures and EDA](FIGURE_AND_EDA_INDEX.md)\n- [Results interpretation](CONSOLIDATED_RESEARCH.md)\n- [Publication scope](PUBLICATION_REVIEW.md)\n\nAggregate values are derived from preserved outputs; individual predictions, original external package/code and source data are local-only. Rebuild with ` .venv-nba/Scripts/python.exe -B nba_payroll_roster_project/consolidate_completed_research.py` only after selecting a new output version and lawfully obtaining identical local inputs; completed output is not overwritten.\n')
    write('TABLE_DICTIONARY.md','# Results Table Dictionary\n\nRMSE, MAE, R_squared for Regression; Log_Loss, Accuracy, ROC_AUC, Brier_Score, Precision, Recall, F1_score for Classification. Every baseline metric has a baseline_ prefix. Relative improvement uses the primary loss only: (baseline - extended)/baseline; negative means worse. Metrics are fractions, not percentage-formatted strings. R_squared is based on the evaluation target mean, not Training mean.\n\nOriginal formal rows use frozen published aggregates, not a new fit. Extension missing metrics are recomputed only from saved actual/prediction pairs. R2 was not previously tabulated for all extension models; computing it is not retraining. Rows record model, hyperparameters, evaluation year, n_training/n_evaluation, formulas, EDA/statistical/ML status, research positioning, limits and actual source path. Source paths are relative to the NBA project root; individual-row files are local-only and are not redistributed.\n\nSame-family feature sets can have different frozen hyperparameters; same_hyperparameters flags that difference. Do not interpret every loss delta as a pure feature effect or rank different cohorts together. T60/T0/retention/complete-salary scopes have separate matched baselines. Baseline self-comparison is zero, not evidence of improvement. Unreliable salary-weighted point features remain NA/not fitted.\n')
    write('SEVEN_REFERENCES_VERIFICATION.md','# Original Seven References — DOI Verification\n\nThe user supplied the seven DOIs explicitly in this consolidation. The previous statement that the list could not be uniquely identified is historical and is now resolved. All seven metadata records were independently checked using Crossref DOI registration plus publisher/original-paper sources. Original publisher/author copies were viewed for selected passages only, not redistributed.\n\n'+table(refs[['reference_number','authors','title','citation_year','availability_and_reading_scope','correction_or_clarification']])+'\n\n'+ '\n\n'.join('## '+str(r.reference_number)+'. '+r.title+'\n\n[DOI]('+r.doi_url+') · [DOI metadata]('+r.metadata_url+')\n\n- **Research Objective / Dataset:** '+r.dataset+'\n- **Method:** '+r.method+'\n- **Main Findings:** '+r.main_findings+'\n- **Relationship:** '+r.relationship_to_our_research+'\n- **Limitations / Availability:** '+r.availability_and_reading_scope+'; '+r.limitations+'\n- **Citation clarification:** '+r.correction_or_clarification for r in refs.itertuples())+'\n\n## Source Reading Record\n\n- [Mukherjee author-hosted paper](https://www.kellogg.northwestern.edu/faculty/uzzi/htm/papers/Prior-Team-Skill-NHB-2018.pdf): Methods temporal construction and Logit model; no claim that retained minutes measures prior shared success.\n- [Sarlis original paper](https://thenbsca.com/media/A-data-science-approach-analyzing-the-impact-of-injuries-on-basketball-player-and-team-performance.pdf): Abstract, data and selected analysis/conclusion.\n- [Gneiting and Raftery author copy](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf): Definitions and quadratic-score section.\n- [Tashman author profile paper](https://www.researchgate.net/publication/223319987_Out-of-sample_tests_of_forecasting_accuracy_An_analysis_and_review): Abstract and fixed/rolling origin, updating/recalibration selections.\n- [Katayama publisher abstract](https://www.tandfonline.com/doi/abs/10.1080/00036840802600335): Indexed abstract only; full page failed. Exact dataset seasons/results remain unconfirmed, not filled from secondary summaries.\n- [Horvat official article](https://www.mdpi.com/2073-8994/15/4/798): Previously verified methods/results selections.\n- [ESLII official publisher](https://link.springer.com/book/10.1007/978-0-387-84858-7): Book metadata; recorded chapter selections retained, no textbook redistribution.\n')
    bib=[]
    for r in refs.itertuples():bib.append('@'+('book' if r.reference_number==5 else 'article')+'{verified_ref_'+str(r.reference_number)+',\n  author = {'+r.authors.replace('; ',' and ')+'},\n  title = {'+r.title+'},\n  year = {'+str(r.citation_year)+'},\n  doi = {'+r.doi+'},\n  url = {'+r.doi_url+'},\n  note = {'+r.availability_and_reading_scope+'}\n}')
    write('verified_references.bib','\n\n'.join(bib)+'\n')
    with (PRIVATE/'consolidation_checks_initial.json').open('x',encoding='utf8') as f:json.dump(dict(full_read_files=len(inv),saved_prediction_metric_cells_checked=count,model_fit=False,formal_artifacts_changed=False,aggregate_rows=len(d)),f,indent=2)
    print('Consolidated',len(d),'rows; parsed',len(inv),'research artifacts; saved-prediction metrics',count)

if __name__=='__main__':
    with threadpool_limits(1):main()
