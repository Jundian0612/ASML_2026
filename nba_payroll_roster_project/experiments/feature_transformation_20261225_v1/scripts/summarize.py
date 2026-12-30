"""Predeclared plots and post-freeze summaries; no Test-based model selection."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial import Delaunay
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import engine

def table(d):
    def v(x):return f'{x:.6f}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    d=d.fillna('NA');return '| '+' | '.join(d.columns)+' |\n|'+'|'.join(['---']*len(d.columns))+'|\n'+'\n'.join('| '+' | '.join(v(x) for x in row)+' |' for row in d.itertuples(index=False,name=None))+'\n'
def save(out,name,d):
    p=out/name;p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf8',newline='') as f:d.to_csv(f,index=False)
FIGURES=[]
def figure(out,name,fig,question):
    path=out/'figures'/(name+'.png');assert not path.exists();fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
    FIGURES.append(dict(figure=name,path='figures/'+name+'.png',question=question,positioning='Post-test Exploratory',interpretation='Actual saved metrics; different fit pools for Training/Validation versus final Development/Test.'))

def response_data(data,rows,models,frozen,out):
    x,y=data['A']['train'];basecols=frozen['features']['A']['F7'];raw=x[basecols].to_numpy(float);scaler=StandardScaler().fit(raw);z=scaler.transform(raw);ref=x.iloc[np.argmin(((z-np.median(z,axis=0))**2).sum(axis=1))].copy()
    q=x[['lag_guard_roster_proportion','lag_forward_roster_proportion','lag_center_roster_proportion']].to_numpy(float);uq=np.unique(np.round(q[:,:2],12),axis=0);cs=StandardScaler().fit(uq);qq=cs.transform(uq);cn=NearestNeighbors(n_neighbors=2,n_jobs=1).fit(qq);clim=np.quantile(cn.kneighbors(qq)[0][:,1],.95)
    nn=NearestNeighbors(n_neighbors=2,n_jobs=1).fit(z);limit=np.quantile(nn.kneighbors(z)[0][:,1],.95);hull=Delaunay(np.unique(q[:,:2],axis=0))
    selected=[]
    for name,kind in [('Linear Regression','T0'),('Linear Regression','T2'),('Linear Regression','T3')]:
        candidates=[r for r in rows if r['task']=='A' and r['model']==name and r['transformation']==kind and r['eligible_for_selection']]
        if candidates:selected.append(candidates[0])
    for name in ['Random Forest Regressor','XGBoost Regressor']:
        candidates=[r for r in rows if r['task']=='A' and r['model']==name and r['eligible_for_selection']]
        if candidates:selected.append(min(candidates,key=lambda r:r['validation_RMSE']))
    output=[]
    for variable in ['Payroll Ratio','Guard Roster Share','Forward Roster Share']:
        column={'Payroll Ratio':'lag_payroll_ratio','Guard Roster Share':'lag_guard_roster_proportion','Forward Roster Share':'lag_forward_roster_proportion'}[variable]
        values=np.linspace(x[column].min(),x[column].max(),151);xx=pd.DataFrame([ref.to_dict()]*len(values));xx[column]=values
        if variable=='Guard Roster Share':xx['lag_forward_roster_proportion']=1-ref.lag_center_roster_proportion-values
        if variable=='Forward Roster Share':xx['lag_guard_roster_proportion']=1-ref.lag_center_roster_proportion-values
        qr=xx[['lag_guard_roster_proportion','lag_forward_roster_proportion','lag_center_roster_proportion']].to_numpy(float)
        valid=(qr>=0).all(axis=1)&(qr>=q.min(axis=0)-1e-10).all(axis=1)&(qr<=q.max(axis=0)+1e-10).all(axis=1)
        valid &= hull.find_simplex(qr[:,:2],tol=1e-10)>=0
        valid &= cn.kneighbors(cs.transform(qr[:,:2]),n_neighbors=1)[0][:,0]<=clim+1e-10
        valid &= nn.kneighbors(scaler.transform(xx[basecols].to_numpy()),n_neighbors=1)[0][:,0]<=limit+1e-10
        for r in selected:
            m=models[('tuned','A',r['model'],r['transformation'])]
            if m is None:continue
            pred=engine.predict('A',m,xx)
            output.append(pd.DataFrame(dict(variable=variable,value=values,model=r['model'],transformation=r['transformation'],prediction=pred,supported=valid,reference_row_id=ref.row_id,reference_value=ref[column],selection='Validation only; OLS T2/T3 predefined mechanistic contrasts',fit_n=len(x))))
    save(out,'results/nonlinear_response_curves.csv',pd.concat(output,ignore_index=True))
    with (out/'configs/response_reference.json').open('x',encoding='utf8') as f:json.dump(dict(row_id=ref.row_id,features={c:float(ref[c]) for c in basecols},center_share=float(ref.lag_center_roster_proportion),support='Training-only raw F7 NN+composition NN+hull+ranges; not contractual feasibility',models=[dict(model=r['model'],transformation=r['transformation'],hyperparameters=r['hyperparameters']) for r in selected]),f,indent=2)

def summarize(results,search,data,definitions,out):
    plt.rcParams.update({'font.size':10,'figure.facecolor':'white'})
    comparisons=[];winners=[];primary={'A':'RMSE','B':'Log_Loss'}
    for stage in ['frozen','tuned']:
        d=results[results.stage.eq(stage)].copy();directory='frozen_hyperparameters' if stage=='frozen' else 'tuned_hyperparameters'
        for task in ['A','B']:
            z=d[d.task.eq(task)].copy();loss=primary[task]
            for name,g in z.groupby('model'):
                base=g[g.transformation.eq('T0')].iloc[0]
                for _,r in g.iterrows():
                    row=dict(stage=stage,task=task,model=name,transformation=r.transformation,n_features=r.get('n_features'),status=r.status,baseline_validation_loss=base.get('validation_'+loss),transformed_validation_loss=r.get('validation_'+loss),baseline_test_loss=base.get('test_'+loss),transformed_test_loss=r.get('test_'+loss))
                    for scope in ['validation','test']:
                        b=row['baseline_'+scope+'_loss'];v=row['transformed_'+scope+'_loss'];row['delta_'+scope+'_loss']=v-b;row[scope+'_improvement_percent']=(b-v)/b*100
                    comparisons.append(row)
                valid=g[g.eligible_for_selection.eq(True)].copy()
                if valid.empty:continue
                minimum=valid['validation_'+loss].min();near=valid[valid['validation_'+loss]<=minimum+1e-6]
                if task=='B':near=near[near.validation_ROC_AUC>=near.validation_ROC_AUC.max()-1e-6]
                chosen=near.sort_values(['n_features','transformation','candidate_id']).iloc[0]
                testvalid=g[g['test_'+loss].notna()]
                observed=testvalid.sort_values('test_'+loss).iloc[0] if not testvalid.empty else None
                winners.append(dict(stage=stage,task=task,model=name,validation_selected_transformation=chosen.transformation,original_validation_loss=base.get('validation_'+loss),selected_validation_loss=chosen.get('validation_'+loss),original_test_loss=base.get('test_'+loss),selected_test_loss=chosen.get('test_'+loss),delta_test_loss=chosen.get('test_'+loss)-base.get('test_'+loss),lowest_observed_test_transformation=observed.transformation if observed is not None else None,lowest_observed_test_loss=observed.get('test_'+loss) if observed is not None else None,test_used_to_select=False))
            cols=['model','transformation','n_features','status','train_'+loss,'validation_'+loss,'test_'+loss]+(['test_MAE','test_R_squared'] if task=='A' else ['test_Accuracy','test_ROC_AUC','test_Brier_Score','test_Precision','test_Recall','test_Specificity','test_F1_score'])
            save(out,f'results/{directory}/{task}_full_results.csv',z.reindex(columns=cols))
            save(out,f'results/{directory}/{task}_complete_metrics.csv',z)
    comp=pd.DataFrame(comparisons);win=pd.DataFrame(winners)
    save(out,'results/same_model_transformation_comparison.csv',comp);save(out,'results/validation_selected_model_comparison.csv',win)
    summary=pd.DataFrame([dict(transformation=t,method=['Original F7','F7+log PR','F7+5 team squares','F7+8 team interactions','F7+5 squares+8 interactions','F7+all degree2 continuous input monomials'][int(t[1])],A_defined_features=next(d['defined_features'] for d in definitions if d['task']=='A' and d['transformation']==t),B_defined_features=next(d['defined_features'] for d in definitions if d['task']=='B' and d['transformation']==t),A_retained_training=next(len(d['feature_names']) for d in definitions if d['task']=='A' and d['transformation']==t),B_retained_training=next(len(d['feature_names']) for d in definitions if d['task']=='B' and d['transformation']==t)) for t in ['T'+str(i) for i in range(6)]])
    save(out,'results/feature_transformation_summary.csv',summary)
    controls=results[results.stage.eq('historical_control')].copy()
    for task in ['A','B']:
        loss=primary[task]
        for name,g in controls[controls.task.eq(task)].groupby('model'):
            for baseline,extended in [('H0','H1'),('H0','H2'),('H2','H3'),('H2','H4'),('H5','H6'),('H5','H7')]:
                b=g[g.transformation.eq(baseline)].iloc[0];r=g[g.transformation.eq(extended)].iloc[0]
                for scope in ['validation','test']:
                    idx=controls.index[(controls.task==task)&(controls.model==name)&(controls.transformation==extended)]
                    controls.loc[idx,scope+'_delta_vs_'+baseline]=r.get(scope+'_'+loss)-b.get(scope+'_'+loss)
    save(out,'results/historical_baseline_control.csv',controls)
    # Heatmaps: fixed zero-centered scale within task+stage across Validation/Test.
    for stage in ['frozen','tuned']:
        for task in ['A','B']:
            d=comp[comp.stage.eq(stage)&comp.task.eq(task)];magnitude=max(np.nanmax(abs(d[['delta_validation_loss','delta_test_loss']].to_numpy())),1e-6)
            for scope in ['validation','test']:
                pivot=d.pivot(index='model',columns='transformation',values='delta_'+scope+'_loss').reindex(columns=['T'+str(i) for i in range(6)])
                fig,ax=plt.subplots(figsize=(10,7));im=ax.imshow(np.ma.masked_invalid(pivot.to_numpy()),cmap='RdYlGn_r',norm=TwoSlopeNorm(vmin=-magnitude,vcenter=0,vmax=magnitude),aspect='auto')
                ax.set_xticks(range(6),pivot.columns);ax.set_yticks(range(len(pivot)),pivot.index);ax.set_title(f'{task} / {stage} / {scope.title()} — Transformation Minus Own T0')
                for i in range(len(pivot)):
                    for j in range(6):
                        v=pivot.iloc[i,j];ax.text(j,i,'NA' if pd.isna(v) else f'{v:+.4f}',ha='center',va='center',fontsize=8)
                fig.colorbar(im,ax=ax,label='Delta RMSE' if task=='A' else 'Delta Log Loss');fig.tight_layout();figure(out,f'{stage}_{task}_{scope}_transformation_heatmap',fig,'Same-model transformation change; negative/green means improvement; NA failures retained')
            # Full family plots, not just a favorable winner.
            dd=results[results.stage.eq(stage)&results.task.eq(task)];names=dd.model.drop_duplicates();fig,axes=plt.subplots(len(names),1,figsize=(12,len(names)*2.15),squeeze=False)
            for ax,name in zip(axes[:,0],names):
                q=dd[dd.model.eq(name)].set_index('transformation').reindex(['T'+str(i) for i in range(6)])
                for j,scope in enumerate(['train','validation','test']):ax.bar(np.arange(6)+(j-1)*.25,q[scope+'_'+primary[task]],width=.24,label=scope.title())
                ax.set_xticks(range(6),q.index);ax.set_ylabel(primary[task]);ax.set_title(name);ax.legend(ncol=3,fontsize=8)
            fig.suptitle(f'{task} / {stage}: Feature Complexity and Generalization (Different Fit Pools)');fig.tight_layout(rect=(0,0,1,.98));figure(out,f'{stage}_{task}_original_transformed_and_complexity',fig,'All families T0-T5; train/validation original fit, test refit; not pure same-estimator gaps')
    curves=pd.read_csv(out/'results/learning_curves.csv');fig,axes=plt.subplots(2,3,figsize=(17,10));pairs=[('A',n) for n in ['Linear Regression','Ridge Regression','Random Forest Regressor','XGBoost Regressor']]+[('B',n) for n in ['Logistic Regression','LDA']]
    for ax,(task,name) in zip(axes.ravel(),pairs):
        q=curves[curves.task.eq(task)&curves.model.eq(name)]
        for kind,g in q.groupby('transformation'):
            g=g.sort_values('train_n');ax.plot(g.train_n,g.validation_loss,'o-',label=kind+' Validation');ax.plot(g.train_n,g.training_loss,'x--',label=kind+' Training')
        ax.set_title(task+' / '+name);ax.set_xlabel('Chronological training prefix N');ax.set_ylabel(primary[task]);ax.legend(fontsize=7)
    fig.suptitle('Chronological Learning Diagnostics — Fixed 2023-24 Validation, No Random Split');fig.tight_layout(rect=(0,0,1,.96));figure(out,'chronological_learning_curves',fig,'Two whole-season A prefixes only; selected using this Validation; weak diagnostic, not proof sample size causes ranking')
    response=pd.read_csv(out/'results/nonlinear_response_curves.csv');fig,axes=plt.subplots(1,3,figsize=(18,5))
    for ax,(variable,q) in zip(axes,response.groupby('variable',sort=False)):
        for (name,kind),g in q.groupby(['model','transformation'],sort=False):
            values=np.where(g.supported,g.prediction,np.nan);ax.plot(g.value,values,label=name+' / '+kind,lw=1.5)
        unsupported=q.groupby('value').supported.first();lo,hi=ax.get_ylim()
        for value,ok in unsupported.items():
            if not ok:ax.axvline(value,color='#cccccc',alpha=.12,lw=2)
        ax.set_title(variable+' — Training-fit Models');ax.set_xlabel(variable);ax.set_ylabel('Predicted next-season WP');ax.legend(fontsize=7)
    fig.suptitle('Conditional Model Responses — Training Support Only; Not Causal');fig.tight_layout(rect=(0,0,1,.94));figure(out,'nonlinear_prediction_relationships',fig,'Actual pipelines; G/F exchange with Center fixed; other features fixed; gray unsupported')
    save(out,'figures/figure_index.csv',pd.DataFrame(FIGURES))
    # Complete readable tables and an explicit interpretation, not presumed positive findings.
    sections=['# Feature Transformation Experiment\n\n**Post-test Exploratory Feature Transformation Experiment.** 本次只新增獨立研究，不更動正式報告、原模型、F0–F7、Experiment A/B/C或投影片。2024–25已查看過，不稱新的獨立Confirmatory Test。\n',
    '## 1. Design and Feature Definitions\n\n原F7持續保留，Center省略，T1–T4在B先各隊轉換再取Home−Away；T5僅展開原連續型模型輸入（包括差值），兩種意義不同。T5不平方二元flags、不增第二Intercept。原始／衍生Feature先保留NA，再以當次fit pool的各欄median補值並Standardize；不是補球員薪資為0。Exact constant/duplicate新增欄位僅以fit pool判定，Validation/Test不能改schema。\n\n'+table(summary),
    '## 2. Model Protocol and Reproduction\n\n16個F7家族全部比較T0–T5。Stage1使用各自原F7 HP；Stage2對同family每個T使用完全相同1個OLS或3個有限設定，沒有看到結果後擴增grid。Stage間分開，不把新增調參利益冒稱轉換效果。先核對T0 Training/Validation，全部凍結後重擬合，最後解鎖Test並核對T0 Test。T0全部核心指標容差1e−10。\n\nA60/30/90/30；B2460/1230/3690/1230。SVM初始base/preprocessing用2021–22、校準2022–23；final base前兩季、校準2023–24。Threshold0.5，Regression不clip。完整fit roles及warnings在logs，不隱藏QDA Gate、rank或convergence失敗。\n',
    '## 3. Full Results — Stage1 Frozen Hyperparameters\n',
    '## 4. Full Results — Stage2 Validation Tuning\n',
    '## 5. Validation-selected versus Lowest Observed Test\n\n下表choice僅依Validation，Test最低只作事後描述，不替換所選模型或原正式主模型。\n\n'+table(win),
    '## 6. Same-model Transformation Differences\n\nDelta Loss=Transformed−Own T0，負值改善；Improvement%=100×(T0−Transformed)/T0。完整原精度CSV分開保留Stage1/2。\n\n'+table(comp),
    '## 7. Historical Baseline Controls\n\nH0=原F0；H1=F0＋歷史平方（A上一季WP，B各隊lag WP/cumulative/recent5/recent10先平方再差）；H2=F7；H3=F7＋T2；H4=F7＋T3。為避免非nested對照混淆，另預先固定H5=F7＋歷史平方、H6=H5＋T2、H7=H5＋T3，直接比較H5/H6/H7可檢查超越非線性歷史控制後的salary/roster變化。全用各family既有F7 HP，沒有control調參。這仍是整個薪資／陣容block，不能孤立薪資因果效果。\n',
    '## 8. Diagnostics and Failure Transparency\n\nFeature count、N/p、Training correlation、VIF、rank、condition、missing/infinite、刪除欄、ConvergenceWarnings全部保存。OLS rank不足／condition>1e10不納入選擇，QDA沿原class rank/condition gate，不為成功率降低標準；Ridge可在共線時穩定估計但不保證改善。T5A27個輸入僅60樣本，含Intercept N/(p+1)更低；特徵轉換不增加樣本。\n',
    '## 9. Learning Curves and Nonlinear Responses\n\nA只能以一季30隊及兩季60隊對固定2023–24做兩點診斷，不能隨機抽球隊作漂亮曲線，亦不能從兩點證明RF/XGB較差是樣本不足。B固定日期前綴、沒有random split。轉換與HP已用同Validation選，learning診斷有選擇樂觀，非獨立assessment。\n\n非線性圖使用Training-fit OLS T0/T2/T3及Validation選定RF/XGB，固定實際Training Reference；Roster沿F↔G保持Center與總和1。只展示Training range/hull/NN/joint support內點，灰區非低勝率，沒有因果或最適配置主張。單調轉換不必改善trees；原變數與新增轉換共存時RF的feature sampling及有限樣本切分也會改變。\n',
    '## 10. Research Questions and Limitations\n\n下方由實際結果自動整理，不預設轉換有效。單一已見Test、A小樣本、Team/Dyadic依賴、Validation多重選擇、資料vintage與薪資代理限制仍在；無iid顯著性或因果結論。所有新增結論只能列探索性。\n',
    '## 11. Reproducibility and Outputs\n\nWindows .venv-nba／CPU1／seed42；無安裝套件、GPU、WSL、Commit／Push。完整grid、Feature Definitions、freeze markers、角色、warnings、原始精度結果、來源SHA與舊產物保護在configs/results/logs及experiment_manifest.json。完成目錄不允許覆寫；重現須另取版本目錄並保有合法相同來源。\n']
    for j,stage in [(3,'frozen'),(4,'tuned')]:
        for task in ['A','B']:
            df=pd.read_csv(out/f'results/{"frozen_hyperparameters" if stage=="frozen" else "tuned_hyperparameters"}/{task}_full_results.csv')
            sections[j]+='\n### Experiment '+task+'\n\n'+table(df)
    diagnostic=pd.read_csv(out/'results/diagnostics/feature_diagnostics.csv');sections[8]+='\n'+table(diagnostic.drop(columns=['removed_columns']))
    # Evidence-based per-stage task answers and transparent overfit flags.
    findings=[]
    for stage in ['frozen','tuned']:
        for task in ['A','B']:
            w=win[win.stage.eq(stage)&win.task.eq(task)];changed=w[~w.validation_selected_transformation.eq('T0')];improved=changed[changed.delta_test_loss<0]
            findings.append(dict(stage=stage,task=task,model_families=len(w),validation_selected_non_T0=len(changed),test_improved_after_validation_selection=len(improved),best_validation_row=w.sort_values('selected_validation_loss').iloc[0].to_dict()))
    sections[10]+='\n### Validation-selected Evidence\n\n'+table(pd.DataFrame([{k:v for k,v in r.items() if k!='best_validation_row'} for r in findings]))
    for record in findings:
        b=record['best_validation_row'];sections[10]+=f'\n- {record["stage"]}/{record["task"]}：Validation最低為 {b["model"]}/{b["validation_selected_transformation"]}，Validation Loss={b["selected_validation_loss"]:.6f}、Test Loss={b["selected_test_loss"]:.6f}；其同family T0 Test={b["original_test_loss"]:.6f}。此winner不是由Test選擇。\n'
    sections[10]+='\n### Historical nonlinear control: primary OLS/LDA\n\n'+table(controls[((controls.task=='A')&controls.model.eq('Linear Regression'))|((controls.task=='B')&controls.model.eq('LDA'))][['task','model','transformation','status','validation_RMSE','test_RMSE','validation_Log_Loss','test_Log_Loss']])
    sections[11]+='\n## Figure Index\n\n'+'\n'.join(f'- [{r["figure"]}]({r["path"]}) — {r["question"]}' for r in FIGURES)
    report='\n'.join(sections)
    with (out/'FEATURE_TRANSFORMATION_REPORT.md').open('x',encoding='utf8') as f:f.write(report)
    with (out/'results/research_findings.json').open('x',encoding='utf8') as f:json.dump(findings,f,indent=2)
    readme='''# Feature Transformation Experiment — 2026-12-25\n\nPost-test Exploratory Feature Transformation Experiment. Original A/B/C, reports and slides remain untouched. No Commit or Push.\n\n- [Full experiment report](FEATURE_TRANSFORMATION_REPORT.md)\n- [Feature definitions](configs/feature_definitions.json) and [predeclared protocol/grids](configs/predeclared_protocol.json)\n- [All selected results](results/all_selected_train_validation_test_results.csv)\n- [Same-model changes](results/same_model_transformation_comparison.csv)\n- [Validation-only choices](results/validation_selected_model_comparison.csv)\n- [Historical controls](results/historical_baseline_control.csv)\n- [Diagnostics](results/diagnostics/feature_diagnostics.csv), [warnings](logs/model_warnings.csv)\n- [Figure index](figures/figure_index.csv), [learning diagnostics](results/learning_curves.csv)\n- [T0 initial reproduction](results/t0_initial_reproduction.csv), [T0 final reproduction](results/t0_final_reproduction.csv)\n- [Manifest](experiment_manifest.json) and [preservation checks](logs/final_integrity_verification.json)\n\nUse the existing Windows interpreter; do not install packages. From repository root:\n\n```powershell\n./.venv-nba/Scripts/python.exe -X utf8 -B nba_payroll_roster_project/experiments/feature_transformation_20261225_v1/scripts/test_features.py\n```\n\nExecution: `scripts/run_experiment.py` creates a run marker and refuses an existing run. To replay, copy the source scripts into a new version directory under the same project experiments folder; use original legally available split files/configurations and pinned dependencies. The script fits initial candidates, freezes all choices, completes Development fits, then unlocks fixed Test evaluation. It never rewrites old experiments. PNG only. The local row-level predictions are not publication-ready data. Full reproduction needs local original artifacts/results, not a clean-clone one-command claim.\n'''
    with (out/'README.md').open('x',encoding='utf8') as f:f.write(readme)
