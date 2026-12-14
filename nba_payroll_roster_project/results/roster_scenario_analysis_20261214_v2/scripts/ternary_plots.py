from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','font.size':10,'axes.titlesize':11,'savefig.facecolor':'white','pdf.fonttype':42})
FIGURES=[]
def savefig(name,fig,title,purpose,fixed,changed,interpretation,limits='Model-based response; not causal; gray denotes unsupported inputs.'):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    for suffix in ['png','pdf']:
        path=dest/(name+'.'+suffix);assert not path.exists()
        kwargs={'dpi':300} if suffix=='png' else {'metadata':{'CreationDate':None,'ModDate':None,'Title':title}}
        fig.savefig(path,bbox_inches='tight',**kwargs)
    FIGURES.append(dict(figure_id=name,title=title,png='figures/'+name+'.png',pdf='figures/'+name+'.pdf',purpose=purpose,fixed_features=fixed,changed_features=changed,interpretation=interpretation,limitations=limits,prediction_source='Actual saved frozen pipeline predictions; no interpolation',research_positioning='Post-test Exploratory Model-based Scenario Analysis'))
    plt.close(fig)
def xy(q):
    q=np.asarray(q);return q[:,1]+.5*q[:,2],np.sqrt(3)/2*q[:,2]
def draw(ax,d,title,norm,cmap='viridis',reference=None,scenarios=None,obs=None,value='prediction'):
    d=d[d.grid_types.str.contains('simplex_2pct')] if 'grid_types' in d else d
    x,y=xy(d[['g','f','c']]);valid=d.supported.to_numpy(bool)
    ax.scatter(x[~valid],y[~valid],s=22,c='#e0e0e0',marker='h',linewidths=0)
    ax.scatter(x[valid],y[valid],s=22,c=d.loc[valid,value],cmap=cmap,norm=norm,marker='h',linewidths=0)
    if obs is not None:
        ox,oy=xy(np.unique(obs,axis=0));ax.scatter(ox,oy,s=9,facecolors='none',edgecolors='#333333',alpha=.32,linewidths=.5)
    ax.plot([0,1,.5,0],[0,0,np.sqrt(3)/2,0],color='#333333',lw=1)
    ax.text(-.015,-.045,'Guard 100%',ha='left',va='top');ax.text(1.015,-.045,'Forward 100%',ha='right',va='top');ax.text(.5,np.sqrt(3)/2+.025,'Center 100%',ha='center')
    if reference is not None:
        rx,ry=xy(np.asarray(reference)[None,:]);ax.scatter(rx,ry,marker='*',s=100,c='black',edgecolors='white',linewidths=.5,zorder=7)
    if scenarios is not None:
        offsets={'A':(8,18),'B':(-90,-28),'C':(8,-28),'D':(8,9)}
        for row in scenarios[scenarios.scenario_id.isin(list('ABCD'))].itertuples():
            sx,sy=xy(np.array([[row.g,row.f,row.c]]));ax.scatter(sx,sy,s=26,c='white',edgecolors='#9b2226' if not row.supported else 'black',zorder=8)
            text=f'{row.scenario_id}: {100*row.prediction:.1f}%'+(' *' if not row.supported else '')
            ax.annotate(text,(sx[0],sy[0]),xytext=offsets[row.scenario_id],textcoords='offset points',fontsize=8,bbox={'facecolor':'white','edgecolor':'none','alpha':.8},zorder=9)
    ax.set(xlim=(-.09,1.09),ylim=(-.09,.98),aspect='equal',title=title);ax.axis('off')
def figure_norm(d,value='prediction',difference=False):
    valid=d[d.supported][value]
    if difference:
        scale=max(float(valid.abs().max()),1e-8);return TwoSlopeNorm(vmin=-scale,vcenter=0,vmax=scale)
    lo,hi=float(valid.min()),float(valid.max())
    if hi-lo<1e-12:lo-=1e-8;hi+=1e-8
    return Normalize(lo,hi)
def finish_ternary(fig,axes,norm,label,cmap='viridis',footer=True):
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=np.asarray(axes).ravel().tolist(),fraction=.022,pad=.025);cb.set_label(label)
    if footer:fig.text(.5,.01,'Gray: outside Development support | Star: actual reference | * Scenario extrapolation | Observed points are compositions, not feasibility guarantees',ha='center',fontsize=8)

def make_ternary(grids,scenarios,profiles,dev,minute_grid):
    ga=grids[(grids.task=='A')&grids.model.isin(MAIN_A)];gb=grids[(grids.task=='B')&grids.model.isin(MAIN_B)]
    anorm=figure_norm(ga);bnorm=figure_norm(gb);dnorm=figure_norm(ga[ga.profile_id=='reference'],value='difference_pp',difference=True)
    q0=profiles['A']['reference'][RC].to_numpy(float);obs=dev['A'][RC].to_numpy(float)
    for name,slugname in zip(MAIN_A,['linear_regression','random_forest','xgboost']):
        d=ga[(ga.model==name)&(ga.profile_id=='reference')];ss=scenarios[(scenarios.task=='A')&(scenarios.model==name)&(scenarios.profile_id=='reference')]
        fig,ax=plt.subplots(figsize=(7,6));draw(ax,d,name+' / F7 — Next-season WP',anorm,reference=q0,scenarios=ss,obs=obs);finish_ternary(fig,[ax],anorm,'Predicted winning percentage')
        savefig('ternary_'+slugname,fig,name+' Roster Composition Response','Compare legal G/F/C compositions','Actual Development reference: historical WP, Payroll Ratio, position salary shares','G/F/C roster proportions','Colors are pointwise real model predictions; A-D markers can be extrapolation.')
    for difference,filename in [(False,'ternary_regression_comparison'),(True,'ternary_prediction_difference')]:
        fig,axes=plt.subplots(1,3,figsize=(18,6));norm=dnorm if difference else anorm;cmap='RdBu_r' if difference else 'viridis'
        for ax,name in zip(axes,MAIN_A):
            d=ga[(ga.model==name)&(ga.profile_id=='reference')];ss=scenarios[(scenarios.task=='A')&(scenarios.model==name)&(scenarios.profile_id=='reference')]
            draw(ax,d,name+' / F7',norm,cmap,reference=q0,scenarios=None if difference else ss,obs=obs,value='difference_pp' if difference else 'prediction')
        fig.suptitle('Roster Composition — '+('Change from Actual Reference (pp)' if difference else 'Frozen-model Next-season WP'),fontsize=15)
        finish_ternary(fig,axes,norm,'Prediction difference (percentage points)' if difference else 'Predicted winning percentage',cmap)
        savefig(filename,fig,'Regression Ternary Comparison','Compare three frozen F7 responses','Same actual reference and support mask','G/F/C composition','Shared scale; no smoothing; model disagreement is retained.')
    budgets=['budget_low_P25','budget_median_P50','budget_high_P75'];fig,axes=plt.subplots(3,3,figsize=(18,16))
    for i,name in enumerate(MAIN_A):
        for j,key in enumerate(budgets):
            d=ga[(ga.model==name)&(ga.profile_id==key)];ratio=profiles['A'][key].lag_payroll_ratio
            draw(axes[i,j],d,f'{name}\n{key.replace("budget_","")} Payroll Ratio={ratio:.3f}',anorm,reference=q0,obs=obs)
    finish_ternary(fig,axes,anorm,'Predicted winning percentage');savefig('ternary_budget_comparison',fig,'Budget by Roster Composition','Check budget interaction','Same reference historical WP and salary shares','Payroll P25/P50/P75 and legal roster shares','Different support masks reflect joint inputs; OLS has no budget-roster interaction.')
    q0b=profiles['B']['reference'][['home_'+c for c in RC]].to_numpy(float);obsb=dev['B'][['home_'+c for c in RC]].to_numpy(float)
    fig,axes=plt.subplots(1,4,figsize=(23,6))
    for ax,name in zip(axes,MAIN_B):
        d=gb[(gb.model==name)&(gb.profile_id=='reference')];ss=scenarios[(scenarios.task=='B')&(scenarios.model==name)&(scenarios.profile_id=='reference')]
        draw(ax,d,name+' / F7\nHome Win Probability',bnorm,reference=q0b,scenarios=ss,obs=obsb)
    finish_ternary(fig,axes,bnorm,'Predicted home win probability');savefig('ternary_classification_comparison',fig,'Home Roster Composition and Win Probability','Change only home roster composition','Same actual game, opponent roster, history and salary features','Home G/F/C, rebuilding home-away differences','Not next-season WP; calibrated probabilities for applicable models.')
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,task in zip(axes,['A','B']):
        d=minute_grid[minute_grid.task.eq(task)];norm=figure_norm(d)
        title='Minutes OLS — Next-season WP' if task=='A' else 'Minutes LDA — Home Win Probability'
        draw(ax,d,title+f'\nFixed Unknown={d.unknown_share.iloc[0]:.3%}',norm)
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=ax,fraction=.04);cb.set_label('Predicted value')
    fig.text(.5,.02,'Coordinates: conditional G/F/C shares of non-Unknown minutes; raw model inputs=(1-U)q. Minutes models do not include Payroll.',ha='center',fontsize=9)
    savefig('ternary_minutes_conditional',fig,'Conditional Minutes Ternary','Explore minute composition without dropping Unknown','Own actual reference and Unknown share','Conditional G/F/C minutes','Different specification from F7; not a controlled feature-effect comparison.')

def make_scenario_bars(scenarios):
    for task,filename in [('A','regression_scenario_comparison'),('B','classification_scenario_comparison')]:
        d=scenarios[(scenarios.task==task)&(scenarios.profile_id=='reference')];names=d.model.drop_duplicates().tolist();fig,ax=plt.subplots(figsize=(16,6));colors=['#4477AA','#66AA55','#CC6677','#AA9933']
        for i,sid in enumerate('ABCD'):
            q=d[d.scenario_id.eq(sid)].set_index('model').reindex(names);bars=ax.bar(np.arange(len(names))+(i-1.5)*.19,100*q.prediction,width=.18,label='Scenario '+sid,color=colors[i])
            for bar,supported in zip(bars,q.supported):
                if not supported:bar.set_hatch('///');bar.set_edgecolor('black')
        ref=d[d.scenario_id.eq('Reference')].set_index('model').reindex(names)
        ax.scatter(np.arange(len(names)),100*ref.prediction,c='black',marker='_',s=250,label='Actual reference',zorder=5)
        ax.set_xticks(np.arange(len(names)),names,rotation=25,ha='right');ax.set_ylabel('Predicted next-season WP (%)' if task=='A' else 'Predicted home win probability (%)');ax.set_title('Frozen F7 Models — Actual Scenario Predictions');ax.legend(ncol=5)
        ax.text(.01,.01,'Hatching denotes extrapolation, not a recommended roster.',transform=ax.transAxes);fig.tight_layout()
        savefig(filename,fig,'Scenario A-D Comparison','Compare all frozen F7 model predictions','Same actual reference per task','A/B/C/D legal composition','Hatched scenarios lack historical support.')
