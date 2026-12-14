from common import *
from ternary_plots import plt,savefig

def make_ice_plots(roster,minute,averages,profiles,comparison):
    for task,names,filename in [('A',MAIN_A,'roster_composition_ice'),('B',MAIN_B,'classification_composition_ice')]:
        fig,axes=plt.subplots(len(names),3,figsize=(17,3.5*len(names)),squeeze=False)
        for i,name in enumerate(names):
            for j,path in enumerate(PATHS):
                ax=axes[i,j];d=roster[(roster.task==task)&(roster.model==name)&(roster.path==path)]
                for ref,g in d.groupby('reference_row_id'):
                    v=g[g.supported];ax.scatter(100*v.delta,v.difference_pp,color='#666666',s=4,alpha=.17)
                av=averages[(averages.task==task)&(averages.representation=='Roster F7')&(averages.model==name)&(averages.path==path)]
                av=av[av.balanced_mean_difference_pp.notna()];ax.scatter(100*av.delta,av.balanced_mean_difference_pp,color='#b22222',s=24,label='Balanced ±5pp cohort mean')
                ax.axhline(0,color='black',lw=.5);ax.axvline(0,color='black',lw=.5);ax.set(title=name+'\n'+path,xlabel='Reallocated composition (percentage points)',ylabel='Prediction change (pp)');ax.grid(alpha=.15)
                if i==0 and j==0:ax.legend(fontsize=8)
        fig.suptitle('Compositional ICE — '+('Next-season WP' if task=='A' else 'Home Win Probability')+' — Supported Points Only',fontsize=14);fig.tight_layout(rect=(0,0,1,.96))
        savefig(filename,fig,'Compositional ICE','Inspect heterogeneous profiles on three sum-preserving paths','Each Development reference retains its other inputs','F→G, C→G, C→F','Each dot is a real prediction; no interpolation of tree steps. Red mean uses fixed balanced cohort.')
    fig,axes=plt.subplots(1,3,figsize=(17,5));teams=['GSW','PHX','OKC','BOS'];colors=['#4477AA','#CC6677','#228833','#AA7733']
    for ax,name in zip(axes,MAIN_A):
        for team,color in zip(teams,colors):
            ref=profiles['A'][team].row_id;d=roster[(roster.task=='A')&(roster.model==name)&(roster.reference_row_id==ref)&(roster.path=='Forward to Guard')&roster.supported]
            ax.scatter(100*d.delta,d.difference_pp,s=20,c=color,label=team)
        ax.axhline(0,c='black',lw=.5);ax.set(title=name,xlabel='Forward → Guard (pp)',ylabel='Predicted WP change (pp)');ax.legend();ax.grid(alpha=.15)
    fig.suptitle('Team-specific Response — Source Season 2022-23, Fixed Team Inputs');fig.tight_layout()
    savefig('team_specific_sensitivity',fig,'Team-specific Scenario Sensitivity','Compare actual teams under identical replacement','Each source2022–23 team historical WP, payroll and salary shares','Forward to Guard, Center fixed','OLS raw-scale slopes are common; nonlinear response can differ by profile and support.')
    fig,axes=plt.subplots(1,2,figsize=(14,5));paths=list(PATHS);width=.35
    for ax,task in zip(axes,['A','B']):
        d=comparison[comparison.task.eq(task)].set_index('path').reindex(paths);x=np.arange(3)
        ax.bar(x-width/2,d.roster_mean_absolute_difference_pp,width,label='Roster F7');ax.bar(x+width/2,d.minutes_mean_absolute_difference_pp,width,label='F0 + Minutes')
        ax.set_xticks(x,[p.replace(' to ',' → ') for p in paths],rotation=15);ax.set(title='Experiment '+task+' — Shared Supported Profiles',ylabel='Mean absolute prediction change (pp)');ax.legend()
        for i,r in enumerate(d.itertuples()):ax.text(i,0,f'N={r.common_supported_n}',ha='center',va='bottom',fontsize=8)
    fig.suptitle('Roster versus Minutes Sensitivity — Different Specifications, Not Pure Feature Effect');fig.tight_layout()
    savefig('roster_vs_minutes_comparison',fig,'Roster versus Minutes Sensitivity','Compare +5pp path responses','Common actual profiles; minute Unknown fixed','Three composition-preserving paths','Minutes does not control Payroll; conditional minute changes have raw size(1-U)×5pp.')
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,name in zip(axes,MAIN_A):
        d=roster[(roster.task=='A')&(roster.model==name)&np.isclose(roster.delta,.05)&roster.supported]
        for path in PATHS:
            v=d[d.path.eq(path)].difference_pp;ax.hist(v,bins=12,alpha=.45,label=path)
        ax.set(title=name,xlabel='+5pp prediction difference (pp)',ylabel='Supported Development profiles');ax.legend(fontsize=8)
    fig.tight_layout();savefig('prediction_difference_distribution',fig,'Prediction Difference Distribution','Show variation over actual profiles','Each Development row, supported path only','+5pp in three paths','No iid significance or confidence interval inferred from histogram.')
