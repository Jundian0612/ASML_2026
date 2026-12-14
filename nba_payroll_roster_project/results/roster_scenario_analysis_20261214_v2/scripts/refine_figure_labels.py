"""Label-only scientific figure revision from existing predictions; no fits."""
from pathlib import Path
import common
BASE=common.BASE
common.OUT=BASE/'figure_label_review'
common.OUT.mkdir(exist_ok=False)
import ternary_plots as plotting
import pandas as pd

def main():
    grids=common.read(BASE/'ternary_prediction_grid.csv')
    scenarios=pd.concat([common.read(BASE/'regression_scenario_predictions.csv'),common.read(BASE/'classification_scenario_predictions.csv')])
    raw=common.read(BASE/'reference_profiles.csv')
    profiles={t:{r.profile_id:r for _,r in raw[raw.task.eq(t)].iterrows()} for t in ['A','B']}
    dev={t:common.load_development(t) for t in ['A','B']}
    minutes=common.read(BASE/'minutes_conditional_ternary_grid.csv')
    plotting.make_ternary(grids,scenarios,profiles,dev,minutes)
    revised=pd.DataFrame(plotting.FIGURES)
    revised['png']='figure_label_review/'+revised.png
    revised['pdf']='figure_label_review/'+revised.pdf
    with (common.OUT/'revised_figure_index.csv').open('x',encoding='utf8',newline='') as h:revised.to_csv(h,index=False)
    print('Label-only revision:',len(revised),'figure pairs; original figures retained.')

if __name__=='__main__':main()
