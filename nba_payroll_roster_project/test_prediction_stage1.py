"""Temporal leakage adversarial tests; no estimator or preprocessor fitting."""
import unittest
import pandas as pd
import numpy as np
from prepare_prediction_stage1 import pregame_history,lagged_teams,LAG_FIELDS,feature_sets

def sample_games():
    return pd.DataFrame({'game_id':['0022400001','0022400002','0022400003'],
        'season_end_year':[2025]*3,'game_date':['2024-10-22','2024-10-24','2024-10-25'],
        'home_team_id':['a','a','a'],'away_team_id':['b','b','b'],'home_win':[1,0,1]})

def sample_teams():
    rows=[]
    for year in range(2021,2026):
        for team in range(30):
            r={key:float(year+team/100) for key in LAG_FIELDS}
            r.update(season_end_year=year,season=f'{year-1}-{str(year)[2:]}',team_id=str(team),team_name=str(team),winning_percentage=team/30)
            rows.append(r)
    return pd.DataFrame(rows)

class TemporalTests(unittest.TestCase):
    def test_current_result_not_in_current_features(self):
        games=sample_games(); a=pregame_history(games)
        games.loc[1,'home_win']=1; b=pregame_history(games)
        cols=['team_id','pregame_cumulative_wp','pregame_recent5_wp','pregame_recent10_wp','rest_days']
        pd.testing.assert_frame_equal(a[a.game_id=='0022400002'][cols].reset_index(drop=True),b[b.game_id=='0022400002'][cols].reset_index(drop=True))

    def test_future_result_does_not_change_any_earlier_feature(self):
        games=sample_games(); a=pregame_history(games); games.loc[2,'home_win']=0; b=pregame_history(games)
        cols=['game_id','team_id','pregame_cumulative_wp','pregame_recent5_wp','pregame_recent10_wp','rest_days']
        pd.testing.assert_frame_equal(a[cols],b[cols])

    def test_past_result_is_allowed_to_update_next_state(self):
        games=sample_games(); a=pregame_history(games); games.loc[0,'home_win']=0; b=pregame_history(games)
        before=a[(a.team_id=='a')&(a.game_id=='0022400002')].pregame_cumulative_wp.iloc[0]
        after=b[(b.team_id=='a')&(b.game_id=='0022400002')].pregame_cumulative_wp.iloc[0]
        self.assertEqual((before,after),(1,0))

    def test_opening_history_is_unknown_and_back_to_back_rest_is_zero(self):
        a=pregame_history(sample_games()); g=a[a.team_id=='a']
        self.assertTrue(pd.isna(g.pregame_cumulative_wp.iloc[0])); self.assertTrue(pd.isna(g.rest_days.iloc[0]))
        self.assertEqual(g.rest_days.iloc[-1],0)

    def test_no_order_guessed_for_same_team_same_day(self):
        g=sample_games(); g.loc[1,'game_date']=g.loc[0,'game_date']
        with self.assertRaises(AssertionError): pregame_history(g)

    def test_explicit_season_team_lag_survives_shuffled_input(self):
        source=sample_teams().sample(frac=1,random_state=42); out=lagged_teams(source)
        selected=out[(out.team_id=='7')&(out.target_season_end_year==2025)].iloc[0]
        self.assertEqual(selected.lag_team_payroll,2024.07)

    def test_target_season_financial_values_cannot_change_lagged_inputs(self):
        source=sample_teams(); before=lagged_teams(source)
        source.loc[source.season_end_year.eq(2025),'team_payroll']=1e12
        after=lagged_teams(source)
        pd.testing.assert_frame_equal(before,after)

    def test_complete_compositions_not_all_in_model_matrix(self):
        for sets in feature_sets().values():
            for columns in sets.values(): self.assertFalse(any('center_' in c for c in columns))

if __name__=='__main__': unittest.main()
