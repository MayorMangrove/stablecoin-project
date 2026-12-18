"""Run in the SAME notebook kernel after fitting the final model:
    exec(open('export_dashboard.py').read())
Requires: best_model or grid, features, test, test_prob, combined_df or depeg_2.
"""
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
Path('data').mkdir(exist_ok=True)
Path('models').mkdir(exist_ok=True)

full = globals().get('combined_df', globals().get('depeg_2'))
if full is None:
    raise ValueError('Missing complete simulation: combined_df or depeg_2')
if 'current_depeg' not in full.columns or not full['current_depeg'].astype(bool).any():
    raise ValueError('Full simulation must include ongoing depeg observations.')
model = globals().get('best_model')
if model is None:
    model = grid.best_estimator_
feature_names = list(globals()['features'])
selected_threshold = float(globals().get('chosen_threshold', 0.46))
if not 0 <= selected_threshold <= 1:
    raise ValueError('Invalid threshold')

config = {'features':feature_names,'threshold':selected_threshold,'horizon':3,'depeg_threshold':0.98}
joblib.dump(model,'models/xgboost_model.pkl')
joblib.dump(config,'models/model_config.pkl')
full.copy().rename_axis('hour').to_parquet('data/dashboard_data.parquet')
held_out = globals()['test']
prob = np.asarray(globals()['test_prob'])
if len(prob) != len(held_out):
    raise ValueError('test_prob and test rows do not match')
pd.DataFrame({'hour':held_out.index.to_numpy(),'actual':held_out['depeg_next_3h'].astype(int).to_numpy(),'probability':prob}).to_csv('data/test_predictions.csv',index=False)
print('Export complete: model, config, complete market, and test predictions.')
