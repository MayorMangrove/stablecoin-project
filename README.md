# Stablecoin Depeg Risk Monitor

Interactive Streamlit demonstration of an XGBoost early-warning classifier trained on synthetic stablecoin market data.

## Export your trained artifacts

1. Copy this folder into the directory where your notebook runs, or run your notebook from this project directory.
2. Correct the notebook's test threshold usage: `test_pred = (test_prob >= chosen_threshold).astype(int)`.
3. In the notebook kernel **after training**, ensure `combined_df` (or `depeg_2`) is the *complete* simulation, `test` is the held-out test set, `test_prob` is the fitted model's test probabilities, and `features` matches the fitted model.
4. Set `chosen_threshold = 0.46` (or your frozen development-selected threshold).
5. Run `exec(open('export_dashboard.py').read())` from the project root.

The export creates `models/xgboost_model.pkl`, `models/model_config.pkl`, `data/dashboard_data.parquet`, and `data/test_predictions.csv`. These files must exist before starting the app. Do not load untrusted pickle files.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Push the project (including exported model and demo data) to a GitHub repository. On https://share.streamlit.io/ choose **Create app**, select the repository and branch, and set the main file to `app.py`. Pin dependency versions to match the environment that exported the model if you encounter compatibility issues.

## Research limitations

All data is synthetic. The model is not validated on real-world stablecoin markets. The dashboard uses held-out test predictions for historical replay. Do not interpret model scores as calibrated real-world probabilities.
