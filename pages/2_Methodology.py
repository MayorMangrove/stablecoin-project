import streamlit as st
st.set_page_config(page_title='Methodology',layout='wide')
st.title('Methodology and Limitations')
st.markdown('''
### Research question
Can a supervised machine-learning model warn of a new downward stablecoin depeg (price below **$0.98**) within the following **three hours**?

### Synthetic market
The project simulates market stress, liquidity, redemption pressure, stablecoin price, circulating supply, and market capitalization. Price dynamics are partly determined by simulated market pressure; predictive performance therefore reflects the chosen data-generating process.

### Feature engineering
The model uses current price, liquidity, redemption, pressure, rolling downside peg deviation, short-horizon percentage returns, realized volatility, and 24-hour supply and market-capitalization changes. All features must be available at prediction time.

### Target and eligibility
A positive label indicates that a **new** downward depeg begins within the next three hours. Hours already experiencing a depeg are excluded from prediction. The final three hours lack a complete forecast horizon and are excluded.

### Model development
XGBoost is tuned using expanding-window time-series cross-validation and Average Precision, with a three-hour target-window purge. A later chronological test period is held out. An alert is issued when the model score exceeds the development-selected threshold.

### Evaluation
Average Precision measures ranking quality across thresholds. Hourly precision and recall measure individual warning windows. Event-level recall counts distinct depeg onsets with at least one valid warning in the preceding three hours. Mean lead time measures how early detected events were flagged.

### Limitations
- **Synthetic data only:** This is not a live market monitoring system.
- **Simulation dependence:** The relationships among stress, pressure, and prices are imposed by the simulator.
- **Uncalibrated probabilities:** Model scores should not be interpreted as validated real-world depeg probabilities.
- **Event eligibility:** Reported event recall is conditional on complete eligible pre-onset prediction coverage.
- **No financial decisions:** The dashboard is an educational research demonstration.
''')
