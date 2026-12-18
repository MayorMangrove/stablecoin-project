import numpy as np
import plotly.graph_objects as go
import streamlit as st
from src.common import load_market, load_predictions, load_model, onset_hours

st.set_page_config(page_title='Stablecoin Risk Monitor', page_icon='📈', layout='wide')
df = load_market()
pred = load_predictions()
model, config = load_model()
features = config['features']
threshold = float(config['threshold'])

st.title('Stablecoin Depeg Risk Monitor')
st.caption('Synthetic-data research demonstration · XGBoost · Three-hour early-warning horizon')
st.info('Research prototype: simulated market data and model scores are not live prices or validated real-world risk estimates.', icon='ℹ️')

hours = pred['hour'].astype(int).tolist()
if not hours:
    st.error('No test predictions available.')
    st.stop()

onsets = onset_hours(df)
test_onsets = [int(t) for t in onsets if hours[0] <= t <= hours[-1]]
selected_event = st.sidebar.selectbox('Replay', ['Manual hour'] + [f'Depeg onset at hour {t}' for t in test_onsets])
if selected_event == 'Manual hour':
    selected = st.sidebar.slider('Test simulation hour', 0, len(hours)-1, min(200, len(hours)-1))
    hour = hours[selected]
else:
    event_hour = int(selected_event.rsplit(' ', 1)[-1])
    candidates = [h for h in hours if h <= event_hour-1]
    default = candidates[-1] if candidates else hours[0]
    hour = st.sidebar.select_slider('Replay hour', options=hours, value=default)

history_length = st.sidebar.selectbox('Lookback window', [24, 72, 168, 336], index=2, format_func=lambda x: f'{x} hours')
current = df.loc[hour]
row = pred.loc[pred['hour'] == hour].iloc[0]
risk = float(row['probability'])
alert = risk >= threshold

c1,c2,c3,c4 = st.columns(4)
c1.metric('Stablecoin price', f"${current['price']:.4f}")
c2.metric('Estimated 3h depeg risk', f'{risk:.2%}')
c3.metric('Alert status', 'ELEVATED' if alert else 'NO ALERT')
c4.metric('Circulating supply', f"{current['circulating_supply']/1e9:.3f}B")

st.caption(f'Selected hour: {hour:,} · Alert threshold: {threshold:.2f} · Predictions shown are held-out test predictions.')
if bool(current['current_depeg']):
    st.warning('A depeg is already occurring. Early-warning alerts are not applicable at this hour.')
elif alert:
    st.error('Model warning: elevated estimated risk of a new depeg in the next three hours.')
else:
    st.success('No warning triggered at the selected threshold.')

left,right = st.columns([3,2])
with left:
    history = df.loc[max(int(df.index.min()),hour-history_length):hour]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index,y=history['price'],mode='lines',name='Price'))
    fig.add_hline(y=1, line_dash='dash', annotation_text='$1 peg')
    fig.add_hline(y=float(config.get('depeg_threshold',0.98)),line_dash='dot',line_color='#dc2626',annotation_text='Depeg boundary')
    fig.update_layout(title='Observed price history (no future prices)',xaxis_title='Simulation hour',yaxis_title='Price (USD)',height=390,margin=dict(l=20,r=20,t=55,b=25))
    st.plotly_chart(fig,use_container_width=True)
with right:
    past = pred.loc[pred['hour'].between(hour-history_length,hour)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=past['hour'],y=past['probability'],mode='lines',name='Model risk'))
    fig.add_hline(y=threshold,line_dash='dash',line_color='#dc2626',annotation_text='Alert threshold')
    fig.update_layout(title='Out-of-sample risk history',xaxis_title='Simulation hour',yaxis_title='Model score',yaxis_range=[0,1],height=390,margin=dict(l=20,r=20,t=55,b=25))
    st.plotly_chart(fig,use_container_width=True)

st.subheader('Market conditions')
c1,c2,c3,c4 = st.columns(4)
c1.metric('Liquidity indicator',f"{current['liquidity']:.4f}")
c2.metric('Redemption indicator',f"{current['redemption']:.4f}")
c3.metric('Pressure',f"{current['pressure']:.4f}")
c4.metric('Market capitalization',f"${current['market_cap']/1e9:.3f}B")

with st.expander('Explain this prediction (SHAP)'):
    try:
        import shap
        import matplotlib.pyplot as plt
        x = df.loc[[hour],features]
        if x.isna().any().any():
            st.info('Some predictors are unavailable at this hour.')
        else:
            estimator = model.named_steps['model'] if hasattr(model,'named_steps') else model
            explainer = shap.TreeExplainer(estimator)
            explanation = explainer(x)
            shap.plots.waterfall(explanation[0],show=False,max_display=12)
            st.pyplot(plt.gcf(),clear_figure=True)
            plt.close('all')
            st.caption('SHAP contributions may be in log-odds units. They describe the fitted model, not causal effects.')
    except Exception as exc:
        st.warning(f'SHAP plot unavailable: {exc}')

st.divider()
st.caption('Historical replay of synthetic data. The model and alert threshold were selected before the test period. The displayed outcomes are not financial advice.')
