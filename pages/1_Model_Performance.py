import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix, precision_recall_curve
from src.common import load_market,load_predictions,load_model,onset_hours,event_metrics

st.set_page_config(page_title='Model Performance',layout='wide')
st.title('Held-out Test Performance')
st.caption('Metrics computed from exported held-out predictions, not in-sample fitted predictions.')
df=load_market(); p=load_predictions(); _,config=load_model()
threshold=float(config['threshold'])
y=p['actual'].astype(int).to_numpy()
s=p['probability'].to_numpy()
pred=(s>=threshold).astype(int)
if len(np.unique(y))<2:
    st.warning('Test set needs both classes for ROC-AUC and precision-recall analysis.')
    st.stop()
e,det,er,lead,leads=event_metrics(p,onset_hours(df),threshold,int(config.get('horizon',3)))
metrics=[('Average Precision',f'{average_precision_score(y,s):.4f}'),('ROC-AUC',f'{roc_auc_score(y,s):.4f}'),('Precision',f'{precision_score(y,pred,zero_division=0):.2%}'),('Hourly recall',f'{recall_score(y,pred,zero_division=0):.2%}'),('F1',f'{f1_score(y,pred,zero_division=0):.4f}'),('Brier score',f'{brier_score_loss(y,s):.4f}'),('Event recall',f'{er:.2%}' if np.isfinite(er) else 'N/A'),('Mean lead time',f'{lead:.2f} h' if np.isfinite(lead) else 'N/A')]
for group in (metrics[:4],metrics[4:]):
    cols=st.columns(4)
    for col,(label,value) in zip(cols,group):col.metric(label,value)
st.caption(f'{det} detected of {e} fully evaluable depeg onsets · {int(((pred==1)&(y==0)).sum())} false-positive hourly alerts · {((pred==1)&(y==0)).sum()/len(p)*168:.3f} FP per 168 eligible hours')
left,right=st.columns(2)
with left:
    precision,recall,_=precision_recall_curve(y,s)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=recall,y=precision,mode='lines',name='XGBoost'))
    fig.add_hline(y=float(y.mean()),line_dash='dash',annotation_text='Positive-label rate')
    fig.update_layout(title='Precision–recall curve',xaxis_title='Recall',yaxis_title='Precision',height=380)
    st.plotly_chart(fig,use_container_width=True)
with right:
    cm=confusion_matrix(y,pred,labels=[0,1])
    fig=go.Figure(data=go.Heatmap(z=cm,x=['Predicted 0','Predicted 1'],y=['Actual 0','Actual 1'],text=cm,texttemplate='%{text}',colorscale='Blues'))
    fig.update_layout(title='Confusion matrix',height=380)
    st.plotly_chart(fig,use_container_width=True)
if leads:
    st.subheader('Warning lead time')
    counts=pd.Series(leads).value_counts().reindex([1,2,3],fill_value=0)
    fig=go.Figure(go.Bar(x=counts.index.astype(str),y=counts.values))
    fig.update_layout(xaxis_title='Hours before depeg onset',yaxis_title='Detected events',height=300)
    st.plotly_chart(fig,use_container_width=True)
st.info('Event recall requires all three preceding hours to have eligible predictions. The model was trained and evaluated on synthetic data.')
