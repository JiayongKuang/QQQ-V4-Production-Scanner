import json
from pathlib import Path
import pandas as pd
import streamlit as st
from production_engine import list_models,scan_model,REGISTRY
st.set_page_config(page_title='QQQ V4 Production Scanner',layout='wide')
st.title('QQQ V4 Production Scanner')
st.caption('Frozen-model inference with automatic replay of every missed trading day. No training and no current-holding input.')
@st.cache_data(ttl=900,show_spinner=False)
def registry_table(): return list_models()
reg=registry_table()
if reg.empty:
    st.error('No trained bundles found. Train locally, then commit models/registry/<run_id> to GitHub.')
    st.stop()
labels={r.run_id:f"{r.run_id} | {r.model} | CAGR {r.CAGR:.2%} | MaxDD {r.MaxDD:.2%}" for _,r in reg.iterrows()}
run_id=st.selectbox('Select trained model',reg.run_id.tolist(),format_func=lambda x:labels[x])
row=reg[reg.run_id==run_id].iloc[0]
a,b,c=st.columns(3); a.metric('Model',row.model); b.metric('Anchor date',str(row.anchor_date)); c.metric('Anchor state',row.anchor_state)
if st.button('Download latest data and reconstruct today',type='primary'):
    try:
        with st.spinner('Loading frozen models and replaying missed trading days...'):
            out,meta,hist=scan_model(run_id)
        st.header(f"HOLD {out['target']}")
        st.subheader(out['action'])
        x,y,z=st.columns(3)
        x.metric('Crash','—' if out['crash'] is None else f"{out['crash']:.1%}")
        y.metric('Recovery','—' if out['recovery'] is None else f"{out['recovery']:.1%}")
        z.metric('Leverage','—' if out['leverage'] is None else f"{out['leverage']:.1%}")
        st.caption(f"Data through {out['market_date']} | replayed {out['replayed_days']} dates after {out['anchor_date']}")
        if not hist.empty:
            st.subheader('Reconstructed model-state history'); st.dataframe(hist.tail(100),use_container_width=True)
            st.download_button('Download replay history',hist.to_csv(index=False).encode(),f'{run_id}_replay.csv')
    except Exception as e: st.exception(e)
st.divider(); st.subheader('Selected model explainability')
folder=REGISTRY/run_id
for name in ['contributors.csv','feature_importance.csv','leaderboard.csv']:
    p=folder/name
    if p.exists():
        with st.expander(name):
            df=pd.read_csv(p); st.dataframe(df,use_container_width=True); st.download_button('Download '+name,p.read_bytes(),name,key=name)
with st.expander('Metadata'):
    st.json(json.loads((folder/'metadata.json').read_text()))
