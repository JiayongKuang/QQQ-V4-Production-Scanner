import json
from pathlib import Path
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='QQQ V4 Daily Signal',layout='wide')
st.title('QQQ V4 Daily Signal')
p=ROOT/'signal.json'
if not p.exists():
    st.error('signal.json has not been generated yet. Run the GitHub Action once.'); st.stop()
s=json.loads(p.read_text(encoding='utf-8'))
st.header('HOLD '+str(s.get('target','UNKNOWN')))
st.subheader(str(s.get('action','')))
a,b,c=st.columns(3)
def pct(v): return '—' if v is None else f'{float(v):.1%}'
a.metric('Crash',pct(s.get('crash'))); b.metric('Recovery',pct(s.get('recovery'))); c.metric('Leverage',pct(s.get('leverage')))
st.caption(f"Market date {s.get('date')} | model {s.get('run_id')} | generated {s.get('generated_at_utc')}")
h=ROOT/'signal_history.csv'
if h.exists():
    st.subheader('Signal history'); st.dataframe(pd.read_csv(h).tail(100).iloc[::-1],use_container_width=True)
