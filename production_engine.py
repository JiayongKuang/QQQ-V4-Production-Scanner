from __future__ import annotations
import json, shutil, joblib
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import engine_core as core

ROOT=Path(__file__).resolve().parent
REGISTRY=ROOT/'models'/'registry'
REGISTRY.mkdir(parents=True,exist_ok=True)
TARGETS=('crash','recovery','leverage')

def advance_state(row, thresholds, context):
    """One exact V4 state-machine step, including confirmation memory."""
    state=context['state']; pending=context.get('pending'); count=int(context.get('count',0))
    want=('CASH' if float(row['crash']) >= thresholds['crash_exit'] else
          ('TQQQ' if float(row['recovery']) >= thresholds['recovery_enter'] or
                     float(row['leverage']) >= thresholds['leverage_enter'] else state))
    if want != state:
        if pending == want: count += 1
        else: pending, count = want, 1
        if count >= int(thresholds['confirm_days']):
            state, pending, count = want, None, 0
    else:
        pending, count = None, 0
    return {'state':state,'pending':pending,'count':count}

def replay(probabilities, thresholds, initial=None):
    ctx=dict(initial or {'state':'TQQQ','pending':None,'count':0}); rows=[]
    for dt,row in probabilities.sort_index().iterrows():
        previous=ctx['state']; ctx=advance_state(row,thresholds,ctx)
        rows.append({'Date':dt,'PreviousState':previous,'Target':ctx['state'],
                     'Action':('REMAIN '+ctx['state'] if previous==ctx['state'] else 'SWITCH TO '+ctx['state']),
                     'Crash':float(row.crash),'Recovery':float(row.recovery),'Leverage':float(row.leverage),
                     'Pending':ctx.get('pending'),'ConfirmationCount':ctx.get('count',0)})
    return ctx,pd.DataFrame(rows)

def contributor_group(feature):
    if feature.startswith('vix_'): return 'VIX'
    if feature.startswith('credit_'): return 'Credit (HYG/IEF)'
    if feature.startswith('yc_'): return 'Yield curve'
    if feature.startswith('sp_'): return 'S&P breadth'
    return 'QQQ-derived'

def register_latest(run_name=None):
    """Run after core.train_latest(). Creates a compact, commit-ready frozen bundle."""
    meta=json.loads((core.LATEST/'metadata.json').read_text())
    run_id=run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+str(meta['model']).lower()
    dst=REGISTRY/run_id
    if dst.exists(): raise FileExistsError(f'{run_id} already exists')
    dst.mkdir(parents=True)
    for target in TARGETS: shutil.copy2(core.LATEST/f'{target}.joblib',dst/f'{target}.joblib')
    # Use the walk-forward probability stream to recover the exact final V4 context.
    prob=pd.read_csv(core.OUT/'probability_stream.csv',parse_dates=['Date'],index_col='Date')
    ctx,history=replay(prob[list(TARGETS)],meta['thresholds'])
    anchor={'anchor_date':str(prob.index.max().date()),'state':ctx['state'],
            'pending':ctx.get('pending'),'count':ctx.get('count',0)}
    meta.update({'run_id':run_id,'deployment_mode':'frozen_inference_with_state_replay',
                 'anchor':anchor,'registered_at_utc':datetime.now(timezone.utc).isoformat()})
    (dst/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (dst/'state_anchor.json').write_text(json.dumps(anchor,indent=2),encoding='utf-8')
    history.tail(250).to_csv(dst/'anchor_history.csv',index=False)
    imp_path=core.OUT/'feature_importance.csv'
    if imp_path.exists():
        imp=pd.read_csv(imp_path); imp.to_csv(dst/'feature_importance.csv',index=False)
        x=imp.copy(); x['Contributor']=x['Feature'].map(contributor_group)
        x.groupby(['Target','Contributor'],as_index=False)['Importance'].sum().to_csv(dst/'contributors.csv',index=False)
    lb=core.LATEST/'leaderboard.csv'
    if lb.exists(): shutil.copy2(lb,dst/'leaderboard.csv')
    return run_id,dst

def train_and_register(start_year=2010,force_breadth=False,seed=42,trials=3000,cost=.001,progress=None):
    meta,leaders=core.train_latest(start_year,force_breadth,seed,trials,cost,progress)
    run_id,path=register_latest()
    return run_id,path,meta,leaders

def list_models():
    rows=[]
    for folder in sorted(REGISTRY.iterdir(),reverse=True):
        p=folder/'metadata.json'
        if not p.exists(): continue
        try:
            m=json.loads(p.read_text()); a=m.get('anchor',{})
            rows.append({'run_id':folder.name,'model':m.get('model'),'trained_at_utc':m.get('trained_at_utc'),
                         'data_through':m.get('data_through'),'anchor_date':a.get('anchor_date'),
                         'anchor_state':a.get('state'),'CAGR':m.get('metrics',{}).get('CAGR'),
                         'MaxDD':m.get('metrics',{}).get('MaxDD')})
        except Exception: pass
    return pd.DataFrame(rows)

def load_bundle(run_id):
    folder=REGISTRY/run_id
    meta=json.loads((folder/'metadata.json').read_text())
    models={t:joblib.load(folder/f'{t}.joblib') for t in TARGETS}
    return folder,meta,models

def scan_model(run_id):
    """Inference only. Replays every available trading date after the immutable anchor."""
    folder,meta,models=load_bundle(run_id)
    m=core.market_data(); yc=core.yield_curve(); b=core.sp_breadth(False)
    X,_=core.features(m,b,yc); X=X.dropna(subset=meta['features'])
    anchor=pd.Timestamp(meta['anchor']['anchor_date'])
    missing=X.loc[X.index>anchor,meta['features']]
    if missing.empty:
        hist=pd.DataFrame(columns=['Date','PreviousState','Target','Action','Crash','Recovery','Leverage','Pending','ConfirmationCount'])
        ctx={k:meta['anchor'].get(k) for k in ['state','pending','count']}
        market_date=str(anchor.date()); probabilities={t:None for t in TARGETS}; previous=ctx['state']
    else:
        probabilities=pd.DataFrame({t:models[t].predict_proba(missing)[:,1] for t in TARGETS},index=missing.index)
        initial={k:meta['anchor'].get(k) for k in ['state','pending','count']}
        ctx,hist=replay(probabilities,meta['thresholds'],initial)
        market_date=str(missing.index[-1].date()); probabilities=probabilities.iloc[-1].to_dict()
        previous=hist.iloc[-1]['PreviousState']
    action=('REMAIN '+ctx['state'] if previous==ctx['state'] else 'SWITCH TO '+ctx['state'])
    result={'run_id':run_id,'market_date':market_date,'previous_state':previous,
            'target':ctx['state'],'action':action,**probabilities,
            'replayed_days':len(hist),'anchor_date':meta['anchor']['anchor_date']}
    return result,meta,hist
