from __future__ import annotations
import json, os, shutil, time, uuid, joblib, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd, requests
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,HistGradientBoostingClassifier
from xgboost import XGBClassifier
warnings.filterwarnings('ignore')
ROOT=Path(__file__).resolve().parent; CACHE=ROOT/'data/cache'; OUT=ROOT/'outputs'; LATEST=ROOT/'models/latest'; LOGS=ROOT/'logs'
for p in [CACHE,OUT,LATEST,LOGS]:p.mkdir(parents=True,exist_ok=True)
MULT={'CASH':0.,'QQQ':1.,'TQQQ':3.}
PRICE_URL='https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet'
MEMBER_URL='https://github.com/Johnbrick123/sp500-data/releases/download/data/membership_intervals.parquet'

def emit(cb,msg,pct=None):
    line=f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"; print(line,flush=True)
    with open(OUT/'training_log.txt','a',encoding='utf-8') as f:f.write(line+'\n')
    if cb: cb(msg,pct)

def flat(x):
    if isinstance(x.columns,pd.MultiIndex):x.columns=x.columns.get_level_values(0)
    if 'Adj Close' not in x:x['Adj Close']=x['Close']
    return x.sort_index()

def market_data(cb=None):
    import yfinance as yf
    out={}
    for i,(t,n) in enumerate([('QQQ','qqq'),('^VIX','vix'),('HYG','hyg'),('IEF','ief')]):
        emit(cb,f'Downloading {t}',.02+i*.02); x=yf.download(t,start='1999-01-01',auto_adjust=False,progress=False,threads=False)
        if x.empty:raise RuntimeError(f'Yahoo returned no data for {t}')
        out[n]=flat(x)
    return out

def fred(sid):
    u=f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}'; x=pd.read_csv(u); x.columns=['Date',sid]; x.Date=pd.to_datetime(x.Date); x[sid]=pd.to_numeric(x[sid],errors='coerce'); return x.set_index('Date')[sid]
def yield_curve(cb=None):
    emit(cb,'Downloading FRED 10Y-2Y yield curve',.11)
    try:return fred('T10Y2Y').rename('yc_10y2y')
    except:return (fred('DGS10')-fred('DGS2')).rename('yc_10y2y')
def download(url,path,force=False):
    if path.exists() and not force:return path
    tmp=path.with_suffix('.part')
    with requests.get(url,stream=True,timeout=300) as r:
        r.raise_for_status()
        with open(tmp,'wb') as f:
            for c in r.iter_content(2**20):
                if c:f.write(c)
    tmp.replace(path); return path

def sp_breadth(force=False,cb=None):
    emit(cb,'Loading S&P point-in-time prices and membership',.14)
    pp=download(PRICE_URL,CACHE/'prices.parquet',force); mp=download(MEMBER_URL,CACHE/'membership_intervals.parquet',force)
    pr=pd.read_parquet(pp); mem=pd.read_parquet(mp); pr.columns=pr.columns.str.lower(); mem.columns=mem.columns.str.lower()
    pick=lambda cols,opts:next((x for x in opts if x in cols),None)
    dc=pick(pr.columns,['date','timestamp']); tc=pick(pr.columns,['ticker','symbol']); cc=pick(pr.columns,['adj_close','adjusted_close','close'])
    mt=pick(mem.columns,['ticker','symbol']); sc=pick(mem.columns,['start_date','start','from','date_added','effective_from']); ec=pick(mem.columns,['end_date','end','to','date_removed','effective_to'])
    if None in [dc,tc,cc,mt,sc,ec]:raise ValueError(f'Unexpected parquet schema. prices={list(pr.columns)} membership={list(mem.columns)}')
    pr=pr[[dc,tc,cc]].set_axis(['date','ticker','close'],axis=1); pr.date=pd.to_datetime(pr.date); pr.close=pd.to_numeric(pr.close,errors='coerce')
    mem=mem[[mt,sc,ec]].set_axis(['ticker','start','end'],axis=1); mem.start=pd.to_datetime(mem.start); mem.end=pd.to_datetime(mem.end,errors='coerce').fillna(pd.Timestamp('2099-12-31'))
    x=pr.merge(mem,on='ticker'); x=x[(x.date>=x.start)&(x.date<=x.end)].sort_values(['ticker','date']); g=x.groupby('ticker',group_keys=False)
    x['ma50']=g.close.transform(lambda s:s.rolling(50).mean()); x['ma200']=g.close.transform(lambda s:s.rolling(200).mean()); x['r1']=g.close.pct_change(); x['hi252']=g.close.transform(lambda s:s.rolling(252,min_periods=200).max()); x['lo252']=g.close.transform(lambda s:s.rolling(252,min_periods=200).min())
    for c,v in {'a50':x.close>x.ma50,'a200':x.close>x.ma200,'adv':x.r1>0,'dec':x.r1<0,'nh':x.close>=x.hi252,'nl':x.close<=x.lo252}.items():x[c]=v.astype(float)
    b=x.groupby('date').agg(sp_breadth_50=('a50','mean'),sp_breadth_200=('a200','mean'),adv=('adv','mean'),dec=('dec','mean'),nh=('nh','mean'),nl=('nl','mean'),sp_member_count=('ticker','nunique')); b['sp_ad_net']=b.adv-b.dec;b['sp_hilo_net']=b.nh-b.nl;b.to_parquet(CACHE/'sp500_breadth.parquet'); return b

def rsi(s,n):
    d=s.diff();rs=d.clip(lower=0).ewm(alpha=1/n,adjust=False).mean()/(-d.clip(upper=0)).ewm(alpha=1/n,adjust=False).mean();return 100-100/(1+rs)
def features(m,b,yc):
    d=m['qqq'];p=d['Adj Close'];r=p.pct_change();X=pd.DataFrame(index=d.index)
    for n in [1,3,5,10,20,40,60,100,120,252]:X[f'ret_{n}']=p.pct_change(n)
    for n in [20,50,100,150,200,250]:ma=p.rolling(n).mean();X[f'dist_ma_{n}']=p/ma-1;X[f'ma_slope_{n}_10']=ma.pct_change(10)
    for n in [10,20,40,60,100]:X[f'vol_{n}']=r.rolling(n).std()*np.sqrt(252);X[f'variation_{n}']=r.abs().rolling(n).sum()
    for n in [20,60,120,200,252]:X[f'dd_{n}']=p/p.rolling(n).max()-1;X[f'from_low_{n}']=p/p.rolling(n).min()-1
    for n in [5,10,14,21]:X[f'rsi_{n}']=rsi(p,n)
    X['accel_10_60']=X.ret_10-X.ret_60;X['range_pct']=(d.High-d.Low)/d.Close;X['gap_pct']=d.Open/d.Close.shift()-1
    idx=X.index;v=m['vix']['Adj Close'].reindex(idx).ffill();cr=m['hyg']['Adj Close'].reindex(idx).ffill()/m['ief']['Adj Close'].reindex(idx).ffill();X['vix_level']=v
    for n in [5,20,50,100]:X[f'vix_ret_{n}']=v.pct_change(n);X[f'vix_ratio_ma{n}']=v/v.rolling(n).mean();X[f'credit_ret_{n}']=cr.pct_change(n);X[f'credit_dist_ma{n}']=cr/cr.rolling(n).mean()-1
    X['credit_ratio']=cr;curve=yc.reindex(idx).ffill();X['yc_10y2y']=curve;X['yc_inverted']=(curve<0).astype(int);X['yc_change_20']=curve.diff(20);X['yc_days_inverted_252']=(curve<0).rolling(252,min_periods=20).sum()
    B=b.reindex(idx).ffill()
    for c in ['sp_breadth_50','sp_breadth_200','sp_ad_net','sp_hilo_net','sp_member_count']:X[c]=B[c]
    X['sp_breadth50_change20']=X.sp_breadth_50.diff(20);X['sp_breadth200_change20']=X.sp_breadth_200.diff(20);X['sp_breadth_divergence']=X.sp_breadth_50-X.sp_breadth_200
    return X.replace([np.inf,-np.inf],np.nan),r

def labels(p,r,h=60):
    a=p.to_numpy();mn=np.full(len(a),np.nan);mx=mn.copy()
    for i in range(len(a)-h):mn[i]=np.min(a[i+1:i+h+1]);mx[i]=np.max(a[i+1:i+h+1])
    f3=np.full(len(a),np.nan)
    for i in range(len(a)-40):f3[i]=np.prod(1+3*r.iloc[i+1:i+41])-1
    return pd.DataFrame({'crash':mn/p.to_numpy()-1<=-.2,'recovery':mx/p.to_numpy()-1>=.3,'leverage':f3>0},index=p.index).where(pd.DataFrame({'crash':~np.isnan(mn),'recovery':~np.isnan(mx),'leverage':~np.isnan(f3)},index=p.index))
def model(n,seed):
    if n=='XGBoost':return XGBClassifier(n_estimators=500,max_depth=5,learning_rate=.03,subsample=.8,colsample_bytree=.8,eval_metric='logloss',n_jobs=-1,random_state=seed)
    if n=='ExtraTrees':return ExtraTreesClassifier(n_estimators=700,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',n_jobs=-1,random_state=seed)
    if n=='RandomForest':return RandomForestClassifier(n_estimators=700,min_samples_leaf=4,max_features='sqrt',class_weight='balanced_subsample',n_jobs=-1,random_state=seed)
    return HistGradientBoostingClassifier(max_iter=500,learning_rate=.04,max_leaf_nodes=31,l2_regularization=1,random_state=seed)
def wf(z,feats,name,start,seed,cb=None,basepct=0):
    out=[];years=list(range(start,z.index.max().year+1))
    for j,yr in enumerate(years):
        tr=z[(z.index.year<yr)&(z.index.year>=2000)];te=z[z.index.year==yr]
        if len(tr)<750 or te.empty:continue
        o=pd.DataFrame(index=te.index)
        for target in ['crash','recovery','leverage']:
            q=tr.dropna(subset=[target]);md=model(name,seed);md.fit(q[feats],q[target].astype(int));o[target]=md.predict_proba(te[feats])[:,1]
        out.append(o);emit(cb,f'{name}: completed walk-forward year {yr}',basepct+.12*j/max(1,len(years)))
    return pd.concat(out).sort_index() if out else pd.DataFrame()
def allocate(prob,th,initial='TQQQ'):
    state=initial;pending=None;count=0;out=[]
    for _,z in prob.iterrows():
        want='CASH' if z.crash>=th['crash_exit'] else ('TQQQ' if z.recovery>=th['recovery_enter'] or z.leverage>=th['leverage_enter'] else state)
        if want!=state:
            pending,count=(want,count+1) if pending==want else (want,1)
            if count>=th['confirm_days']:state=want;pending=None;count=0
        else:pending=None;count=0
        out.append(state)
    return pd.Series(out,index=prob.index,name='Signal')
def bt(sig,r,cost=.001):
    pos=sig.shift(1).fillna('CASH').map(MULT);rr=pos*r.reindex(sig.index).fillna(0)-pos.ne(pos.shift()).astype(float)*cost;eq=(1+rr).cumprod();yrs=(eq.index[-1]-eq.index[0]).days/365.2425;dd=eq/eq.cummax()-1
    met={'CAGR':eq.iloc[-1]**(1/yrs)-1,'MaxDD':dd.min(),'Sharpe':rr.mean()/rr.std()*np.sqrt(252),'Sortino':rr.mean()/rr[rr<0].std()*np.sqrt(252),'EndingValue':eq.iloc[-1],'Trades':int(pos.ne(pos.shift()).sum())};return met,pd.DataFrame({'Signal':sig,'AppliedPosition':pos,'StrategyReturn':rr,'Equity':eq,'Drawdown':dd})
def bh(name,mult,r,idx):return bt(pd.Series(name,index=idx),r,0)[0]
def train_latest(start_year=2010,force_breadth=False,seed=42,trials=3000,cost=.001,progress=None):
    (OUT/'training_log.txt').write_text('');emit(progress,'Starting V4.1 training',0)
    m=market_data(progress);yc=yield_curve(progress);b=sp_breadth(force_breadth,progress);emit(progress,'Engineering QQQ, VIX, credit, curve and breadth features',.18);X,r=features(m,b,yc);Y=labels(m['qqq']['Adj Close'],r);z=X.join(Y).dropna(subset=list(X.columns));feats=list(X.columns)
    leaders=[];alltr=[];store={};names=['XGBoost','ExtraTrees','RandomForest','HistGradientBoosting']
    rng=np.random.default_rng(seed)
    for mi,name in enumerate(names):
        emit(progress,f'Training {name} walk-forward models',.22+mi*.16);prob=wf(z,feats,name,start_year,seed,progress,.22+mi*.16)
        if prob.empty:continue
        best=None
        for i in range(trials):
            th={'crash_exit':float(rng.uniform(.30,.85)),'recovery_enter':float(rng.uniform(.35,.95)),'leverage_enter':float(rng.uniform(.40,.95)),'confirm_days':int(rng.integers(1,4))};met,curve=bt(allocate(prob,th),r,cost);row={'Model':name,'Trial':i+1,**th,**met};alltr.append(row)
            if best is None or met['EndingValue']>best['metrics']['EndingValue']:best={'thresholds':th,'metrics':met,'curve':curve,'prob':prob}
            if i%max(1,trials//20)==0:emit(progress,f'{name}: threshold {i:,}/{trials:,}',.34+mi*.16+.04*i/max(1,trials))
        leaders.append({'Model':name,**best['metrics'],**best['thresholds']});store[name]=best;emit(progress,f"{name} complete: CAGR {best['metrics']['CAGR']:.2%}",.38+mi*.16)
    summary=pd.DataFrame(leaders).sort_values('EndingValue',ascending=False);champ=summary.iloc[0];best=store[champ.Model];sig=best['curve'].Signal
    emit(progress,f'Selected {champ.Model}; exporting research pack',.89)
    tmp=ROOT/'models'/('_tmp_'+uuid.uuid4().hex[:8]);tmp.mkdir(parents=True);full=z.dropna(subset=['crash','recovery','leverage']);imps=[]
    for target in ['crash','recovery','leverage']:
        md=model(champ.Model,seed);md.fit(full[feats],full[target].astype(int));joblib.dump(md,tmp/f'{target}.joblib')
        if hasattr(md,'feature_importances_'):
            imps.extend({'Target':target,'Feature':f,'Importance':v} for f,v in zip(feats,md.feature_importances_))
    meta={'trained_at_utc':datetime.now(timezone.utc).isoformat(),'data_through':str(m['qqq'].index.max().date()),'start_year':start_year,'model':champ.Model,'features':feats,'thresholds':{k:(int(champ[k]) if k=='confirm_days' else float(champ[k])) for k in ['crash_exit','recovery_enter','leverage_enter','confirm_days']},'metrics':{k:float(champ[k]) for k in ['CAGR','MaxDD','Sharpe','Sortino','EndingValue','Trades']}}
    (tmp/'metadata.json').write_text(json.dumps(meta,indent=2));summary.to_csv(tmp/'leaderboard.csv',index=False)
    if LATEST.exists():shutil.rmtree(LATEST)
    shutil.move(str(tmp),str(LATEST))
    summary.to_csv(OUT/'results_summary.csv',index=False);pd.DataFrame(alltr).sort_values('EndingValue',ascending=False).head(100).to_csv(OUT/'top_100_thresholds.csv',index=False);best['curve'].to_csv(OUT/'equity_curve.csv',index_label='Date');best['prob'].to_csv(OUT/'probability_stream.csv',index_label='Date')
    trades=best['curve'][best['curve'].Signal.ne(best['curve'].Signal.shift())].reset_index().rename(columns={'index':'Date'});trades.to_csv(OUT/'trades.csv',index=False);best['curve'].Signal.value_counts(normalize=True).rename_axis('Asset').reset_index(name='Exposure').to_csv(OUT/'exposure.csv',index=False)
    if imps:pd.DataFrame(imps).sort_values(['Target','Importance'],ascending=[True,False]).to_csv(OUT/'feature_importance.csv',index=False)
    idx=best['curve'].index;bench=[{'Strategy':'Winner_V4',**best['metrics']},{'Strategy':'BuyHold_QQQ',**bh('QQQ',1,r,idx)},{'Strategy':'BuyHold_Synthetic_TQQQ',**bh('TQQQ',3,r,idx)}];pd.DataFrame(bench).to_csv(OUT/'benchmark_comparison.csv',index=False)
    emit(progress,'Training and all exports completed',1.0);return meta,summary

def scan_latest(current='TQQQ'):
    meta=json.loads((LATEST/'metadata.json').read_text());m=market_data();yc=yield_curve();b=sp_breadth(False);X,r=features(m,b,yc);one=X.dropna().iloc[[-1]][meta['features']];p={t:float(joblib.load(LATEST/f'{t}.joblib').predict_proba(one)[:,1][0]) for t in ['crash','recovery','leverage']};signal=allocate(pd.DataFrame([p],index=one.index),meta['thresholds'],current).iloc[0];return {'market_date':str(one.index[0].date()),'signal':signal,**p},meta
