import csv, json, os
from datetime import datetime, timezone
from pathlib import Path
from production_engine import list_models, scan_model

ROOT=Path(__file__).resolve().parent
run_id=os.getenv('MODEL_RUN_ID','').strip()
registry=list_models()
if registry.empty:
    raise RuntimeError('No model bundles found under models/registry/')
if not run_id:
    run_id=str(registry.iloc[0]['run_id'])
if run_id not in set(registry['run_id'].astype(str)):
    raise RuntimeError(f'MODEL_RUN_ID {run_id!r} not found')

signal, meta, replay = scan_model(run_id)
signal['generated_at_utc']=datetime.now(timezone.utc).isoformat()
(ROOT/'signal.json').write_text(json.dumps(signal,indent=2),encoding='utf-8')

history_path=ROOT/'signal_history.csv'
fields=['generated_at_utc','date','run_id','model','target','action','crash','recovery','leverage','anchor_date','replayed_days']
existing=[]
if history_path.exists():
    with history_path.open(newline='',encoding='utf-8') as f: existing=list(csv.DictReader(f))
row={k:signal.get(k) for k in fields}
# One row per market date + model run; replace reruns instead of duplicating.
existing=[r for r in existing if not (r.get('date')==str(row['date']) and r.get('run_id')==str(row['run_id']))]
existing.append({k:'' if row[k] is None else row[k] for k in fields})
with history_path.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(existing)
print(json.dumps(signal,indent=2))
