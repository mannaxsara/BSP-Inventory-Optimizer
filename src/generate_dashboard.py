# =============================================================
#  BSP INVENTORY RAW MATERIAL OPTIMIZER
#  Bhilai Steel Plant (BSP) · SAIL · JUIT Internship 2026
#  generate_dashboard.py — Run this in VSCode terminal
# =============================================================
#
#  STEP 1 (run once):
#    pip install pandas openpyxl prophet scikit-learn numpy
#
#  STEP 2 (every time you want to update):
#    python generate_dashboard.py              # auto mode
#    python generate_dashboard.py --scratch    # retrain from scratch
#    python generate_dashboard.py --continue   # incremental update
#
#  OUTPUT:
#    BSP_Inventory_Dashboard.html  → open in Chrome/Edge
#    models/                       → saved Prophet models (do not delete)
#    models/training_log.json      → tracks training history
# =============================================================

import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
from sklearn.metrics import mean_absolute_error, mean_squared_error
import json, warnings, os, sys
from datetime import datetime

warnings.filterwarnings("ignore")

# ── CONFIGURATION — edit only if your filenames differ ────────
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
EXCEL_FILE    = os.path.join(SCRIPT_DIR, "..", "data", "raw", "BSP_Inventory_Data.xlsx")
OUTPUT_FILE   = os.path.join(SCRIPT_DIR, "..", "BSP_Inventory_Dashboard.html")
MODELS_DIR    = os.path.join(SCRIPT_DIR, "models")
LOG_FILE      = os.path.join(MODELS_DIR, "training_log.json")
CORE_MATS     = ['Iron Ore', 'Coal', 'Coke', 'Limestone', 'Dolomite']
FORECAST_DAYS = 30
TRAIN_SPLIT   = 0.8   # 80% train, 20% test
# ──────────────────────────────────────────────────────────────

def log(msg):
    print(f"  ➜  {msg}")

# ══════════════════════════════════════════════════════════════
#  STEP 1 — PARSE COMMAND LINE MODE
# ══════════════════════════════════════════════════════════════

args = sys.argv[1:]
if '--scratch' in args:
    MODE = 'scratch'
elif '--continue' in args:
    MODE = 'continue'
else:
    MODE = 'auto'

print("\n" + "="*60)
print("  BSP INVENTORY OPTIMIZER — Dashboard Generator")
print(f"  Mode requested: {MODE.upper()}")
print("="*60)

# ══════════════════════════════════════════════════════════════
#  STEP 2 — LOAD EXCEL DATA
# ══════════════════════════════════════════════════════════════

if not os.path.exists(EXCEL_FILE):
    print(f"\n❌  ERROR: '{EXCEL_FILE}' not found.")
    print(f"    Place your Excel file in the same folder as this script.")
    sys.exit(1)

log(f"Loading {EXCEL_FILE} ...")
df = pd.read_excel(EXCEL_FILE)
df['Date'] = pd.to_datetime(df['Date'])

log(f"Loaded {len(df):,} rows")
log(f"Date range : {df['Date'].min().date()} → {df['Date'].max().date()}")
log(f"Materials  : {df['Material_Name'].nunique()} unique")
log(f"Departments: {df['Department'].nunique()} unique")

# ══════════════════════════════════════════════════════════════
#  STEP 3 — SET UP MODELS DIRECTORY & TRAINING LOG
# ══════════════════════════════════════════════════════════════

os.makedirs(MODELS_DIR, exist_ok=True)

# If scratch mode → wipe all saved models
if MODE == 'scratch':
    log("Scratch mode: deleting all saved models ...")
    for fname in os.listdir(MODELS_DIR):
        os.remove(os.path.join(MODELS_DIR, fname))
    log("Saved models cleared.")

# Load training log (tracks last-trained date per material)
train_log = {}
if os.path.exists(LOG_FILE):
    with open(LOG_FILE) as f:
        train_log = json.load(f)

# Resolve 'auto' mode: use incremental if models exist, else scratch
if MODE == 'auto':
    has_models = any(
        os.path.exists(os.path.join(MODELS_DIR, f"{m.replace(' ', '_')}.json"))
        for m in CORE_MATS
    )
    actual_mode = 'continue' if has_models else 'scratch'
    log(f"Auto → resolved to: {actual_mode.upper()}")
else:
    actual_mode = MODE

# ══════════════════════════════════════════════════════════════
#  STEP 4 — TRAIN PROPHET MODEL PER MATERIAL
# ══════════════════════════════════════════════════════════════

print(f"\n  Training Prophet models ({actual_mode.upper()} mode) ...")
results = {}

for mat in CORE_MATS:

    # ── 4a. Filter & aggregate to daily ───────────────────────
    sub = df[df['Material_Name'] == mat].copy()
    if sub.empty:
        log(f"⚠️  '{mat}' not found in file — skipping")
        continue

    # Multiple transactions per day → aggregate to one row per day
    daily = sub.groupby('Date').agg(
        Issued_Qty     = ('Issued_Qty',    'sum'),    # total issued that day
        Closing_Stock  = ('Closing_Stock', 'mean'),   # average closing stock
        Received_Qty   = ('Received_Qty',  'sum'),    # total received
        Reorder_Level  = ('Reorder_Level', 'mean'),   # reorder threshold
        Lead_Time_Days = ('Lead_Time_Days','mean'),   # supplier lead time
    ).reset_index().sort_values('Date')

    # ── 4b. Prophet requires columns named 'ds' and 'y' ───────
    prophet_df = daily[['Date', 'Closing_Stock']].rename(
        columns={'Date': 'ds', 'Closing_Stock': 'y'}
    )

    model_path        = os.path.join(MODELS_DIR, f"{mat.replace(' ', '_')}.json")
    last_trained_date = train_log.get(mat, {}).get('last_date', None)

    # ── 4c. Decide: warm-start incremental or full retrain ────
    if actual_mode == 'continue' and os.path.exists(model_path) and last_trained_date:

        new_rows = prophet_df[prophet_df['ds'] > pd.to_datetime(last_trained_date)]

        if len(new_rows) == 0:
            # No new data → just reload saved model for forecasting
            log(f"⏭  {mat:<14} | No new rows since {last_trained_date} — skipping refit")
            with open(model_path) as f:
                m = model_from_json(f.read())
        else:
            log(f"🔄  {mat:<14} | +{len(new_rows)} new rows since {last_trained_date}")

            # Load old model parameters as a warm starting point
            with open(model_path) as f:
                saved_model = model_from_json(f.read())

            # Retrain on FULL data but starting from old params (faster, smarter)
            m = Prophet(
                daily_seasonality       = False,
                weekly_seasonality      = True,    # Mon–Sun production patterns
                yearly_seasonality      = True,    # seasonal demand cycles
                changepoint_prior_scale = 0.05,    # trend flexibility (0=rigid, 1=flexible)
                warm_start              = True,    # KEY: reuse old model params
            )
            m.fit(prophet_df, init=saved_model.params)  # warm start

    else:
        # Full retrain from scratch on all available data
        log(f"🔁  {mat:<14} | Training from scratch on {len(prophet_df)} days ...")
        m = Prophet(
            daily_seasonality       = False,
            weekly_seasonality      = True,
            yearly_seasonality      = True,
            changepoint_prior_scale = 0.05,
        )
        m.fit(prophet_df)

    # ── 4d. Save trained model to disk ────────────────────────
    with open(model_path, 'w') as f:
        f.write(model_to_json(m))

    # Update training log
    train_log[mat] = {
        'last_date'       : str(prophet_df['ds'].max().date()),
        'total_rows'      : len(prophet_df),
        'last_trained_on' : datetime.now().strftime("%Y-%m-%d %H:%M"),
        'mode'            : actual_mode,
    }

    # ── 4e. Generate 30-day forecast ──────────────────────────
    # make_future_dataframe creates dates beyond the training data
    future   = m.make_future_dataframe(periods=FORECAST_DAYS)
    forecast = m.predict(future)
    # forecast columns: ds, yhat (prediction), yhat_lower, yhat_upper (80% CI)

    # ── 4f. Evaluate accuracy on held-out test set ────────────
    split   = int(len(prophet_df) * TRAIN_SPLIT)
    test    = prophet_df.iloc[split:]                          # last 20% of data
    test_fc = forecast[forecast['ds'].isin(test['ds'])]       # matching forecast rows
    if len(test_fc) > 0:
        mae  = mean_absolute_error(
            test['y'].values[:len(test_fc)],
            test_fc['yhat'].values
        )
        rmse = np.sqrt(mean_squared_error(
            test['y'].values[:len(test_fc)],
            test_fc['yhat'].values
        ))
    else:
        mae, rmse = 0.0, 0.0

    # ── 4g. Moving averages (used as baseline on chart) ───────
    daily['MA7']  = daily['Closing_Stock'].rolling(7).mean()   # 7-day smoothing
    daily['MA14'] = daily['Closing_Stock'].rolling(14).mean()  # 14-day smoothing

    # ── 4h. Compute key metrics ───────────────────────────────
    reorder_point   = float(daily['Reorder_Level'].mean())
    avg_lead_time   = float(daily['Lead_Time_Days'].mean())
    avg_daily_issue = float(daily['Issued_Qty'].mean())
    current_stock   = float(daily['Closing_Stock'].iloc[-1])
    low_stock_days  = int((daily['Closing_Stock'] < reorder_point).sum())
    days_of_stock   = round(current_stock / avg_daily_issue, 1) if avg_daily_issue > 0 else 0

    status = (
        "CRITICAL" if current_stock < reorder_point else
        "WARNING"  if current_stock < reorder_point * 1.3 else
        "OK"
    )

    # ── 4i. Find predicted reorder date ───────────────────────
    # Walk the future forecast day-by-day, find first day stock < reorder level
    future_only        = forecast[forecast['ds'] > prophet_df['ds'].max()]
    reorder_alert_date = None
    reorder_alert_days = None
    for row in future_only.itertuples():
        if row.yhat <= reorder_point:
            reorder_alert_date = str(row.ds.date())
            reorder_alert_days = (row.ds - prophet_df['ds'].max()).days
            break

    # ── 4j. Pack all results for the dashboard ────────────────
    results[mat] = {
        # Current state
        "current_stock"      : round(current_stock, 1),
        "reorder_point"      : round(reorder_point, 0),
        "avg_daily_issue"    : round(avg_daily_issue, 1),
        "avg_lead_time"      : round(avg_lead_time, 1),
        "days_of_stock"      : days_of_stock,
        "low_stock_days"     : low_stock_days,
        "total_days"         : len(daily),
        # Model accuracy
        "mae"                : round(mae, 1),
        "rmse"               : round(rmse, 1),
        # Stock status
        "status"             : status,
        # Predicted reorder
        "reorder_alert_date" : reorder_alert_date,
        "reorder_alert_days" : reorder_alert_days,
        # Training metadata
        "last_trained_on"    : train_log[mat]['last_trained_on'],
        "training_mode"      : actual_mode,
        # Chart data: last 60 days of actual history
        "history" : [
            {
                "date"    : str(r.Date.date()),
                "stock"   : round(r.Closing_Stock, 1),
                "issued"  : round(r.Issued_Qty, 1),
                "received": round(r.Received_Qty, 1),
            }
            for r in daily.tail(60).itertuples()
        ],
        # Chart data: moving averages (last 60 days)
        "ma7"  : [
            {"date": str(r.Date.date()), "val": round(r.MA7, 1)}
            for r in daily.dropna(subset=['MA7']).tail(60).itertuples()
        ],
        "ma14" : [
            {"date": str(r.Date.date()), "val": round(r.MA14, 1)}
            for r in daily.dropna(subset=['MA14']).tail(60).itertuples()
        ],
        # Chart data: 30-day forecast with confidence interval
        "forecast" : [
            {
                "date" : str(r.ds.date()),
                "yhat" : round(r.yhat, 1),        # predicted value
                "lower": round(r.yhat_lower, 1),  # lower bound (80% CI)
                "upper": round(r.yhat_upper, 1),  # upper bound (80% CI)
            }
            for r in forecast.tail(FORECAST_DAYS).itertuples()
        ],
    }

    icon = "✅" if status == "OK" else ("⚠️" if status == "WARNING" else "🚨")
    alert = f"reorder in {reorder_alert_days}d ({reorder_alert_date})" if reorder_alert_date else "safe >30d"
    log(f"{icon}  {mat:<14} | Stock: {current_stock:>8,.0f} T | MAE: {mae:>7,.0f} T | {status} | {alert}")

# Save updated training log to disk
with open(LOG_FILE, 'w') as f:
    json.dump(train_log, f, indent=2)

# ══════════════════════════════════════════════════════════════
#  STEP 5 — COMPUTE MONTHLY & DEPARTMENT ANALYTICS
# ══════════════════════════════════════════════════════════════

log("Computing monthly consumption trends ...")
monthly_data = {}
for mat in CORE_MATS:
    if mat not in results:
        continue
    sub = df[df['Material_Name'] == mat].copy()
    sub['Month'] = sub['Date'].dt.to_period('M').astype(str)
    agg = sub.groupby('Month')['Issued_Qty'].sum().reset_index()
    monthly_data[mat] = [
        {"month": r.Month[-5:], "issued": round(r.Issued_Qty, 1)}
        for r in agg.itertuples()
    ]
results['monthly'] = monthly_data

log("Computing department breakdown ...")
dept_data = {}
for mat in CORE_MATS:
    if mat not in results:
        continue
    sub = df[df['Material_Name'] == mat]
    agg = sub.groupby('Department')['Issued_Qty'].sum().reset_index()
    dept_data[mat] = {r.Department: round(r.Issued_Qty, 1) for r in agg.itertuples()}
results['dept'] = dept_data

# Metadata block
results['meta'] = {
    "project"         : "Inventory Raw Material Optimizer",
    "plant"           : "Bhilai Steel Plant (BSP), SAIL",
    "generated_on"    : datetime.now().strftime("%d %b %Y, %H:%M"),
    "training_mode"   : actual_mode,
    "total_records"   : len(df),
    "total_materials" : df['Material_Name'].nunique(),
    "date_range"      : f"{df['Date'].min().date()} to {df['Date'].max().date()}",
    "departments"     : df['Department'].unique().tolist(),
    "suppliers"       : df['Supplier'].unique().tolist(),
    "source_file"     : EXCEL_FILE,
}

# Serialize all results to JSON — this gets embedded inside the HTML
MATS       = [m for m in CORE_MATS if m in results and m not in ('monthly', 'dept', 'meta')]
MAT_COLORS = {
    'Iron Ore' : '#60a5fa',
    'Coal'     : '#a78bfa',
    'Coke'     : '#fb923c',
    'Limestone': '#34d399',
    'Dolomite' : '#f472b6',
}
MAT_ICONS  = {
    'Iron Ore' : '⛏',
    'Coal'     : '🔥',
    'Coke'     : '🧱',
    'Limestone': '🪨',
    'Dolomite' : '💎',
}
DATA       = results
data_json  = json.dumps(results)

mode_label = '🔄 INCREMENTAL UPDATE' if actual_mode == 'continue' else '🔁 RETRAINED FROM SCRATCH'
mode_color = '#10b981' if actual_mode == 'continue' else '#f59e0b'

# ══════════════════════════════════════════════════════════════
#  STEP 6 — BUILD HTML DASHBOARD
# ══════════════════════════════════════════════════════════════

log("Building dashboard HTML ...")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>BSP Inventory Raw Material Optimizer</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@300;400;600;700;800;900&family=JetBrains+Mono:wght@400;600;700&family=Barlow:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{{--bg:#080c10;--panel:#0f1520;--border:#1a2535;--border2:#253347;--accent:#f97316;--a2:#3b82f6;--a3:#10b981;--warn:#f59e0b;--danger:#ef4444;--text:#e2e8f0;--muted:#5a7192;--muted2:#8aa0b8;--iron:#60a5fa;--coal:#a78bfa;--coke:#fb923c;--lime:#34d399;--dolo:#f472b6}}
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--text);font-family:'Barlow',sans-serif;font-size:14px;min-height:100vh}}
.header{{background:linear-gradient(135deg,#0d1826,#080c10);border-bottom:1px solid var(--border);padding:18px 32px;display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:100;box-shadow:0 4px 24px rgba(0,0,0,.4)}}
.hlogo{{width:46px;height:46px;border-radius:10px;background:linear-gradient(135deg,#b45309,#dc2626);display:flex;align-items:center;justify-content:center;font-size:22px;box-shadow:0 0 20px rgba(220,38,38,.3);flex-shrink:0}}
.htitle{{font-family:'Barlow Condensed',sans-serif;font-size:21px;font-weight:900;color:#fff;line-height:1.1}}
.hsub{{color:var(--muted2);font-size:11px;margin-top:3px;font-family:'JetBrains Mono',monospace}}
.badge{{border-radius:4px;padding:3px 10px;font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:.5px}}
.b-o{{background:rgba(249,115,22,.1);border:1px solid rgba(249,115,22,.25);color:var(--accent)}}
.b-g{{background:rgba(16,185,129,.08);border:1px solid rgba(16,185,129,.2);color:var(--a3)}}
.b-b{{background:rgba(59,130,246,.08);border:1px solid rgba(59,130,246,.2);color:var(--a2)}}
.b-m{{border-radius:4px;padding:3px 10px;font-family:'JetBrains Mono',monospace;font-size:10px;border:1px solid;color:{mode_color};border-color:{mode_color}40;background:{mode_color}10}}
.live-dot{{width:8px;height:8px;border-radius:50%;background:var(--a3);box-shadow:0 0 10px var(--a3);animation:blink 2s infinite}}
@keyframes blink{{0%,100%{{opacity:1}}50%{{opacity:.3}}}}
.nav{{background:var(--panel);border-bottom:1px solid var(--border);padding:0 32px;display:flex;overflow-x:auto;scrollbar-width:none}}
.nav::-webkit-scrollbar{{display:none}}
.ntab{{padding:13px 20px;cursor:pointer;font-family:'Barlow Condensed',sans-serif;font-size:12px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:var(--muted);border-bottom:2px solid transparent;transition:all .2s;white-space:nowrap}}
.ntab:hover{{color:var(--text)}}.ntab.on{{color:var(--accent);border-bottom-color:var(--accent)}}
.content{{padding:26px 32px;max-width:1600px;margin:0 auto}}
.page{{display:none}}.page.on{{display:block}}
.g5{{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-bottom:20px}}
.g4{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:20px}}
.g3{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:20px}}
.g2{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:20px}}
.card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px;position:relative;overflow:hidden}}
.card::after{{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:var(--cl,var(--border))}}
.ci{{--cl:var(--iron)}}.cc{{--cl:var(--coal)}}.ck{{--cl:var(--coke)}}.clm{{--cl:var(--lime)}}.cdo{{--cl:var(--dolo)}}.ca{{--cl:var(--accent)}}
.clbl{{font-family:'JetBrains Mono',monospace;font-size:9px;text-transform:uppercase;letter-spacing:1.5px;color:var(--muted);margin-bottom:6px}}
.cval{{font-family:'Barlow Condensed',sans-serif;font-size:32px;font-weight:800;line-height:1;color:#fff}}
.cu{{font-size:13px;color:var(--muted);margin-left:3px}}
.csub{{font-size:11px;color:var(--muted2);margin-top:4px}}
.chip{{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:20px;font-family:'JetBrains Mono',monospace;font-size:9px;font-weight:700;text-transform:uppercase}}
.chok{{background:rgba(16,185,129,.1);color:var(--a3);border:1px solid rgba(16,185,129,.2)}}
.chwn{{background:rgba(245,158,11,.1);color:var(--warn);border:1px solid rgba(245,158,11,.2)}}
.chcr{{background:rgba(239,68,68,.1);color:var(--danger);border:1px solid rgba(239,68,68,.2)}}
.chdt{{width:5px;height:5px;border-radius:50%;background:currentColor}}
.mcard{{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:20px;cursor:pointer;transition:transform .15s}}
.mcard:hover{{transform:translateY(-2px)}}
.mc-iron{{border-top:3px solid var(--iron)}}.mc-coal{{border-top:3px solid var(--coal)}}.mc-coke{{border-top:3px solid var(--coke)}}.mc-lime{{border-top:3px solid var(--lime)}}.mc-dolo{{border-top:3px solid var(--dolo)}}
.mchead{{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:14px}}
.mcname{{font-family:'Barlow Condensed',sans-serif;font-size:16px;font-weight:800;text-transform:uppercase}}
.mcstock{{font-family:'Barlow Condensed',sans-serif;font-size:38px;font-weight:900;color:#fff;line-height:1}}
.brow{{display:flex;align-items:center;gap:8px;margin:5px 0}}
.blbl{{font-size:10px;color:var(--muted);width:80px;flex-shrink:0}}
.btrk{{flex:1;height:5px;background:var(--border2);border-radius:3px;overflow:hidden}}
.bfil{{height:100%;border-radius:3px}}
.bval{{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--muted2);width:52px;text-align:right}}
.mcfoot{{display:flex;justify-content:space-between;align-items:center;margin-top:12px;padding-top:10px;border-top:1px solid var(--border)}}
.cc2{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px;margin-bottom:18px}}
.chtitle{{font-family:'Barlow Condensed',sans-serif;font-size:13px;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--muted2)}}
canvas{{max-height:240px}}
.stitle{{font-family:'Barlow Condensed',sans-serif;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:2px;color:var(--muted);margin-bottom:12px;padding-bottom:7px;border-bottom:1px solid var(--border)}}
.tw{{overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th{{font-family:'JetBrains Mono',monospace;font-size:9px;text-transform:uppercase;letter-spacing:1px;color:var(--muted);padding:9px 13px;text-align:left;border-bottom:1px solid var(--border)}}
td{{padding:9px 13px;border-bottom:1px solid rgba(26,37,53,.5)}}
tr:hover td{{background:rgba(255,255,255,.015)}}
.tm{{font-family:'JetBrains Mono',monospace;font-size:11px}}
.alrt{{display:flex;align-items:flex-start;gap:13px;padding:14px;border-radius:9px;margin-bottom:10px}}
.alrt-ok{{background:rgba(16,185,129,.06);border:1px solid rgba(16,185,129,.15)}}
.alrt-wn{{background:rgba(245,158,11,.06);border:1px solid rgba(245,158,11,.15)}}
.alrt-cr{{background:rgba(239,68,68,.06);border:1px solid rgba(239,68,68,.15)}}
.mtabs{{display:flex;gap:7px;margin-bottom:18px;flex-wrap:wrap}}
.mtab{{padding:6px 16px;border-radius:5px;cursor:pointer;font-family:'Barlow Condensed',sans-serif;font-size:12px;font-weight:700;text-transform:uppercase;background:var(--border);color:var(--muted);border:1px solid transparent;transition:all .2s}}
.mt-iron.on{{background:rgba(96,165,250,.12);color:var(--iron);border-color:rgba(96,165,250,.25)}}
.mt-coal.on{{background:rgba(167,139,250,.12);color:var(--coal);border-color:rgba(167,139,250,.25)}}
.mt-coke.on{{background:rgba(251,146,60,.12);color:var(--coke);border-color:rgba(251,146,60,.25)}}
.mt-lime.on{{background:rgba(52,211,153,.12);color:var(--lime);border-color:rgba(52,211,153,.25)}}
.mt-dolo.on{{background:rgba(244,114,182,.12);color:var(--dolo);border-color:rgba(244,114,182,.25)}}
.fml{{background:rgba(249,115,22,.04);border:1px solid rgba(249,115,22,.15);border-radius:7px;padding:13px 16px;font-family:'JetBrains Mono',monospace;font-size:11px;line-height:1.9;margin:10px 0}}
.flow{{display:flex;align-items:center;flex-wrap:wrap;margin:14px 0}}
.fbox{{background:rgba(255,255,255,.03);border:1px solid var(--border2);border-radius:7px;padding:12px 14px;text-align:center;min-width:110px}}
.fbox-t{{font-size:9px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:4px}}
.fbox-v{{font-family:'Barlow Condensed',sans-serif;font-size:15px;font-weight:700}}
.farrow{{color:var(--muted);font-size:16px;padding:0 7px}}
.tag{{display:inline-block;padding:5px 12px;border-radius:5px;font-family:'JetBrains Mono',monospace;font-size:11px;margin:4px}}
.pred-urgent{{background:rgba(239,68,68,.03)}}.pred-warn{{background:rgba(245,158,11,.03)}}
.log-row{{display:flex;align-items:center;gap:12px;padding:10px 14px;border-bottom:1px solid rgba(26,37,53,.4)}}
.lb{{padding:2px 8px;border-radius:4px;font-family:'JetBrains Mono',monospace;font-size:9px}}
.lb-s{{background:rgba(245,158,11,.1);color:var(--warn);border:1px solid rgba(245,158,11,.2)}}
.lb-c{{background:rgba(16,185,129,.1);color:var(--a3);border:1px solid rgba(16,185,129,.2)}}
.ubanner{{background:rgba(59,130,246,.05);border:1px solid rgba(59,130,246,.15);border-radius:9px;padding:13px 18px;margin-bottom:20px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}}
.ucmd{{background:rgba(0,0,0,.4);border:1px solid var(--border2);border-radius:5px;padding:6px 13px;font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--a3)}}
@media(max-width:900px){{.g5,.g4{{grid-template-columns:repeat(2,1fr)}}.g3{{grid-template-columns:repeat(2,1fr)}}.g2{{grid-template-columns:1fr}}.content{{padding:14px}}.header{{padding:12px 16px;flex-wrap:wrap;gap:10px}}.nav{{padding:0 14px}}}}
</style>
</head>
<body>

<div class="header">
  <div style="display:flex;align-items:center;gap:14px">
    <div class="hlogo">🏭</div>
    <div>
      <div class="htitle">INVENTORY RAW MATERIAL OPTIMIZER</div>
      <div class="hsub">Bhilai Steel Plant (BSP) · SAIL · JUIT Internship 2026</div>
    </div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
    <span class="badge b-g">BSP · REAL DATA</span>
    <span class="badge b-o">PROPHET ML</span>
    <span class="b-m badge">{mode_label}</span>
    <span class="badge b-b">Generated: {DATA['meta']['generated_on']}</span>
    <div style="display:flex;align-items:center;gap:6px">
      <span class="live-dot"></span>
      <span style="font-size:10px;color:var(--a3);font-family:'JetBrains Mono',monospace">{DATA['meta']['date_range']}</span>
    </div>
  </div>
</div>

<nav class="nav">
  <div class="ntab on"  onclick="go('overview',this)">📊 Overview</div>
  <div class="ntab"     onclick="go('predictions',this)">🎯 Predictions</div>
  <div class="ntab"     onclick="go('forecast',this)">📈 Forecast</div>
  <div class="ntab"     onclick="go('alerts',this)">🔔 Alerts</div>
  <div class="ntab"     onclick="go('trends',this)">📉 Trends</div>
  <div class="ntab"     onclick="go('dept',this)">🏗 Departments</div>
  <div class="ntab"     onclick="go('training',this)">🧠 Training Log</div>
</nav>

<div class="content">

<!-- UPDATE COMMAND BANNER -->
<div class="ubanner">
  <span style="font-size:18px">🔄</span>
  <div style="flex:1">
    <div style="font-weight:600;font-size:13px;color:var(--a2);margin-bottom:3px">To update with new data</div>
    <div style="font-size:11px;color:var(--muted2)">Append new rows to <strong>BSP_Inventory_Data.xlsx</strong>, then run one of these in your VSCode terminal:</div>
  </div>
  <div style="display:flex;flex-direction:column;gap:6px">
    <div><span class="ucmd">python generate_dashboard.py --continue</span> <span style="font-size:10px;color:var(--a3)">← fast, keeps learning</span></div>
    <div><span class="ucmd">python generate_dashboard.py --scratch</span>&nbsp; <span style="font-size:10px;color:var(--warn)">← full retrain</span></div>
  </div>
</div>

<!-- PAGE: OVERVIEW -->
<div class="page on" id="page-overview">
  <div class="g4">
    <div class="card ca"><div class="clbl">Total Transactions</div><div class="cval">{DATA['meta']['total_records']:,}<span class="cu">rows</span></div><div class="csub">{DATA['meta']['date_range']}</div></div>
    <div class="card ca"><div class="clbl">Materials in File</div><div class="cval">{DATA['meta']['total_materials']}<span class="cu">items</span></div><div class="csub">5 core raw materials modelled</div></div>
    <div class="card ca"><div class="clbl">Departments</div><div class="cval">{len(DATA['meta']['departments'])}<span class="cu">depts</span></div><div class="csub">{" · ".join(DATA['meta']['departments'][:3])}</div></div>
    <div class="card ca"><div class="clbl">Training Mode</div><div class="cval" style="font-size:18px;padding-top:6px">{'🔄 Incremental' if actual_mode=='continue' else '🔁 From Scratch'}</div><div class="csub">{DATA['meta']['generated_on']}</div></div>
  </div>
  <div class="stitle">Core Raw Materials — Current Status</div>
  <div class="g5" id="mat-cards"></div>
  <div class="cc2">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:8px">
      <div class="chtitle">Closing Stock — Last 60 Days (All Materials)</div>
      <div id="ov-legend" style="display:flex;gap:10px;flex-wrap:wrap"></div>
    </div>
    <canvas id="ovChart"></canvas>
  </div>
</div>

<!-- PAGE: PREDICTIONS -->
<div class="page" id="page-predictions">
  <div class="stitle">📍 Predicted Reorder Dates — Next 30 Days</div>
  <div class="cc2" style="margin-bottom:20px">
    <table>
      <thead><tr>
        <th>Material</th><th>Current Stock (T)</th><th>Reorder Level (T)</th>
        <th>Predicted Reorder Date</th><th>Days Until Reorder</th>
        <th>Lead Time (days)</th><th>Order By Date</th><th>Status</th>
      </tr></thead>
      <tbody id="pred-tbody"></tbody>
    </table>
  </div>
  <div class="cc2">
    <div style="margin-bottom:12px"><div class="chtitle">Forecasted Stock — All Materials (Next 30 Days)</div></div>
    <canvas id="predChart" style="max-height:280px"></canvas>
  </div>
</div>

<!-- PAGE: FORECAST -->
<div class="page" id="page-forecast">
  <div class="mtabs" id="mat-tabs"></div>
  <div class="g4" id="fc-kpis"></div>
  <div class="cc2">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:6px">
      <div class="chtitle" id="fc-title">Forecast</div>
      <div style="font-size:9px;color:var(--muted)">— Actual &nbsp;·&nbsp; - - Forecast &nbsp;·&nbsp; <span style="color:#ef4444">- - Reorder Point</span> &nbsp;·&nbsp; Shaded = 80% CI</div>
    </div>
    <canvas id="fcChart" style="max-height:260px"></canvas>
  </div>
  <div class="g2">
    <div class="cc2"><div style="margin-bottom:12px"><div class="chtitle">MA-7 &amp; MA-14 Moving Averages</div></div><canvas id="maChart"></canvas></div>
    <div class="cc2"><div style="margin-bottom:12px"><div class="chtitle">Monthly Issued Qty</div></div><canvas id="mnChart"></canvas></div>
  </div>
</div>

<!-- PAGE: ALERTS -->
<div class="page" id="page-alerts">
  <div class="stitle">Reorder Recommendations</div>
  <div id="alert-list"></div>
  <div class="stitle" style="margin-top:20px">Reorder Parameters Table</div>
  <div class="cc2"><div class="tw"><table>
    <thead><tr><th>Material</th><th>Current Stock (T)</th><th>Reorder Level (T)</th><th>Avg Daily Issue (T)</th><th>Lead Time (days)</th><th>Days Left</th><th>Low-Stock Days</th><th>Prophet MAE (T)</th><th>Status</th></tr></thead>
    <tbody id="alrt-tbody"></tbody>
  </table></div></div>
  <div class="stitle" style="margin-top:20px">Reorder Point Formula</div>
  <div class="cc2">
    <div class="fml">
ROP = (Avg Daily Issue × Lead Time) + Safety Stock<br><br>{"<br>".join([f"{m:<12}: ~{DATA[m]['avg_daily_issue']:.0f} T/day × {DATA[m]['avg_lead_time']:.0f} days = ~{DATA[m]['avg_daily_issue']*DATA[m]['avg_lead_time']:.0f} T" for m in MATS])}
    </div>
  </div>
</div>

<!-- PAGE: TRENDS -->
<div class="page" id="page-trends">
  <div class="g2" id="trend-r1"></div>
  <div class="g3" id="trend-r2"></div>
  <div class="cc2"><div style="margin-bottom:12px"><div class="chtitle">All Materials — Normalised Monthly Issue Trend</div></div><canvas id="normChart" style="max-height:190px"></canvas></div>
</div>

<!-- PAGE: DEPARTMENTS -->
<div class="page" id="page-dept">
  <div class="stitle">Total Material Issued by Department</div>
  <div class="g2">
    <div class="cc2"><div style="margin-bottom:12px"><div class="chtitle">Iron Ore &amp; Coal — Dept Share</div></div><canvas id="dc1" style="max-height:260px"></canvas></div>
    <div class="cc2"><div style="margin-bottom:12px"><div class="chtitle">Coke, Limestone &amp; Dolomite — Dept Share</div></div><canvas id="dc2" style="max-height:260px"></canvas></div>
  </div>
  <div class="cc2"><div class="tw"><table>
    <thead><tr><th>Department</th>{"".join(f"<th>{m}</th>" for m in MATS)}<th>Total</th></tr></thead>
    <tbody id="dept-tbody"></tbody>
  </table></div></div>
</div>

<!-- PAGE: TRAINING LOG -->
<div class="page" id="page-training">
  <div class="stitle">Model Training History</div>
  <div class="cc2" style="margin-bottom:20px"><div id="train-log-rows"></div></div>
  <div class="stitle">Training Modes Explained</div>
  <div class="g2">
    <div class="cc2">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:16px;font-weight:700;color:var(--warn);margin-bottom:10px">🔁 Retrain From Scratch</div>
      <div class="fml">python generate_dashboard.py --scratch</div>
      <div style="font-size:12px;color:var(--muted2);line-height:1.8;margin-top:8px">Deletes all saved models. Trains Prophet fresh on every row in Excel. Use when: adding large batches of historical data, or accuracy has drifted.<br><br>⏱ Slower (~30 sec). Most accurate on new patterns.</div>
    </div>
    <div class="cc2">
      <div style="font-family:'Barlow Condensed',sans-serif;font-size:16px;font-weight:700;color:var(--a3);margin-bottom:10px">🔄 Continue Training (Incremental)</div>
      <div class="fml">python generate_dashboard.py --continue</div>
      <div style="font-size:12px;color:var(--muted2);line-height:1.8;margin-top:8px">Loads existing saved model. Uses <strong>warm_start</strong> — Prophet reuses previous parameters, then adjusts for new rows only. Use when: adding weekly/monthly updates.<br><br>⚡ Faster. Retains existing knowledge.</div>
    </div>
  </div>
  <div class="cc2">
    <div class="stitle">Tech Stack</div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px">
      {"".join(f'<span class="tag" style="background:rgba(96,165,250,.1);color:var(--iron);border:1px solid rgba(96,165,250,.2)">{t}</span>' for t in ['Python 3.x','Prophet (Meta/Facebook)','Pandas + NumPy','scikit-learn (MAE/RMSE)','openpyxl','Chart.js 4.4','HTML/CSS/JS'])}
    </div>
    <table style="font-size:12px">
      <tr><th>Source File</th><td>{DATA['meta']['source_file']}</td></tr>
      <tr><th>Records</th><td>{DATA['meta']['total_records']:,} transactions · {DATA['meta']['date_range']}</td></tr>
      <tr><th>Materials Modelled</th><td>{", ".join(MATS)}</td></tr>
      <tr><th>Departments</th><td>{", ".join(DATA['meta']['departments'])}</td></tr>
      <tr><th>Suppliers</th><td>{", ".join(DATA['meta']['suppliers'])}</td></tr>
      <tr><th>Generated</th><td>{DATA['meta']['generated_on']} · JUIT B.Tech IT 2023–2027 · BSP Internship 2026</td></tr>
    </table>
  </div>
</div>

</div><!-- /content -->

<script>
const D    = {data_json};
const MATS = {json.dumps(MATS)};
const MC   = {json.dumps(MAT_COLORS)};
const MI   = {json.dumps(MAT_ICONS)};
const MCL  = {{'Iron Ore':'iron','Coal':'coal','Coke':'coke','Limestone':'lime','Dolomite':'dolo'}};
let curMat = MATS[0];
const CHARTS = {{}};

const CD = {{
  responsive:true, maintainAspectRatio:true,
  plugins:{{legend:{{display:false}},tooltip:{{backgroundColor:'#1e293b',titleColor:'#e2e8f0',bodyColor:'#8aa0b8',borderColor:'#253347',borderWidth:1}}}},
  scales:{{x:{{ticks:{{color:'#3d5471',font:{{size:9}}}},grid:{{color:'#111d2a'}}}},y:{{ticks:{{color:'#3d5471',font:{{size:9}}}},grid:{{color:'#111d2a'}}}}}}
}};

function mk(id,cfg){{ if(CHARTS[id]) CHARTS[id].destroy(); CHARTS[id]=new Chart(document.getElementById(id),cfg); }}
function fmt(n){{ return Number(n).toLocaleString('en-IN',{{maximumFractionDigits:0}}); }}
function pct(v,mx){{ return Math.min(100,Math.round(v/mx*100)); }}
function chip(s){{
  const m={{'OK':'chok OK','WARNING':'chwn WARN','CRITICAL':'chcr CRITICAL'}};
  const [c,l]=(m[s]||'chwn WARN').split(' ');
  return `<span class="chip ${{c}}"><span class="chdt"></span>${{l}}</span>`;
}}
function addDays(ds,n){{ const d=new Date(ds); d.setDate(d.getDate()+n); return d.toISOString().slice(0,10); }}

function go(id,el){{
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('on'));
  document.querySelectorAll('.ntab').forEach(t=>t.classList.remove('on'));
  document.getElementById('page-'+id).classList.add('on');
  if(el) el.classList.add('on');
  if(id==='forecast')   renderFc(curMat);
  if(id==='trends')     renderTrends();
  if(id==='dept')       renderDept();
  if(id==='predictions')renderPred();
  if(id==='training')   renderTrainLog();
}}

// ── OVERVIEW ────────────────────────────────────────────────
function renderOverview(){{
  const mc=document.getElementById('mat-cards');
  const leg=document.getElementById('ov-legend');
  MATS.forEach(mat=>{{
    const d=D[mat],c=MC[mat],cl=MCL[mat];
    const mx=d.current_stock+3000;
    const dc=d.days_of_stock<10?'#ef4444':d.days_of_stock<20?'#f59e0b':'#10b981';
    mc.innerHTML+=`<div class="mcard mc-${{cl}}" onclick="selMat('${{mat}}')">
      <div class="mchead">
        <div><div class="mcname" style="color:${{c}}">${{MI[mat]}} ${{mat}}</div><div style="margin-top:5px">${{chip(d.status)}}</div></div>
        <div style="text-align:right"><div class="mcstock">${{fmt(d.current_stock)}}</div><div style="font-size:9px;color:var(--muted)">TONNES</div></div>
      </div>
      <div class="brow"><div class="blbl">Stock</div><div class="btrk"><div class="bfil" style="width:${{pct(d.current_stock,mx)}}%;background:${{c}}"></div></div><div class="bval">${{fmt(d.current_stock)}} T</div></div>
      <div class="brow"><div class="blbl">Reorder Lvl</div><div class="btrk"><div class="bfil" style="width:${{pct(d.reorder_point,mx)}}%;background:#f59e0b"></div></div><div class="bval">${{fmt(d.reorder_point)}} T</div></div>
      <div class="mcfoot">
        <div><div style="font-family:'Barlow Condensed',sans-serif;font-size:24px;font-weight:800;color:${{dc}}">${{d.days_of_stock}}</div><div style="font-size:9px;color:var(--muted)">days left</div></div>
        <div style="text-align:right"><div style="font-size:8px;color:var(--muted)">avg daily</div><div style="font-family:'JetBrains Mono',monospace;font-size:11px">${{fmt(d.avg_daily_issue)}} T</div></div>
      </div>
    </div>`;
    leg.innerHTML+=`<div style="display:flex;align-items:center;gap:4px;font-size:9px;color:var(--muted)"><div style="width:7px;height:7px;border-radius:50%;background:${{c}}"></div>${{mat}}</div>`;
  }});
  mk('ovChart',{{type:'line',data:{{labels:D[MATS[0]].history.map(r=>r.date.slice(5)),datasets:MATS.map(m=>({{'label':m,data:D[m].history.map(r=>r.stock),borderColor:MC[m],backgroundColor:'transparent',borderWidth:1.8,pointRadius:0,tension:.3}})) }},options:{{...CD}}}});
}}

// ── PREDICTIONS ─────────────────────────────────────────────
let predBuilt=false;
function renderPred(){{
  if(predBuilt) return; predBuilt=true;
  const tb=document.getElementById('pred-tbody');
  MATS.forEach(mat=>{{
    const d=D[mat],c=MC[mat];
    const hasR=d.reorder_alert_date!==null;
    const rc=d.status==='CRITICAL'?'pred-urgent':hasR&&d.reorder_alert_days<14?'pred-warn':'';
    const orderBy=hasR?addDays(d.reorder_alert_date,-Math.round(d.avg_lead_time)):'—';
    const alertCell=d.status==='CRITICAL'?`<strong style="color:#ef4444">ALREADY BELOW — ORDER NOW</strong>`:hasR?`<strong style="color:#f59e0b">${{d.reorder_alert_date}}</strong>`:`<span style="color:#10b981">Safe &gt;30 days</span>`;
    const daysCell=d.status==='CRITICAL'?`<strong style="color:#ef4444">0</strong>`:hasR?`<strong style="color:#f59e0b">${{d.reorder_alert_days}}</strong>`:`<span style="color:#10b981">&gt;30</span>`;
    tb.innerHTML+=`<tr class="${{rc}}"><td style="color:${{c}};font-weight:600">${{MI[mat]}} ${{mat}}</td><td class="tm">${{fmt(d.current_stock)}}</td><td class="tm">${{fmt(d.reorder_point)}}</td><td>${{alertCell}}</td><td>${{daysCell}}</td><td class="tm">${{d.avg_lead_time}}</td><td class="tm" style="color:#ef4444">${{orderBy}}</td><td>${{chip(d.status)}}</td></tr>`;
  }});
  const lastDate=D[MATS[0]].history[D[MATS[0]].history.length-1].date;
  const fLabels=D[MATS[0]].forecast.map(r=>r.date.slice(5));
  mk('predChart',{{type:'line',data:{{labels:fLabels,datasets:MATS.map(m=>({{'label':m,data:D[m].forecast.map(r=>r.yhat),borderColor:MC[m],backgroundColor:MC[m]+'15',fill:true,borderWidth:2,pointRadius:0,tension:.3}})) }},options:{{...CD,plugins:{{...CD.plugins,legend:{{display:true,labels:{{color:'#8aa0b8',font:{{size:9}}}}}}}}}} }});
}}

// ── FORECAST ────────────────────────────────────────────────
function selMat(mat){{ curMat=mat; document.querySelectorAll('.ntab')[2].click(); }}
function setMat(mat){{
  curMat=mat;
  document.querySelectorAll('.mtab').forEach(t=>{{ t.className=`mtab mt-${{MCL[t.dataset.m]}}`; }});
  document.querySelector(`.mtab[data-m="${{mat}}"]`).classList.add('on');
  renderFc(mat);
}}
function renderFc(mat){{
  const d=D[mat],c=MC[mat];
  document.getElementById('fc-kpis').innerHTML=`
    <div class="card"><div class="clbl">Current Stock</div><div class="cval" style="color:${{c}}">${{fmt(d.current_stock)}}<span class="cu">T</span></div><div class="csub">latest data point</div></div>
    <div class="card"><div class="clbl">30-Day Forecast</div><div class="cval" style="color:var(--warn)">${{fmt(d.forecast[29].yhat)}}<span class="cu">T</span></div><div class="csub">Prophet prediction</div></div>
    <div class="card"><div class="clbl">Predicted Reorder</div><div class="cval" style="font-size:18px;padding-top:5px;color:${{d.reorder_alert_date?'#f59e0b':'#10b981'}}">${{d.reorder_alert_date||'Safe >30d'}}</div><div class="csub">${{d.reorder_alert_days?d.reorder_alert_days+' days away':''}}</div></div>
    <div class="card"><div class="clbl">Model MAE</div><div class="cval" style="color:var(--warn)">${{fmt(d.mae)}}<span class="cu">T</span></div><div class="csub">on 20% test set</div></div>`;
  document.getElementById('fc-title').textContent=mat+' — Actual + 30-Day Prophet Forecast';
  const hL=d.history.map(r=>r.date.slice(5)),fL=d.forecast.map(r=>r.date.slice(5));
  const aL=[...hL,...fL],nul=Array(hL.length).fill(null);
  mk('fcChart',{{type:'line',data:{{labels:aL,datasets:[
    {{label:'Actual',data:[...d.history.map(r=>r.stock),...nul],borderColor:c,borderWidth:2.5,pointRadius:0,tension:.3,backgroundColor:'transparent'}},
    {{label:'Forecast',data:[...nul,...d.forecast.map(r=>r.yhat)],borderColor:'#f59e0b',borderWidth:2,borderDash:[5,4],pointRadius:0,tension:.3,backgroundColor:'transparent'}},
    {{label:'Upper',data:[...nul,...d.forecast.map(r=>r.upper)],borderColor:'transparent',backgroundColor:'rgba(245,158,11,.08)',pointRadius:0,fill:'+1'}},
    {{label:'Lower',data:[...nul,...d.forecast.map(r=>r.lower)],borderColor:'transparent',backgroundColor:'rgba(245,158,11,.08)',pointRadius:0,fill:false}},
    {{label:'Reorder',data:aL.map(()=>d.reorder_point),borderColor:'#ef4444',borderWidth:1,borderDash:[3,3],pointRadius:0,backgroundColor:'transparent'}},
  ]}},options:{{...CD}}}});
  mk('maChart',{{type:'line',data:{{labels:d.ma7.map(r=>r.date.slice(5)),datasets:[
    {{label:'Actual',data:d.history.map(r=>r.stock),borderColor:c,borderWidth:1.5,pointRadius:0,tension:.3,backgroundColor:'transparent'}},
    {{label:'MA-7',data:d.ma7.map(r=>r.val),borderColor:'#f59e0b',borderWidth:2,pointRadius:0,tension:.3,backgroundColor:'transparent'}},
    {{label:'MA-14',data:d.ma14.map(r=>r.val),borderColor:'#f97316',borderWidth:2,borderDash:[5,3],pointRadius:0,tension:.3,backgroundColor:'transparent'}},
  ]}},options:{{...CD,plugins:{{...CD.plugins,legend:{{display:true,labels:{{color:'#8aa0b8',font:{{size:9}}}}}}}}}} }});
  const mc=D.monthly[mat];
  mk('mnChart',{{type:'bar',data:{{labels:mc.map(r=>r.month),datasets:[{{data:mc.map(r=>r.issued),backgroundColor:c+'88',borderColor:c,borderWidth:1,borderRadius:3}}]}},options:{{...CD}}}});
}}

// ── ALERTS ──────────────────────────────────────────────────
function renderAlerts(){{
  const al=document.getElementById('alert-list'),tb=document.getElementById('alrt-tbody');
  MATS.forEach(mat=>{{
    const d=D[mat],c=MC[mat];
    const type=d.status==='OK'?'alrt-ok':d.status==='WARNING'?'alrt-wn':'alrt-cr';
    const icon=d.status==='OK'?'✅':d.status==='WARNING'?'⚠️':'🚨';
    const orderBy=d.reorder_alert_date?addDays(d.reorder_alert_date,-Math.round(d.avg_lead_time)):null;
    const msg=d.status==='CRITICAL'?`Stock BELOW reorder level (${{fmt(d.reorder_point)}} T). Order immediately. Lead time: ${{d.avg_lead_time}} days.`:d.reorder_alert_date?`Predicted reorder on <strong>${{d.reorder_alert_date}}</strong> (${{d.reorder_alert_days}} days). Order by <strong>${{orderBy}}</strong> to cover lead time.`:`Stock safe for next 30 days.`;
    al.innerHTML+=`<div class="alrt ${{type}}"><div style="font-size:17px;flex-shrink:0">${{icon}}</div><div style="flex:1"><div style="font-weight:600;font-size:13px;color:${{c}};margin-bottom:3px">${{MI[mat]}} ${{mat}} — ${{d.status}}</div><div style="font-size:11px;color:var(--muted2);line-height:1.6">${{msg}}</div></div><div style="text-align:right;flex-shrink:0"><div style="font-family:'Barlow Condensed',sans-serif;font-size:24px;font-weight:800;color:${{c}}">${{fmt(d.current_stock)}} T</div><div style="font-size:8px;color:var(--muted)">current</div></div></div>`;
    tb.innerHTML+=`<tr><td style="color:${{c}};font-weight:600">${{MI[mat]}} ${{mat}}</td><td class="tm">${{fmt(d.current_stock)}}</td><td class="tm">${{fmt(d.reorder_point)}}</td><td class="tm">${{fmt(d.avg_daily_issue)}}</td><td class="tm">${{d.avg_lead_time}}</td><td class="tm" style="color:${{d.days_of_stock<15?'var(--danger)':'var(--a3)'}}">${{d.days_of_stock}}</td><td class="tm" style="color:var(--warn)">${{d.low_stock_days}}</td><td class="tm" style="color:var(--warn)">${{fmt(d.mae)}}</td><td>${{chip(d.status)}}</td></tr>`;
  }});
}}

// ── TRENDS ──────────────────────────────────────────────────
let trendsBuilt=false;
function renderTrends(){{
  if(trendsBuilt) return; trendsBuilt=true;
  ['Iron Ore','Coal'].forEach(mat=>{{ document.getElementById('trend-r1').innerHTML+=`<div class="cc2"><div style="margin-bottom:10px"><div class="chtitle">${{mat}} — Monthly</div></div><canvas id="tr_${{mat.replace(' ','_')}}"></canvas></div>`; }});
  ['Coke','Limestone','Dolomite'].forEach(mat=>{{ document.getElementById('trend-r2').innerHTML+=`<div class="cc2"><div style="margin-bottom:10px"><div class="chtitle">${{mat}} — Monthly</div></div><canvas id="tr_${{mat.replace(' ','_')}}"></canvas></div>`; }});
  MATS.forEach(mat=>{{ mk('tr_'+mat.replace(' ','_'),{{type:'bar',data:{{labels:D.monthly[mat].map(r=>r.month),datasets:[{{data:D.monthly[mat].map(r=>r.issued),backgroundColor:MC[mat]+'77',borderColor:MC[mat],borderWidth:1,borderRadius:3}}]}},options:{{...CD}}}}); }});
  const norm=arr=>{{ const mx=Math.max(...arr),mn=Math.min(...arr); return arr.map(v=>(v-mn)/(mx-mn||1)); }};
  mk('normChart',{{type:'line',data:{{labels:D.monthly['Iron Ore'].map(r=>r.month),datasets:MATS.map(m=>({{'label':m,data:norm(D.monthly[m].map(r=>r.issued)),borderColor:MC[m],backgroundColor:'transparent',borderWidth:2,pointRadius:2,tension:.4,pointBackgroundColor:MC[m]}})) }},options:{{...CD,plugins:{{...CD.plugins,legend:{{display:true,labels:{{color:'#8aa0b8',font:{{size:9}}}}}}}}}}}});
}}

// ── DEPARTMENTS ─────────────────────────────────────────────
let deptBuilt=false;
function renderDept(){{
  if(deptBuilt) return; deptBuilt=true;
  const depts=Object.keys(D.dept['Iron Ore']);
  const dCol=['#60a5fa','#a78bfa','#fb923c','#34d399','#f472b6','#f59e0b'];
  ['dc1','dc2'].forEach((id,i)=>{{
    const mat=i===0?'Iron Ore':'Coke';
    mk(id,{{type:'doughnut',data:{{labels:depts,datasets:[{{data:depts.map(d=>D.dept[mat][d]||0),backgroundColor:dCol,borderColor:'#0f1520',borderWidth:2}}]}},options:{{...CD,cutout:'55%',plugins:{{...CD.plugins,legend:{{display:true,position:'right',labels:{{color:'#8aa0b8',font:{{size:9}}}}}}}}}}}});
  }});
  const tb=document.getElementById('dept-tbody');
  depts.forEach(dept=>{{
    let row=`<tr><td style="font-weight:600;color:var(--muted2)">${{dept}}</td>`,total=0;
    MATS.forEach(mat=>{{ const v=D.dept[mat][dept]||0; total+=v; row+=`<td class="tm" style="color:${{MC[mat]}}">${{fmt(v)}}</td>`; }});
    row+=`<td class="tm" style="color:var(--warn)">${{fmt(total)}}</td></tr>`;
    tb.innerHTML+=row;
  }});
}}

// ── TRAINING LOG ────────────────────────────────────────────
let trainBuilt=false;
function renderTrainLog(){{
  if(trainBuilt) return; trainBuilt=true;
  const c=document.getElementById('train-log-rows');
  MATS.forEach(mat=>{{
    const d=D[mat],col=MC[mat];
    const badge=d.training_mode==='continue'?`<span class="lb lb-c">🔄 INCREMENTAL</span>`:`<span class="lb lb-s">🔁 SCRATCH</span>`;
    c.innerHTML+=`<div class="log-row"><div style="width:100px;font-size:12px;font-weight:600;color:${{col}}">${{MI[mat]}} ${{mat}}</div>${{badge}}<div style="font-size:11px;color:var(--muted2)">Trained: <strong style="color:var(--text)">${{d.last_trained_on}}</strong></div><div style="margin-left:auto;font-size:11px;color:var(--muted2)">Days: <strong style="color:var(--text)">${{d.total_days}}</strong></div><div style="font-size:11px;color:var(--warn)">MAE: ${{fmt(d.mae)}} T</div></div>`;
  }});
}}

// ── TABS & INIT ─────────────────────────────────────────────
function initTabs(){{
  const c=document.getElementById('mat-tabs');
  MATS.forEach(mat=>{{ c.innerHTML+=`<div class="mtab mt-${{MCL[mat]}}${{mat===curMat?' on':''}}" data-m="${{mat}}" onclick="setMat('${{mat}}')">${{MI[mat]}} ${{mat}}</div>`; }});
}}

renderOverview();
renderAlerts();
initTabs();
</script>
</body>
</html>"""

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(html)

size_kb = os.path.getsize(OUTPUT_FILE) // 1024
print(f"\n{'='*60}")
print(f"  ✅  Dashboard generated successfully!")
print(f"  📄  Output  : {OUTPUT_FILE}  ({size_kb} KB)")
print(f"  🗂  Models  : {MODELS_DIR}/")
print(f"  🌐  Open {OUTPUT_FILE} in Chrome or Edge to view")
print(f"{'='*60}\n")
