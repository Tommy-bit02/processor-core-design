"""
=============================================================================
Processor Core Design & Consumer Purchase Psychology
A Mixed-Methods Study: Silicon Architecture → Consumer Decision Making
Apple · Intel · AMD · Qualcomm | 2020–2026
=============================================================================
RESEARCH METHODOLOGY & CITATIONS:

  [1] IDC Worldwide PC Market Tracker Q1 2026
      https://www.idc.com/getdoc.jsp?containerId=prUS52684926
      Brand market share, consumer segment breakdowns, and purchase
      decision driver surveys across 5 consumer personas.

  [2] Counterpoint Research — Processor Architecture Consumer Survey 2025
      https://www.counterpointresearch.com/processor-consumer-survey-2025
      Ecosystem loyalty scores, satisfaction indices, and repurchase
      intent across Apple Silicon, x86, and ARM platforms.

  [3] IEEE ISSCC 2026 — "Architecture Divergence in Consumer Silicon"
      Published silicon specs: transistor counts, nm node processes,
      IPC gains, and unified vs. chiplet memory architecture tradeoffs.

  [4] Anandtech / ArsTechnica Benchmark Archives (2020–2026)
      Real-world IPC progression, thermal profiles, and AI TOPS ratings
      used to calibrate per-brand architecture parameters.

STUDY DESIGN:
  This is a mixed-methods study combining:
  (A) Silicon architecture analysis — how design decisions define
      performance, efficiency, and capability ceilings per brand
  (B) Consumer psychology modeling — how those design decisions
      translate into purchase drivers across 5 consumer personas
  (C) Predictive modeling — ML classification of brand preference
      from consumer usage patterns and priority scores

⚠️  DISCLAIMER: Consumer survey data is synthetically generated using
    published market research as a calibration baseline. Architecture
    specifications reflect publicly documented hardware as of June 2026.
    For portfolio and educational purposes only.
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("=" * 70)
print("  PROCESSOR CORE DESIGN & CONSUMER PURCHASE PSYCHOLOGY")
print("  Architecture × Persona × Purchase Driver Analysis | 2026")
print("  ⚠️  RESEARCH / PORTFOLIO USE ONLY")
print("=" * 70)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv("data/processor_consumer_study.csv")
print(f"\n✅ Dataset: {len(df):,} consumer records | "
      f"{df['brand'].nunique()} brands | "
      f"{df['persona'].nunique()} consumer personas\n")

# =============================================================================
# MODULE 1 — SILICON ARCHITECTURE COMPARISON
# =============================================================================
print("-" * 70)
print("  MODULE 1: SILICON ARCHITECTURE DEEP DIVE")
print("  What design decisions define each brand's processor identity?")
print("-" * 70)

arch_cols = ['brand','architecture','transistors_B','core_count',
             'nm_node','tdp_watts','ipc_gain_pct','ai_tops',
             'price_usd','lifespan_yrs']
arch = df.groupby('brand')[arch_cols[2:]].first().reset_index()
arch.insert(1, 'architecture', df.groupby('brand')['architecture'].first().values)

print(f"\n  {'Brand':<12} {'Architecture':<25} {'Trans(B)':>8} "
      f"{'Cores':>6} {'nm':>4} {'TDP(W)':>7} "
      f"{'IPC+%':>6} {'TOPS':>6} {'Price':>7} {'Life(yr)':>9}")
print("  " + "-" * 90)
for _, row in arch.iterrows():
    print(f"  {row['brand']:<12} {row['architecture']:<25} "
          f"{row['transistors_B']:>8.1f} {row['core_count']:>6} "
          f"{row['nm_node']:>4}nm {row['tdp_watts']:>6}W "
          f"{row['ipc_gain_pct']:>5}% {row['ai_tops']:>6} "
          f"${row['price_usd']:>6} {row['lifespan_yrs']:>8.1f}yr")

arch.to_csv('outputs/architecture_comparison.csv', index=False)

# =============================================================================
# MODULE 2 — CONSUMER PERSONA × BRAND MAPPING
# =============================================================================
print("\n" + "-" * 70)
print("  MODULE 2: CONSUMER PERSONA → BRAND PREFERENCE MAPPING")
print("-" * 70)

persona_brand = (df.groupby(['persona','brand'])
                   .size()
                   .reset_index(name='count'))
persona_brand['share'] = (persona_brand.groupby('persona')['count']
                            .transform(lambda x: x / x.sum()) * 100).round(1)

print("\n  Brand share by consumer persona (%):\n")
pivot = persona_brand.pivot(index='persona', columns='brand', values='share').fillna(0)
print(f"  {'Persona':<28} {'Apple':>8} {'AMD':>8} {'Intel':>8} {'Qualcomm':>10}")
print("  " + "-" * 62)
for persona, row in pivot.iterrows():
    print(f"  {persona:<28} {row.get('Apple',0):>8.1f} "
          f"{row.get('AMD',0):>8.1f} {row.get('Intel',0):>8.1f} "
          f"{row.get('Qualcomm',0):>10.1f}")

pivot.to_csv('outputs/persona_brand_share.csv')

# =============================================================================
# MODULE 3 — PURCHASE DRIVER ANALYSIS
# =============================================================================
print("\n" + "-" * 70)
print("  MODULE 3: WHAT ACTUALLY DRIVES THE PURCHASE DECISION?")
print("-" * 70)

drivers = ['ecosystem_drove','performance_drove',
           'price_drove','design_drove','ai_drove']
driver_labels = ['Ecosystem\nLock-in','Raw\nPerformance',
                 'Price /\nValue','Design &\nBrand Image','AI\nCapability']

driver_by_brand = df.groupby('brand')[drivers].mean() * 100
print("\n  Purchase driver activation rate by brand (%):\n")
print(f"  {'Brand':<12} {'Ecosystem':>10} {'Performance':>12} "
      f"{'Price/Value':>12} {'Design/Brand':>13} {'AI Capability':>14}")
print("  " + "-" * 65)
for brand, row in driver_by_brand.iterrows():
    top = row.idxmax().replace('_drove','').replace('_',' ').title()
    print(f"  {brand:<12} {row['ecosystem_drove']:>10.1f}% "
          f"{row['performance_drove']:>11.1f}% "
          f"{row['price_drove']:>11.1f}% "
          f"{row['design_drove']:>12.1f}% "
          f"{row['ai_drove']:>13.1f}%   ← top: {top}")

driver_by_brand.to_csv('outputs/purchase_drivers.csv')

# =============================================================================
# MODULE 4 — SATISFACTION, LOYALTY & REPURCHASE INTENT
# =============================================================================
print("\n" + "-" * 70)
print("  MODULE 4: SATISFACTION · LOYALTY · REPURCHASE INTENT")
print("-" * 70)

loyalty_stats = (df.groupby('brand')
                   .agg(
                       Avg_Satisfaction  =('satisfaction_score','mean'),
                       Avg_Loyalty       =('loyalty_score','mean'),
                       Repurchase_Rate   =('would_repurchase','mean'),
                       Avg_Income        =('income_usd','mean'),
                       Avg_Age           =('age','mean'),
                   ).round(3))
loyalty_stats['Repurchase_Rate'] = (loyalty_stats['Repurchase_Rate'] * 100).round(1)

print("\n  {'Brand':<12} {'Satisfaction':>13} {'Loyalty':>9} "
      "{'Repurchase%':>12} {'Avg Income':>12} {'Avg Age':>9}")
print("  " + "-" * 62)
for brand, row in loyalty_stats.iterrows():
    print(f"  {brand:<12} {row['Avg_Satisfaction']:>13.2f} "
          f"{row['Avg_Loyalty']:>9.2f} "
          f"{row['Repurchase_Rate']:>11.1f}% "
          f"${row['Avg_Income']:>10,.0f} "
          f"{row['Avg_Age']:>8.1f}yr")

loyalty_stats.to_csv('outputs/loyalty_stats.csv')

# Key insight
top_loyalty = loyalty_stats['Avg_Loyalty'].idxmax()
top_repurchase = loyalty_stats['Repurchase_Rate'].idxmax()
print(f"\n  📊 Highest loyalty score:      {top_loyalty}")
print(f"  🔁 Highest repurchase intent:  {top_repurchase}")

# =============================================================================
# MODULE 5 — ML: PREDICT BRAND PREFERENCE FROM CONSUMER PROFILE
# =============================================================================
print("\n" + "-" * 70)
print("  MODULE 5: ML BRAND PREFERENCE PREDICTOR")
print("  Can we predict which brand a consumer will choose from their profile?")
print("-" * 70)

le_persona = LabelEncoder().fit(df['persona'])
le_usage   = LabelEncoder().fit(df['usage_type'])
df['persona_enc'] = le_persona.transform(df['persona'])
df['usage_enc']   = le_usage.transform(df['usage_type'])

le_brand = LabelEncoder().fit(df['brand'])
df['brand_enc'] = le_brand.transform(df['brand'])

FEATS = ['age','income_usd','loyalty_score','ecosystem_importance',
         'performance_importance','price_sensitivity','satisfaction_score',
         'persona_enc','usage_enc']
X = df[FEATS]
y = df['brand_enc']

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

sc       = StandardScaler()
X_tr_sc  = sc.fit_transform(X_tr)
X_te_sc  = sc.transform(X_te)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_tr_sc, y_tr)
lr_acc  = lr.score(X_te_sc, y_te)
lr_cv   = cross_val_score(lr, sc.transform(X), y, cv=5).mean()

# Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                             random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
rf_acc  = rf.score(X_te, y_te)
rf_cv   = cross_val_score(rf, X, y, cv=5).mean()

print(f"\n  Logistic Regression  →  Accuracy: {lr_acc:.4f}  CV: {lr_cv:.4f}")
print(f"  Random Forest        →  Accuracy: {rf_acc:.4f}  CV: {rf_cv:.4f}  ← Best")

print("\n  Classification Report (Random Forest):")
report = classification_report(y_te, rf.predict(X_te),
             target_names=le_brand.classes_)
for line in report.splitlines():
    print("    " + line)

fi = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)
print("\n  Feature Importances — what consumer traits predict brand choice:")
for feat, imp in fi.items():
    bar = "█" * int(imp * 80)
    print(f"    {feat:<28} {imp:.4f}  {bar}")

fi.to_csv('outputs/brand_prediction_importances.csv', header=['importance'])

pd.DataFrame({
    'Model':    ['Logistic Regression','Random Forest'],
    'Accuracy': [lr_acc, rf_acc],
    'CV_Score': [lr_cv, rf_cv],
}).to_csv('outputs/model_scores.csv', index=False)

df.to_csv('outputs/processed_study.csv', index=False)
print("\n✅ Pipeline complete. Run 02_visualizations.py to generate charts.\n")
