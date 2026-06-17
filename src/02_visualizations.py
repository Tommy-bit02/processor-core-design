"""
=============================================================================
Processor Core Design & Consumer Purchase Psychology — Visualizations
=============================================================================
⚠️  RESEARCH / PORTFOLIO USE ONLY — See 01_pipeline.py for full citations.
Run AFTER 01_pipeline.py
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ── Design tokens ─────────────────────────────────────────────────────────────
C = {
    "bg":       "#07090F",
    "panel":    "#0D1018",
    "border":   "#181D2C",
    "text":     "#E8EDF5",
    "sub":      "#56657A",
    "apple":    "#AAAAAA",
    "intel":    "#0071C5",
    "amd":      "#ED1C24",
    "qualcomm": "#3253DC",
    "green":    "#22C55E",
    "gold":     "#F5C518",
    "red":      "#EF4444",
    "teal":     "#06B6D4",
    "purple":   "#A855F7",
    "white":    "#FFFFFF",
}

BRAND_COLORS = {
    'Apple':    C["apple"],
    'Intel':    C["intel"],
    'AMD':      C["amd"],
    'Qualcomm': C["qualcomm"],
}

DISCLAIMER = ("⚠️  Portfolio & educational use only  ·  "
              "Synthetic data calibrated against IDC 2026, Counterpoint Research 2025, "
              "IEEE ISSCC 2026  ·  June 2026")

def style(fig, axes):
    fig.patch.set_facecolor(C["bg"])
    for ax in (axes if isinstance(axes, list) else [axes]):
        ax.set_facecolor(C["panel"])
        ax.tick_params(colors=C["sub"], labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_edgecolor(C["border"])
        ax.xaxis.label.set_color(C["sub"])
        ax.yaxis.label.set_color(C["sub"])

def footer(fig):
    fig.text(0.5, 0.005, DISCLAIMER, ha='center', fontsize=7,
             color=C["sub"], style='italic')


# =============================================================================
# CHART 1 — ARCHITECTURE & CONSUMER OVERVIEW DASHBOARD
# =============================================================================

def chart_architecture_dashboard():
    df      = pd.read_csv("outputs/processed_study.csv")
    arch    = pd.read_csv("outputs/architecture_comparison.csv")
    drivers = pd.read_csv("outputs/purchase_drivers.csv", index_col=0)
    loyalty = pd.read_csv("outputs/loyalty_stats.csv", index_col=0)

    fig = plt.figure(figsize=(20, 13), facecolor=C["bg"])
    fig.suptitle(
        "Processor Core Design & Consumer Purchase Psychology — 2026",
        fontsize=22, fontweight="bold", color=C["text"], y=0.97)
    fig.text(0.5, 0.942,
             "How silicon architecture decisions shape brand identity, "
             "consumer personas, and long-term loyalty  ·  "
             "Apple · Intel · AMD · Qualcomm",
             ha='center', fontsize=11, color=C["sub"])

    gs = GridSpec(3, 4, figure=fig, hspace=0.52, wspace=0.38,
                  left=0.06, right=0.97, top=0.92, bottom=0.06)

    brands = ['Apple','Intel','AMD','Qualcomm']

    # ── Row 0: Architecture Identity Cards ───────────────────────────────
    arch_facts = {
        'Apple':    {'tagline':'Built for the Ecosystem',
                     'key':['Unified Memory\nArchitecture','3nm TSMC\nProcess','40% IPC Gain\nvs Prior Gen','6.2yr Avg\nProduct Life']},
        'Intel':    {'tagline':'Built for Compatibility',
                     'key':['Hybrid P+E\nCore Design','3nm Intel\nProcess Node','20 Cores\nMax Config','Widest SW\nCompatibility']},
        'AMD':      {'tagline':'Built for Performance',
                     'key':['Chiplet\nArchitecture','4nm TSMC\nProcess','50 AI TOPS\nOn-chip','Best Multi-\nthread Value']},
        'Qualcomm': {'tagline':'Built for Mobility',
                     'key':['ARM Elite\nMicro-arch','4nm TSMC\nProcess','23W TDP\nUltra-Efficient','Cellular\nIntegrated']},
    }

    for i, brand in enumerate(brands):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(C["panel"])
        for sp in ax.spines.values():
            sp.set_edgecolor(BRAND_COLORS[brand])
            sp.set_linewidth(1.5)
        ax.set_xticks([]); ax.set_yticks([])

        col = BRAND_COLORS[brand]
        ax.text(0.5, 0.88, brand, transform=ax.transAxes,
                ha='center', fontsize=15, fontweight='bold', color=col)
        row_a = arch[arch['brand'] == brand].iloc[0]
        ax.text(0.5, 0.74, arch_facts[brand]['tagline'],
                transform=ax.transAxes, ha='center',
                fontsize=8.5, color=C["sub"], style='italic')

        # 4 key facts
        positions = [(0.18, 0.50), (0.62, 0.50), (0.18, 0.18), (0.62, 0.18)]
        for pos, fact in zip(positions, arch_facts[brand]['key']):
            ax.text(pos[0], pos[1], fact, transform=ax.transAxes,
                    ha='center', va='center', fontsize=7.5,
                    color=C["text"], multialignment='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=C["bg"],
                              edgecolor=col, alpha=0.5))

        ax.set_title(f"Architecture Profile", fontsize=9,
                     color=C["sub"], pad=6)

    # ── Row 1 left×2: Purchase Driver Radar-style bars ───────────────────
    ax_drv = fig.add_subplot(gs[1, :2])
    style(fig, ax_drv)

    driver_cols   = ['ecosystem_drove','performance_drove',
                     'price_drove','design_drove','ai_drove']
    driver_labels_short = ['Ecosystem','Performance','Price/Value','Design/Brand','AI Capability']
    x    = np.arange(len(driver_labels_short))
    w    = 0.20
    offs = [-1.5, -0.5, 0.5, 1.5]

    for j, brand in enumerate(brands):
        vals = [drivers.loc[brand, c] for c in driver_cols]
        ax_drv.bar(x + offs[j]*w, vals, w,
                   label=brand, color=BRAND_COLORS[brand],
                   edgecolor=C["bg"], alpha=0.88)

    ax_drv.set_xticks(x)
    ax_drv.set_xticklabels(driver_labels_short, fontsize=10, color=C["text"])
    ax_drv.set_ylabel("Driver Activation Rate (%)", color=C["sub"])
    ax_drv.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax_drv.set_title("What Drives the Purchase Decision? — By Brand",
                     fontsize=12, fontweight='bold', color=C["text"], pad=8)
    ax_drv.legend(fontsize=9, framealpha=0.2, labelcolor=C["text"],
                  facecolor=C["panel"], edgecolor=C["border"],
                  loc='upper right', ncol=2)

    # ── Row 1 right×2: Persona brand share heatmap ───────────────────────
    ax_heat = fig.add_subplot(gs[1, 2:])
    style(fig, ax_heat)

    persona_share = pd.read_csv("outputs/persona_brand_share.csv", index_col=0)
    persona_share = persona_share[brands]

    im = ax_heat.imshow(persona_share.values, cmap='Blues', aspect='auto',
                        vmin=0, vmax=60)
    ax_heat.set_xticks(range(len(brands)))
    ax_heat.set_xticklabels(brands, fontsize=10, color=C["text"])
    ax_heat.set_yticks(range(len(persona_share.index)))
    ax_heat.set_yticklabels(persona_share.index, fontsize=9, color=C["text"])

    for pi in range(len(persona_share.index)):
        for bi, brand in enumerate(brands):
            val = persona_share.iloc[pi, bi]
            ax_heat.text(bi, pi, f"{val:.0f}%", ha='center', va='center',
                         fontsize=10, fontweight='bold',
                         color=C["white"] if val > 30 else C["sub"])

    ax_heat.set_title("Brand Share by Consumer Persona (%)",
                      fontsize=12, fontweight='bold', color=C["text"], pad=8)
    plt.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02).set_label(
        'Market Share %', color=C["sub"], fontsize=8)

    # ── Row 2: Loyalty + Satisfaction + Repurchase ────────────────────────
    ax_loy = fig.add_subplot(gs[2, :2])
    style(fig, ax_loy)

    metrics   = ['Avg_Satisfaction','Avg_Loyalty','Repurchase_Rate']
    m_labels  = ['Satisfaction\n(out of 10)','Loyalty\n(out of 10)','Repurchase\nIntent (%)']
    m_scale   = [1.0, 1.0, 0.1]   # repurchase already in %, scale to 0-10
    x2  = np.arange(len(metrics))
    w2  = 0.20
    o2  = [-1.5, -0.5, 0.5, 1.5]

    for j, brand in enumerate(brands):
        vals = [loyalty.loc[brand, m] * s
                for m, s in zip(metrics, m_scale)]
        bars = ax_loy.bar(x2 + o2[j]*w2, vals, w2,
                          label=brand, color=BRAND_COLORS[brand],
                          edgecolor=C["bg"], alpha=0.88)
        for bar, v, orig in zip(bars, vals,
                                [loyalty.loc[brand, m] for m in metrics]):
            ax_loy.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.05,
                        f"{orig:.1f}", ha='center', fontsize=7.5,
                        color=BRAND_COLORS[brand], fontweight='bold')

    ax_loy.set_xticks(x2)
    ax_loy.set_xticklabels(m_labels, fontsize=10, color=C["text"])
    ax_loy.set_ylabel("Score (normalized to 10)", color=C["sub"])
    ax_loy.set_ylim(0, 12)
    ax_loy.set_title("Consumer Satisfaction · Loyalty · Repurchase Intent by Brand",
                     fontsize=12, fontweight='bold', color=C["text"], pad=8)
    ax_loy.legend(fontsize=9, framealpha=0.2, labelcolor=C["text"],
                  facecolor=C["panel"], edgecolor=C["border"])

    # ── Row 2 right: Income × Age scatter by brand ────────────────────────
    ax_demo = fig.add_subplot(gs[2, 2:])
    style(fig, ax_demo)

    sample = pd.read_csv("outputs/processed_study.csv").sample(800, random_state=7)
    for brand in brands:
        sub = sample[sample['brand'] == brand]
        ax_demo.scatter(sub['income_usd'], sub['age'],
                        color=BRAND_COLORS[brand], s=16, alpha=0.45,
                        label=brand, edgecolors='none')
    for brand in brands:
        sub = df[df['brand'] == brand]
        ax_demo.scatter(sub['income_usd'].mean(), sub['age'].mean(),
                        color=BRAND_COLORS[brand], s=200,
                        marker='D', edgecolors=C["white"],
                        linewidths=1.5, zorder=5)
        ax_demo.annotate(brand,
                         (sub['income_usd'].mean(), sub['age'].mean()),
                         xytext=(6, 4), textcoords='offset points',
                         fontsize=9, color=BRAND_COLORS[brand],
                         fontweight='bold')

    ax_demo.set_xlabel("Annual Income (USD)", color=C["sub"], fontsize=10)
    ax_demo.set_ylabel("Consumer Age", color=C["sub"], fontsize=10)
    ax_demo.set_title("Demographic Profile by Brand\n(diamonds = brand average)",
                      fontsize=12, fontweight='bold', color=C["text"], pad=8)
    ax_demo.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))
    ax_demo.legend(fontsize=9, framealpha=0.2, labelcolor=C["text"],
                   facecolor=C["panel"], edgecolor=C["border"])

    footer(fig)
    path = "outputs/chart1_architecture_dashboard.png"
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=C["bg"])
    plt.close(fig)
    print(f"  ✅ Chart 1 saved → {path}")


# =============================================================================
# CHART 2 — ML BRAND PREDICTOR + ARCHITECTURE DEEP DIVE
# =============================================================================

def chart_ml_and_architecture():
    df  = pd.read_csv("outputs/processed_study.csv")
    fi  = pd.read_csv("outputs/brand_prediction_importances.csv",
                      index_col=0).squeeze()
    arch = pd.read_csv("outputs/architecture_comparison.csv")

    fig = plt.figure(figsize=(18, 10), facecolor=C["bg"])
    fig.suptitle(
        "Brand Preference Prediction & Architecture Tradeoff Analysis",
        fontsize=20, fontweight="bold", color=C["text"], y=0.97)
    fig.text(0.5, 0.935,
             "What consumer traits predict brand choice · "
             "How architecture design tradeoffs define each brand's ceiling",
             ha='center', fontsize=11, color=C["sub"])

    gs = GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.35,
                  left=0.07, right=0.97, top=0.90, bottom=0.08)

    brands = ['Apple','Intel','AMD','Qualcomm']

    # ── A: Feature importances ────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    style(fig, ax1)

    fi_s  = fi.sort_values(ascending=True)
    fi_labels = {
        'income_usd':               'Annual Income',
        'ecosystem_importance':     'Ecosystem Importance to User',
        'performance_importance':   'Performance Priority',
        'loyalty_score':            'Brand Loyalty Score',
        'price_sensitivity':        'Price Sensitivity',
        'satisfaction_score':       'Overall Satisfaction',
        'age':                      'Consumer Age',
        'usage_enc':                'Primary Usage Type',
        'persona_enc':              'Consumer Persona',
    }
    fi_s.index = [fi_labels.get(i, i) for i in fi_s.index]
    ficols = [C["red"] if v >= fi.max()*0.70 else
              C["gold"] if v >= fi.max()*0.40 else C["teal"]
              for v in fi_s.values]

    hb = ax1.barh(fi_s.index, fi_s.values * 100,
                  color=ficols, edgecolor=C["bg"], height=0.6)
    for bar, val in zip(hb, fi_s.values):
        ax1.text(bar.get_width() + 0.15,
                 bar.get_y() + bar.get_height()/2,
                 f"{val*100:.1f}%", va='center', fontsize=10,
                 color=C["text"], fontweight='bold')
    ax1.set_title("What Consumer Traits Best Predict Brand Choice?\n"
                  "(Random Forest Feature Importances — Brand Preference Model)",
                  fontsize=12, fontweight='bold', color=C["text"], pad=8)
    ax1.set_xlabel("Importance (%)", color=C["sub"])
    ax1.tick_params(axis='y', labelsize=10, colors=C["text"])
    ax1.set_xlim(0, fi_s.values.max() * 125)

    r_p = mpatches.Patch(color=C["red"],  label='Dominant predictor (>70%)')
    g_p = mpatches.Patch(color=C["gold"], label='Strong predictor (40–70%)')
    t_p = mpatches.Patch(color=C["teal"], label='Supporting factor (<40%)')
    ax1.legend(handles=[r_p, g_p, t_p], fontsize=8.5, framealpha=0.2,
               labelcolor=C["text"], facecolor=C["panel"],
               edgecolor=C["border"], loc='lower right')

    # ── B: TDP vs IPC gain scatter ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    style(fig, ax2)

    for _, row in arch.iterrows():
        col = BRAND_COLORS[row['brand']]
        ax2.scatter(row['tdp_watts'], row['ipc_gain_pct'],
                    s=row['transistors_B'] * 18,
                    color=col, edgecolors=C["white"],
                    linewidths=1.5, zorder=3, alpha=0.9)
        ax2.annotate(row['brand'],
                     (row['tdp_watts'], row['ipc_gain_pct']),
                     xytext=(5, 5), textcoords='offset points',
                     fontsize=10, color=col, fontweight='bold')

    ax2.set_xlabel("TDP (Watts) — Power Envelope", color=C["sub"], fontsize=10)
    ax2.set_ylabel("IPC Gain vs Prior Gen (%)", color=C["sub"], fontsize=10)
    ax2.set_title("Efficiency Tradeoff\nPower vs Architecture Leap\n"
                  "(bubble = transistor count)",
                  fontsize=11, fontweight='bold', color=C["text"], pad=8)
    ax2.text(0.05, 0.92, "Top-left = most\nefficient gains",
             transform=ax2.transAxes, fontsize=8, color=C["sub"], va='top')

    # ── C: Architecture bar comparison ───────────────────────────────────
    ax3 = fig.add_subplot(gs[1, :2])
    style(fig, ax3)

    specs  = ['core_count','ipc_gain_pct','ai_tops','lifespan_yrs']
    labels = ['Core Count','IPC Gain (%)','AI TOPS','Lifespan (yrs)']
    scale  = [1, 1, 1, 5]   # scale lifespan for visibility
    x3  = np.arange(len(specs))
    w3  = 0.20
    o3  = [-1.5, -0.5, 0.5, 1.5]

    for j, brand in enumerate(brands):
        row  = arch[arch['brand'] == brand].iloc[0]
        vals = [row[s] * sc for s, sc in zip(specs, scale)]
        bars = ax3.bar(x3 + o3[j]*w3, vals, w3,
                       label=brand, color=BRAND_COLORS[brand],
                       edgecolor=C["bg"], alpha=0.88)
        for bar, orig_val in zip(bars, [row[s] for s in specs]):
            ax3.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.3,
                     f"{orig_val:.0f}", ha='center',
                     fontsize=7.5, color=BRAND_COLORS[brand],
                     fontweight='bold')

    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels, fontsize=10.5, color=C["text"])
    ax3.set_title("Silicon Architecture Metrics Compared — What Each Brand Invested In",
                  fontsize=12, fontweight='bold', color=C["text"], pad=8)
    ax3.legend(fontsize=9, framealpha=0.2, labelcolor=C["text"],
               facecolor=C["panel"], edgecolor=C["border"])
    ax3.text(0.99, 0.97, "* Lifespan scaled ×5 for visibility",
             transform=ax3.transAxes, ha='right', va='top',
             fontsize=7.5, color=C["sub"], style='italic')

    # ── D: Price vs satisfaction scatter ─────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    style(fig, ax4)

    sample = df.sample(600, random_state=99)
    for brand in brands:
        sub = sample[sample['brand'] == brand]
        ax4.scatter(sub['price_usd'], sub['satisfaction_score'],
                    color=BRAND_COLORS[brand], s=18, alpha=0.45,
                    label=brand, edgecolors='none')

    for brand in brands:
        sub  = df[df['brand'] == brand]
        brow = arch[arch['brand'] == brand].iloc[0]
        ax4.scatter(brow['price_usd'],
                    sub['satisfaction_score'].mean(),
                    color=BRAND_COLORS[brand], s=200,
                    marker='D', edgecolors=C["white"],
                    linewidths=1.5, zorder=5)
        ax4.annotate(brand,
                     (brow['price_usd'],
                      sub['satisfaction_score'].mean()),
                     xytext=(5, 4), textcoords='offset points',
                     fontsize=9, color=BRAND_COLORS[brand],
                     fontweight='bold')

    ax4.set_xlabel("Processor Price (USD MSRP)", color=C["sub"], fontsize=10)
    ax4.set_ylabel("Consumer Satisfaction (1–10)", color=C["sub"], fontsize=10)
    ax4.set_title("Price vs Satisfaction\n(diamonds = brand average)",
                  fontsize=11, fontweight='bold', color=C["text"], pad=8)
    ax4.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x,_: f"${x:,.0f}"))

    footer(fig)
    path = "outputs/chart2_ml_architecture.png"
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=C["bg"])
    plt.close(fig)
    print(f"  ✅ Chart 2 saved → {path}")


# =============================================================================
# RUN
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  PROCESSOR CORE DESIGN STUDY — GENERATING CHARTS")
    print("=" * 60 + "\n")
    chart_architecture_dashboard()
    chart_ml_and_architecture()
    print("\n  All charts saved to /outputs/\n")
