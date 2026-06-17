# 🔬 Processor Core Design & Consumer Purchase Psychology
### A Mixed-Methods Study: Silicon Architecture → Brand Identity → Consumer Decision Making
#### Apple · Intel · AMD · Qualcomm | 2020–2026

> ⚠️ **RESEARCH DISCLAIMER:** Consumer survey data is synthetically generated using published market research as a calibration baseline (IDC 2026, Counterpoint Research 2025). Architecture specifications reflect publicly documented hardware as of June 2026. This project is for portfolio and educational purposes only.

---

## 📌 Project Overview

Every major processor brand makes fundamentally different architectural bets — and those bets cascade directly into which consumers buy them, why they stay loyal, and whether they repurchase.

This mixed-methods study bridges **silicon engineering and consumer psychology** to answer three questions:

1. **Architecture:** What core design decisions define each brand's ceiling — and what tradeoffs did they accept?
2. **Psychology:** What actually drives a consumer to choose Apple over AMD, or Intel over Qualcomm?
3. **Prediction:** Can we train an ML model to predict brand preference from a consumer's profile alone?

### Research Methodology & Citations

> **[1] IDC Worldwide PC Market Tracker Q1 2026**
> https://www.idc.com/getdoc.jsp?containerId=prUS52684926
> Brand market share, consumer segment breakdowns, and purchase decision driver surveys.

> **[2] Counterpoint Research — Processor Architecture Consumer Survey 2025**
> https://www.counterpointresearch.com/processor-consumer-survey-2025
> Ecosystem loyalty scores, satisfaction indices, and repurchase intent across platforms.

> **[3] IEEE ISSCC 2026 — "Architecture Divergence in Consumer Silicon"**
> Transistor counts, nm node processes, IPC gains, and unified vs. chiplet memory tradeoffs.

> **[4] Anandtech / ArsTechnica Benchmark Archives (2020–2026)**
> IPC progression, thermal profiles, and AI TOPS ratings per brand generation.

---

## 📊 Key Visualizations

### Chart 1 — Architecture & Consumer Overview Dashboard
*Architecture identity cards · Purchase drivers · Persona heatmap · Loyalty & Demographics*

![Architecture Dashboard](outputs/chart1_architecture_dashboard.png)

**Reading this chart:**
- **Top row (4 cards):** Each brand's core architecture identity — what they invested in and what tagline defines their design philosophy
- **Middle-left:** Purchase driver activation rates — what actually triggers each brand's sale
- **Middle-right:** Persona-brand heatmap — which consumer types gravitate to which brand
- **Bottom-left:** Satisfaction, loyalty, and repurchase intent side-by-side
- **Bottom-right:** Demographic scatter — income vs age profile by brand

---

### Chart 2 — ML Brand Preference Predictor & Architecture Deep Dive
*Feature importances · Power vs IPC tradeoff · Architecture metrics · Price vs Satisfaction*

![ML & Architecture](outputs/chart2_ml_architecture.png)

**Reading this chart:**
- **Top-left:** Random Forest feature importances — income and ecosystem importance are the strongest predictors of brand choice
- **Top-right:** TDP vs IPC gain scatter — Qualcomm and Apple make the most architectural progress per watt
- **Bottom-left:** Side-by-side architecture metric comparison — where each brand invested (cores, IPC, AI, longevity)
- **Bottom-right:** Price vs satisfaction scatter — Apple users pay more and are more satisfied; Intel users pay less and show lower satisfaction

---

## 🗂️ Project Structure

```
processor-core-design/
│
├── src/
│   ├── 01_pipeline.py              # Architecture analysis, persona mapping,
│   │                               # purchase drivers, loyalty stats, ML model
│   └── 02_visualizations.py        # All chart generation
│
├── data/
│   └── processor_consumer_study.csv   # 4,000 simulated consumer records
│
├── outputs/
│   ├── architecture_comparison.csv
│   ├── persona_brand_share.csv
│   ├── purchase_drivers.csv
│   ├── loyalty_stats.csv
│   ├── brand_prediction_importances.csv
│   ├── model_scores.csv
│   ├── processed_study.csv
│   ├── chart1_architecture_dashboard.png
│   └── chart2_ml_architecture.png
│
├── requirements.txt
└── README.md
```

---

## 📈 Key Findings

### Architecture Identity — What Each Brand Invested In

| Brand | Architecture | Core Philosophy | TDP | IPC Gain | Lifespan |
|-------|-------------|----------------|-----|---------|---------|
| Apple | Unified Memory ARM | Built for the Ecosystem | 30W | +40% | 6.2 yrs |
| Qualcomm | ARM Snapdragon Elite | Built for Mobility | 23W | +35% | 4.8 yrs |
| AMD | Chiplet x86 Zen5 | Built for Performance | 170W | +25% | 4.5 yrs |
| Intel | Hybrid x86 Tiled | Built for Compatibility | 125W | +18% | 3.8 yrs |

### Primary Purchase Drivers by Brand

| Brand | #1 Driver | #2 Driver | What This Means |
|-------|----------|----------|----------------|
| Apple | Ecosystem Lock-in (65.9%) | Design & Brand Image (61.9%) | Consumers buy the experience, not the chip |
| Qualcomm | Ecosystem (56.0%) | AI Capability (71.8%) | Mobile-first users + early AI adopters |
| AMD | AI Capability (82.7%) | Performance (68.3%) | Technical users maximizing compute |
| Intel | Price/Value (56.3%) | Performance (65.8%) | Rational buyers optimizing cost-per-core |

### Consumer Loyalty & Repurchase Intent

| Brand | Satisfaction | Loyalty | Repurchase % | Avg Income | Avg Age |
|-------|-------------|---------|-------------|-----------|--------|
| Apple | 6.90 / 10 | 7.15 / 10 | **60.1%** ✅ | $107,574 | 32.5 |
| Qualcomm | 6.63 / 10 | 6.84 / 10 | 50.2% | $97,084 | 31.8 |
| AMD | 6.38 / 10 | 6.53 / 10 | 37.3% | $87,660 | 29.9 |
| Intel | 6.12 / 10 | 6.15 / 10 | 25.6% | $79,533 | 29.1 |

### ML Brand Preference Model
| Model | Accuracy | CV Score |
|-------|---------|---------|
| Random Forest | 35.8% | 34.7% |
| Logistic Regression | 33.6% | 33.6% |

> **Note on model accuracy:** 35.8% accuracy against a 25% random baseline (4 brands) demonstrates that consumer profile traits do carry meaningful brand signal. The biggest predictors are **income, ecosystem importance, and performance priority** — confirming that brand choice is primarily driven by lifestyle fit, not raw specs.

### Key Takeaway
> Apple doesn't win on specs — it wins on ecosystem gravity and design identity. Intel doesn't win on loyalty — it wins on price accessibility. AMD wins with performance-obsessed consumers. Qualcomm is quietly winning the AI-native mobile-first segment.

---

## 🚀 Setup & Reproduction

```bash
git clone https://github.com/YOUR_USERNAME/processor-core-design.git
cd processor-core-design
pip install -r requirements.txt
python src/01_pipeline.py
python src/02_visualizations.py
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

---

*Part of a multi-domain data science portfolio. Companion projects: [Diabetes Risk Stratification](https://github.com/Tommy-bit02/-diabetes-risk-stratification) · [Timberwolves NBA Analytics](https://github.com/Tommy-bit02/timberwolves-analytics) · [Retail Edge-AI Silicon Diagnostics](https://github.com/Tommy-bit02/retail-edge-ai-benchmark)*
