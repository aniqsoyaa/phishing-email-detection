# Phishing Email Detection Using Random Forest & Feature Analysis

**Author:** Aniq Mustaqim Bin Mohamad Zaki — Final Year Project, B.Sc. (Hons.) Information Systems (Intelligent Systems Engineering), UiTM Kedah (Dec 2026)  
**Tech Stack:** Python · Apache Spark (PySpark SQL) · Scikit-learn (Random Forest) · XGBoost · Streamlit · Joblib

---

## 1. Executive Summary

Phishing attacks increasingly combine social-engineering text with obfuscated URLs — or omit links entirely to bypass URL-only filters. This end-to-end system cleans **60,000 raw emails** in **PySpark SQL**, engineers **31 structured features** (13 URL-based, 10 email-based, and 8 link-free phishing indicators), trains a **Random Forest** classifier with **Out-of-Bag (OOB) calibrated risk bands**, and deploys an interactive **4-page Streamlit web application** with drag-and-drop Gmail `.eml` parsing and `SPF`/`DKIM`/`DMARC` header inspection.

### Headline Results (10,692 Unseen Test Emails)

| Metric | Proposed Random Forest (31 Features) |
|---|---:|
| **Accuracy** | **96.08%** *(5-fold CV: 95.96% ± 0.17%)* |
| **Precision** | **97.64%** *(only 126 false alarms out of 5,184 legitimate emails)* |
| **Recall** | **94.68%** *(5,215 of 5,508 phishing emails caught)* |
| **F1-Score** | **96.14%** |
| **ROC-AUC** | **99.08%** |

---

## 2. Live Application Preview (Streamlit)

| Dashboard Overview | Email Analysis & Risk Verdict | Reports & Model Diagnostics |
| :---: | :---: | :---: |
| ![Dashboard](docs/images/app_dashboard.png) | ![Analyze Email](docs/images/app_analyze_result.png) | ![Reports](docs/images/app_reports.png) |

**Key Application Capabilities (`app.py`):**
* **Manual Input & Quick Sample Testing:** Test legitimate, credential-harvesting, and URL-based phishing emails in one click.
* **Drag-and-Drop `.eml` Parsing (`email_parser.py`):** Automatically extracts subject, body, embedded URLs, and inspects `SPF`, `DKIM`, and `DMARC` authentication headers.
* **Calibrated Risk Bands (`risk_levels.py`):** Translates model probability into operational tiers — **Low Risk (<20%)**, **Medium Risk (20%–61%)**, and **High Risk (≥61%)** — backed by OOB calibration on 42,768 training emails.
* **Explainable Warning Signs & CSV Export:** Highlights concrete red flags found in the email and exports session history to CSV.

---

## 3. Model Comparison & Feature Engineering

All models were evaluated on the exact same stratified 80:20 hold-out split (**42,768 train / 10,692 test**) from the deduplicated **53,460-email** dataset (`AVN_Basic.csv`):

| Model | Features | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 31 | 82.30% | 89.03% | 74.85% | 81.33% | 90.63% |
| Decision Tree | 31 | 94.05% | 94.55% | 93.86% | 94.21% | 94.08% |
| XGBoost | 31 | 95.97% | 97.04% | 95.08% | 96.05% | 99.19% |
| Random Forest (Baseline) | 23 | 95.86% | 97.54% | 94.34% | 95.91% | 99.07% |
| **Random Forest (Proposed)** | **31** | **96.08%** | **97.64%** | **94.68%** | **96.14%** | **99.08%** |

* **Ablation Study (Link-Free Emails — 39.0% of dataset):** Adding the 8 link-free indicators improved link-free email accuracy by **+0.52 pp** (92.86% → 93.38%) and recall by **+0.78 pp** (90.74% → 91.52%).
* **PySpark ↔ Python Parity (`test_parity.py`):** Verified exact numerical parity across all 31 features between distributed PySpark SQL batch extraction and single-email pure-Python inference (allowing the Streamlit app to run without requiring Spark/Java at inference time).

| Model Comparison | Confusion Matrix | Top Feature Importances |
| :---: | :---: | :---: |
| ![Model Comparison](chapter4_figures/fig_4_4_model_comparison.png) | ![Confusion Matrix](chapter4_figures/fig_4_3_confusion_matrix.png) | ![Feature Importance](chapter4_figures/fig_4_5_feature_importance.png) |

### OOB-Calibrated Operational Risk Bands (`model/risk_bands.json`)

| Risk Band | Probability Cutoff | Share of Test Set | Actual Phishing Rate |
|---|---:|---:|---:|
| **Low Risk** | `< 20%` | 44.5% (4,755 emails) | **2.3%** |
| **Medium Risk** | `20% – 61%` | 6.8% (729 emails) | **36.4%** |
| **High Risk** | `≥ 61%` | 48.7% (5,208 emails) | **98.5%** |

---

## 4. Quick Start (Run the App Immediately)

The pre-trained Random Forest model (`model/random_forest_model.pkl`) and calibration artifacts are included, so you can launch the web app **immediately** without downloading the 93 MB dataset or installing Spark:

```bash
git clone https://github.com/YOUR_USERNAME/phishing-email-detection.git
cd phishing-email-detection
pip install -r requirements.txt
streamlit run app.py
```

### Reproducing Full Training & Evaluation (Optional)
1. Download the **AVN Phishing Email Classification Dataset** (`AVN_Basic.csv`) from Kaggle and place it in `dataset/AVN_Basic.csv`.
2. Run the full PySpark feature extraction + Random Forest training pipeline:
   ```bash
   python train_model.py
   python baseline_models.py
   python calibrate_risk_bands.py
   python test_parity.py
   ```

---

## 5. Repository Structure

```text
phishing-email-detection/
├── app.py                        # 4-page interactive Streamlit dashboard
├── dashboard_extras.py           # Model comparison & reporting views
├── email_parser.py               # .eml parser with SPF/DKIM/DMARC inspection
├── feature_extraction.py         # 31-feature PySpark SQL + pure-Python engine
├── risk_levels.py                # OOB risk-band scoring & warning indicators
├── train_model.py                # Full PySpark cleaning & Random Forest training
├── baseline_models.py            # Logistic Regression, Decision Tree & XGBoost baselines
├── calibrate_risk_bands.py       # Out-of-Bag probability threshold calibration
├── chapter4_evidence.py          # Generates evaluation figures & error analysis
├── test_parity.py                # Automated PySpark vs. Python parity verification
├── model/                        # Trained Random Forest model, metrics & risk_bands.json
├── chapter4_figures/             # Evaluation charts (confusion matrix, importance, comparison)
├── docs/images/                  # Live Streamlit app screenshots
└── requirements.txt
```
