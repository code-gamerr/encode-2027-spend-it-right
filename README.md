# Spend It Right — AI-Native Creator Campaign Co-Pilot

**EnCode 2027 (IIT Guwahati) x Live2.ai · Team MedMxLabs (Arnav Singh, Scaler School of Technology)**

An AI-native decision co-pilot that turns a plain-English campaign goal and budget (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh"*) into a risk-adjusted, auditable creator spending plan — backed by a trained temporal performance model and three collaborating agents.

## Architecture (3 Specialist Agents Behind One Clear Answer)

1. **Trend Scout (Time-Series Forecasting)**: Weekly damped Holt linear-trend forecasting across 10 consumer verticals on historical pre-2019 posts to classify topics as *Rising*, *Peaking*, *Stable*, or *Cooling* with 4-week forward growth forecasts.
2. **Influencer Intel (Trained Quantile + Conformal ML Model)**: Three HistGradientBoostingRegressor quantile models (q=0.10, q=0.50, q=0.90) trained strictly on pre-2019 real Instagram posts (23,255 training posts), calibrated with Split Conformalized Quantile Regression (5,631 Nov-Dec 2018 posts) to produce honest 80% prediction intervals. Uses **only pre-post features** (zero future leakage; scrape-time follower counts excluded from the primary model and reported separately in ablation).
3. **Campaign Auditor (Anomaly Detection & Brand Fit)**: IsolationForest trained on pre-2019 behavioral signals (comment-to-like ratio, engagement spike ratio, post-to-post variance, ad saturation, giveaway rate) to flag numbers *worth checking* (never framed as accusations) and resolve conflicts transparently against Trend Scout and Influencer Intel.

## Real Data & Anonymization

- **Source**: Public Instagram influencer dataset `ishanayal16/influencer_data` on Hugging Face (Kim et al.).
- **Timestamps**: Decoded to exact UTC timestamps from Instagram's 64-bit Snowflake media IDs.
- **Privacy**: All 450 creator handles are irreversibly anonymized to `CR-001`–`CR-450`; raw captions and usernames are omitted from the repository.
- **Simulated Fields**: Creator fees in INR (₹25,000–₹6,50,000) and estimated views (8x engagement) are explicitly labeled as simulated.

## Empirical Evaluation (Held-Out Jan–May 2019 Real Posts, n = 8,336)

| Check | Metric | Result |
|---|---|---|
| **Check 1: Temporal Test** | Influencer Intel (Pre-Post Only, n=8,336) | **MAE 0.3254**, RMSE 0.4651, R2 0.9083, Spearman **0.9457**, MdAPE **22.33%** |
| **Check 2a: Recent Avg Baseline** | Creator 5-Post Rolling Avg (n=8,336) | MAE 0.3341, RMSE 0.4803, R2 0.9022, Spearman 0.9403, MdAPE 23.05% |
| **Check 2b: Zero-Shot LLM Baseline** | Llama-3.1-8B-Instruct vs Intel (n=100 slice) | LLM MAE **0.9898** (MdAPE 71.93%) vs Intel MAE **0.2493** (MdAPE **18.35%**) |
| **Check 3: 80% Confidence Calibration** | Raw Q10-Q90 -> Conformal CQR (n=8,336) | 74.06% -> **79.69%** empirical coverage (target: 80.0%) |
| **Check 4: Plan Backtest (₹10L)** | 5 Campaigns on Real 2019 Posts vs Most-Followed | **+30.3% avg real engagement lift** (0 flagged creators vs 3 in naive baseline) |

## Reproduce Locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_and_eval.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```