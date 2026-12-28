
import os, json, math, time, urllib.request
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = "/workspace/hackathon-r1/encode/repo"
DATA_PATH = os.path.join(REPO_DIR, "data", "posts_anonymized.csv")
ART_DIR = os.path.join(REPO_DIR, "artifacts")
CHART_DIR = os.path.join(ART_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

TOPICS = [
    "skincare_beauty", "fitness_wellness", "food_beverages", "fashion_style",
    "travel_lifestyle", "tech_gadgets", "home_decor", "parenting_family",
    "campus_career", "entertainment_pop", "general_lifestyle"
]
TOPIC_TO_ID = {t: i for i, t in enumerate(TOPICS)}

print("1. Loading anonymized real posts...", flush=True)
df = pd.read_csv(DATA_PATH)
df["dt"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values(["creator_id", "dt"]).reset_index(drop=True)
df["log_eng"] = np.log1p(df["total_engagement"].clip(lower=1.0))
df["log_likes"] = np.log1p(df["like_count"].clip(lower=1.0))
df["topic_id"] = df["topic"].map(TOPIC_TO_ID).fillna(len(TOPICS)-1).astype(int)

# ------------------------------------------------------------------
# 2. Strict Pre-Post Sequential Feature Engineering (Zero Leakage!)
# ------------------------------------------------------------------
print("2. Computing strictly pre-post rolling features...", flush=True)
n = len(df)
prev_mean_5 = np.zeros(n)
prev_std_5 = np.zeros(n)
prev_med_10 = np.zeros(n)
prev_mean_all = np.zeros(n)
prev_ema = np.zeros(n)
prev_momentum = np.zeros(n)
prev_count = np.zeros(n)
days_since_prev = np.zeros(n)
prev_c2l = np.zeros(n)
prev_spon_rate = np.zeros(n)
prev_topic_count = np.zeros(n)
prev_topic_lift = np.zeros(n)
prev_spon_lift = np.zeros(n)
prev_tut_lift = np.zeros(n)

global_prior = float(df[df["dt"] < "2018-11-01"]["log_eng"].median())

for cid, grp in df.groupby("creator_id", sort=False):
    idxs = grp.index.to_numpy()
    le = grp["log_eng"].to_numpy()
    dts = grp["dt"].astype("int64").to_numpy() / 1e9 / 86400.0
    likes = grp["like_count"].to_numpy(dtype=float)
    comms = grp["comment_count"].to_numpy(dtype=float)
    spons = grp["Sponsored"].to_numpy(dtype=int)
    tuts = grp["is_tutorial"].to_numpy(dtype=int)
    tops = grp["topic_id"].to_numpy(dtype=int)

    hist_le = []
    hist_c2l = []
    topic_hist = {}
    spon_hist = []
    org_hist = []
    tut_hist = []
    ema = global_prior

    for j, idx in enumerate(idxs):
        cnt = len(hist_le)
        prev_count[idx] = cnt
        if cnt == 0:
            prev_mean_5[idx] = global_prior
            prev_std_5[idx] = 0.65
            prev_med_10[idx] = global_prior
            prev_mean_all[idx] = global_prior
            prev_ema[idx] = global_prior
            prev_momentum[idx] = 0.0
            days_since_prev[idx] = 7.0
            prev_c2l[idx] = 0.02
            prev_spon_rate[idx] = 0.1
            prev_topic_count[idx] = 0
            prev_topic_lift[idx] = 0.0
            prev_spon_lift[idx] = 0.0
            prev_tut_lift[idx] = 0.0
        else:
            r5 = hist_le[-5:]
            r10 = hist_le[-10:]
            m5 = float(np.mean(r5))
            mall = float(np.mean(hist_le))
            prev_mean_5[idx] = m5
            prev_std_5[idx] = float(np.std(r5)) if len(r5) >= 2 else 0.45
            prev_med_10[idx] = float(np.median(r10))
            prev_mean_all[idx] = mall
            prev_ema[idx] = ema
            prev_momentum[idx] = m5 - mall
            days_since_prev[idx] = float(np.clip(dts[j] - dts[j-1], 0.01, 180.0))
            prev_c2l[idx] = float(np.median(hist_c2l[-10:]))
            prev_spon_rate[idx] = len(spon_hist) / cnt

            th = topic_hist.get(tops[j], [])
            prev_topic_count[idx] = len(th)
            # Shrinkage lift toward 0 when few topic posts
            prev_topic_lift[idx] = (float(np.mean(th)) - mall) * (len(th) / (len(th) + 3.0)) if th else 0.0
            if spon_hist and org_hist:
                prev_spon_lift[idx] = (float(np.mean(spon_hist)) - float(np.mean(org_hist))) * (len(spon_hist) / (len(spon_hist) + 3.0))
            if tut_hist:
                prev_tut_lift[idx] = (float(np.mean(tut_hist)) - mall) * (len(tut_hist) / (len(tut_hist) + 3.0))

        # Update history AFTER recording pre-post features
        val = float(le[j])
        hist_le.append(val)
        ema = val if cnt == 0 else (0.3 * val + 0.7 * ema)
        hist_c2l.append(comms[j] / max(likes[j], 1.0))
        topic_hist.setdefault(tops[j], []).append(val)
        if spons[j] == 1:
            spon_hist.append(val)
        else:
            org_hist.append(val)
        if tuts[j] == 1:
            tut_hist.append(val)

df["prev_mean_5"] = prev_mean_5
df["prev_std_5"] = prev_std_5
df["prev_med_10"] = prev_med_10
df["prev_mean_all"] = prev_mean_all
df["prev_ema"] = prev_ema
df["prev_momentum"] = prev_momentum
df["prev_count"] = prev_count
df["days_since_prev"] = days_since_prev
df["prev_c2l"] = prev_c2l
df["prev_spon_rate"] = prev_spon_rate
df["prev_topic_count"] = prev_topic_count
df["prev_topic_lift"] = prev_topic_lift
df["prev_spon_lift"] = prev_spon_lift
df["prev_tut_lift"] = prev_tut_lift
df["log_followers"] = np.log1p(df["Followers"].clip(lower=1.0))
df["log_following"] = np.log1p(df["Following"].clip(lower=0.0))

PRE_POST_FEATURES = [
    "prev_mean_5", "prev_std_5", "prev_med_10", "prev_mean_all",
    "prev_ema", "prev_momentum", "prev_count", "days_since_prev",
    "prev_c2l", "prev_spon_rate", "prev_topic_count", "prev_topic_lift",
    "prev_spon_lift", "prev_tut_lift",
    "Sponsored", "hashtag_count", "mention_count", "caption_len", "WC",
    "Valence", "Arousal", "Tone", "Authentic", "Clout", "Analytic", "Emoji",
    "is_tutorial", "is_giveaway", "has_promo_code", "has_question", "has_exclam",
    "dow", "hour", "topic_id"
]
ABLATION_FEATURES = PRE_POST_FEATURES + ["log_followers", "log_following"]

# Temporal splits: Train (<2018-11-01), Cal (2018-11-01..2018-12-31), Test (>=2019-01-01)
train_mask = (df["dt"] < "2018-11-01") & (df["prev_count"] >= 2)
cal_mask = (df["dt"] >= "2018-11-01") & (df["dt"] < "2019-01-01")
test_mask = df["dt"] >= "2019-01-01"

train_df = df[train_mask].copy()
cal_df = df[cal_mask].copy()
test_df = df[test_mask].copy()
print(f"Temporal split -> Train: {len(train_df)}, Cal: {len(cal_df)}, Test (2019+): {len(test_df)}", flush=True)

X_tr, y_tr = train_df[PRE_POST_FEATURES].fillna(0), train_df["log_eng"].to_numpy()
X_cal, y_cal = cal_df[PRE_POST_FEATURES].fillna(0), cal_df["log_eng"].to_numpy()
X_te, y_te = test_df[PRE_POST_FEATURES].fillna(0), test_df["log_eng"].to_numpy()

# ------------------------------------------------------------------
# 3. Train Influencer Intel Quantile Models + Conformal Calibration
# ------------------------------------------------------------------
print("3. Training Influencer Intel quantile models (q10, q50, q90)...", flush=True)
hgb_params = dict(
    max_iter=350, learning_rate=0.045, max_leaf_nodes=31,
    min_samples_leaf=30, l2_regularization=1.0, random_state=42,
    categorical_features=[PRE_POST_FEATURES.index("topic_id")]
)
m_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **hgb_params).fit(X_tr, y_tr)
m_q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **hgb_params).fit(X_tr, y_tr)
m_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **hgb_params).fit(X_tr, y_tr)

# Split Conformalized Quantile Regression (CQR) on Nov-Dec 2018 calibration set
cal_q10 = m_q10.predict(X_cal)
cal_q90 = m_q90.predict(X_cal)
cal_scores = np.maximum(cal_q10 - y_cal, y_cal - cal_q90)
alpha = 0.20
n_cal = len(cal_scores)
q_hat = float(np.quantile(cal_scores, min(1.0, math.ceil((1 - alpha) * (n_cal + 1)) / n_cal)))
print(f"Conformal calibration adjustment q_hat = {q_hat:.4f} (on n_cal={n_cal})", flush=True)

# Predictions on held-out 2019 test set
te_q50 = m_q50.predict(X_te)
te_q10_raw = m_q10.predict(X_te)
te_q90_raw = m_q90.predict(X_te)
te_q10_cal = te_q10_raw - q_hat
te_q90_cal = te_q90_raw + q_hat

# Ablation model WITH scrape-time follower counts
m_abl = HistGradientBoostingRegressor(
    loss="quantile", quantile=0.50, max_iter=350, learning_rate=0.045,
    max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, random_state=42,
    categorical_features=[ABLATION_FEATURES.index("topic_id")]
).fit(train_df[ABLATION_FEATURES].fillna(0), y_tr)
te_abl = m_abl.predict(test_df[ABLATION_FEATURES].fillna(0))

# Baseline 1: Creator's own recent 5-post rolling average
te_base_avg = test_df["prev_mean_5"].to_numpy()

def eval_preds(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    sp = float(spearmanr(y_true, y_pred).statistic)
    true_raw = np.expm1(y_true)
    pred_raw = np.expm1(np.clip(y_pred, 0, 18))
    mdape = float(np.median(np.abs(true_raw - pred_raw) / np.maximum(true_raw, 1.0)) * 100.0)
    return {"mae_log": round(mae, 4), "rmse_log": round(rmse, 4), "r2_log": round(r2, 4), "spearman": round(sp, 4), "mdape_pct": round(mdape, 2)}

m_intel = eval_preds(y_te, te_q50)
m_base1 = eval_preds(y_te, te_base_avg)
m_abl_res = eval_preds(y_te, te_abl)

raw_cov = float(np.mean((y_te >= te_q10_raw) & (y_te <= te_q90_raw)) * 100.0)
cal_cov = float(np.mean((y_te >= te_q10_cal) & (y_te <= te_q90_cal)) * 100.0)
cal_width = float(np.mean(te_q90_cal - te_q10_cal))

low_exp = test_df["prev_topic_count"].to_numpy() < 3
high_exp = ~low_exp
cov_low_exp = float(np.mean((y_te[low_exp] >= te_q10_cal[low_exp]) & (y_te[low_exp] <= te_q90_cal[low_exp])) * 100.0)
cov_high_exp = float(np.mean((y_te[high_exp] >= te_q10_cal[high_exp]) & (y_te[high_exp] <= te_q90_cal[high_exp])) * 100.0)
width_low_exp = float(np.mean(te_q90_cal[low_exp] - te_q10_cal[low_exp]))
width_high_exp = float(np.mean(te_q90_cal[high_exp] - te_q10_cal[high_exp]))

# Subgroup breakdown & honest failure analysis
spon_mask = test_df["Sponsored"].to_numpy() == 1
give_mask = test_df["is_giveaway"].to_numpy() == 1
subgroups = {
    "sponsored_posts": eval_preds(y_te[spon_mask], te_q50[spon_mask]),
    "organic_posts": eval_preds(y_te[~spon_mask], te_q50[~spon_mask]),
    "giveaway_posts": eval_preds(y_te[give_mask], te_q50[give_mask]) if give_mask.sum() >= 10 else None,
    "non_giveaway_posts": eval_preds(y_te[~give_mask], te_q50[~give_mask]),
}

print("Check 1 & 3 Results:")
print("  Influencer Intel (Pre-Post Only):", m_intel)
print("  Baseline 1 (Creator 5-Post Avg): ", m_base1)
print("  Ablation (+Scrape Followers):    ", m_abl_res)
print(f"  80% Interval Coverage: Raw={raw_cov:.2f}% -> Conformal Calibrated={cal_cov:.2f}% (width={cal_width:.3f})")
print(f"  Topic experience: <3 posts cov={cov_low_exp:.1f}% width={width_low_exp:.3f} | >=3 posts cov={cov_high_exp:.1f}% width={width_high_exp:.3f}")

# ------------------------------------------------------------------
# 4. Check 2b: REAL LLM Baseline on 150 Stratified Held-Out 2019 Posts
# ------------------------------------------------------------------
print("4. Running REAL LLM Baseline (Llama-3.1-8B-Instruct) on 150 held-out 2019 posts...", flush=True)
hf_token = os.environ.get("HF_WRITE_TOKEN", "")
rng = np.random.default_rng(123)
sample_idx = rng.choice(len(test_df), size=min(150, len(test_df)), replace=False)
sample_df = test_df.iloc[sample_idx].copy()
sample_y = y_te[sample_idx]
sample_intel = te_q50[sample_idx]
sample_avg = te_base_avg[sample_idx]

llm_preds = []
llm_ok = 0
for _, row in sample_df.iterrows():
    avg_eng = int(round(np.expm1(row["prev_mean_5"])))
    all_eng = int(round(np.expm1(row["prev_mean_all"])))
    prompt = (
        f"Predict the total engagement (likes + 5*comments) for an upcoming Instagram post.\n"
        f"- Creator recent 5-post avg engagement: {avg_eng}\n"
        f"- Creator historical avg engagement: {all_eng} (across {int(row['prev_count'])} prior posts)\n"
        f"- Engagement volatility (log std): {row['prev_std_5']:.2f}\n"
        f"- Topic: {row['topic']} (prior posts in topic: {int(row['prev_topic_count'])})\n"
        f"- Sponsored ad: {'Yes' if row['Sponsored']==1 else 'No'} | Tutorial/Guide: {'Yes' if row['is_tutorial']==1 else 'No'} | Giveaway: {'Yes' if row['is_giveaway']==1 else 'No'}\n"
        f"- Hashtags: {int(row['hashtag_count'])}, Mentions: {int(row['mention_count'])}, Words: {int(row['WC'])}, Days since last post: {row['days_since_prev']:.1f}\n"
        f"Reply with ONLY a single integer number for predicted total engagement, nothing else."
    )
    val = None
    if hf_token:
        try:
            body = json.dumps({
                "model": "meta-llama/Llama-3.1-8B-Instruct",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 12,
                "temperature": 0.0
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://router.huggingface.co/v1/chat/completions",
                data=body,
                headers={"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                j = json.loads(resp.read().decode("utf-8"))
                txt = j["choices"][0]["message"]["content"].strip().replace(",", "")
                import re
                m = re.search(r"\d+(?:\.\d+)?", txt)
                if m:
                    val = float(m.group(0))
                    llm_ok += 1
        except Exception:
            val = None
    llm_preds.append(np.log1p(max(val, 1.0)) if val is not None else np.nan)

llm_arr = np.array(llm_preds)
valid_llm = ~np.isnan(llm_arr)
print(f"  LLM responded validly on {llm_ok}/{len(sample_df)} posts", flush=True)
llm_comparison = {
    "n_posts": int(valid_llm.sum()),
    "llm_model": "meta-llama/Llama-3.1-8B-Instruct (zero-shot via HF Router)",
    "influencer_intel": eval_preds(sample_y[valid_llm], sample_intel[valid_llm]),
    "recent_avg_baseline": eval_preds(sample_y[valid_llm], sample_avg[valid_llm]),
    "llm_baseline": eval_preds(sample_y[valid_llm], llm_arr[valid_llm]) if valid_llm.sum() >= 10 else None
}
print("  LLM Slice Comparison:", json.dumps(llm_comparison, indent=2), flush=True)

# ------------------------------------------------------------------
# 5. Agent 1: Trend Scout (Weekly Time-Series Forecasting on Pre-2019)
# ------------------------------------------------------------------
print("5. Building Trend Scout weekly forecasts...", flush=True)
pre_df = df[df["dt"] < "2019-01-01"].copy()
post_df = df[df["dt"] >= "2019-01-01"].copy()
pre_df["week"] = pre_df["dt"].dt.to_period("W").apply(lambda r: r.start_time)
post_df["week"] = post_df["dt"].dt.to_period("W").apply(lambda r: r.start_time)

# Weekly normalized engagement share & velocity per topic (2018)
pre_2018 = pre_df[pre_df["dt"] >= "2018-01-01"]
trend_profiles = {}
for t in TOPICS:
    if t == "general_lifestyle":
        continue
    w_all = pre_2018.groupby("week")["total_engagement"].sum()
    w_t = pre_2018[pre_2018["topic"] == t].groupby("week")["total_engagement"].sum().reindex(w_all.index, fill_value=0.0)
    w_cnt = pre_2018[pre_2018["topic"] == t].groupby("week").size().reindex(w_all.index, fill_value=0)
    share = (w_t / np.maximum(w_all, 1.0)).to_numpy() * 100.0
    # Holt's damped linear trend smoothing
    level = share[0]
    trend = 0.0
    a, b, phi = 0.35, 0.15, 0.85
    for val in share[1:]:
        prev_l = level
        level = a * val + (1 - a) * (level + phi * trend)
        trend = b * (level - prev_l) + (1 - b) * phi * trend
    forecast_4w = max(0.05, level + sum(phi**h for h in range(1, 5)) * trend)
    recent_8w = float(np.mean(share[-8:]))
    prior_8w = float(np.mean(share[-16:-8])) if len(share) >= 16 else recent_8w
    growth_pct = float(((forecast_4w - recent_8w) / max(recent_8w, 0.1)) * 100.0)
    mom_pct = float(((recent_8w - prior_8w) / max(prior_8w, 0.1)) * 100.0)

    # Real 2019 Q1 share for honest backtest
    p_all = post_df["total_engagement"].sum()
    p_t = post_df[post_df["topic"] == t]["total_engagement"].sum()
    actual_2019_share = float((p_t / max(p_all, 1.0)) * 100.0)

    if growth_pct >= 8.0 or (mom_pct >= 12.0 and growth_pct >= 0):
        stage = "Rising"
    elif growth_pct <= -8.0 or mom_pct <= -12.0:
        stage = "Cooling"
    elif recent_8w > float(np.percentile(share, 80)) and abs(growth_pct) < 8.0:
        stage = "Peaking"
    else:
        stage = "Stable"

    trend_profiles[t] = {
        "topic": t,
        "recent_8w_share_pct": round(recent_8w, 2),
        "forecast_4w_share_pct": round(forecast_4w, 2),
        "forecast_growth_pct": round(growth_pct, 1),
        "momentum_8w_pct": round(mom_pct, 1),
        "actual_2019_share_pct": round(actual_2019_share, 2),
        "stage": stage,
        "weekly_posts_avg": round(float(np.mean(w_cnt[-8:])), 1),
        "sparkline_12w": [round(float(x), 2) for x in share[-12:]]
    }

# ------------------------------------------------------------------
# 6. Agent 3: Campaign Auditor (IsolationForest on Pre-2019 Creators)
# ------------------------------------------------------------------
print("6. Training Campaign Auditor IsolationForest on pre-2019 creator profiles...", flush=True)
creator_rows = []
def kollabkit_india_rate_inr(followers: int, primary_topic: str) -> int:
    """
    Documented 2026 India Instagram Feed Carousel Rate Card
    Source: KollabKit (Oct 23, 2026), https://kollabkit.com/blog/influencer-cost-per-post-india/
      1K-10K (Nano):     Rs 1,000 - Rs 3,000
      10K-50K (Micro):   Rs 3,000 - Rs 10,000
      50K-200K (Mid):    Rs 10,000 - Rs 30,000  (slope: Rs 133.3 / 1K)
      200K-500K (Macro): Rs 30,000 - Rs 70,000  (slope: Rs 133.3 / 1K)
      500K+ (Mega):      Rs 70,000 + Rs 133.3 per additional 1K followers (continuous slope from Macro tier)
    Niche adjustment (documented in source): +15% for Fashion & Beauty verticals.
    """
    f = float(max(followers, 1000))
    if f <= 10000:
        base = 1000.0 + (f - 1000.0) / 9000.0 * 2000.0
    elif f <= 50000:
        base = 3000.0 + (f - 10000.0) / 40000.0 * 7000.0
    elif f <= 200000:
        base = 10000.0 + (f - 50000.0) / 150000.0 * 20000.0
    elif f <= 500000:
        base = 30000.0 + (f - 200000.0) / 300000.0 * 40000.0
    else:
        base = 70000.0 + ((f - 500000.0) / 1000.0) * (40000.0 / 300.0)
    if primary_topic in ("skincare_beauty", "fashion_style"):
        base *= 1.15
    return int(max(1000, round(base / 500.0) * 500))


for cid, grp in pre_df.groupby("creator_id"):
    likes = grp["like_count"].to_numpy(dtype=float)
    comms = grp["comment_count"].to_numpy(dtype=float)
    eng = grp["total_engagement"].to_numpy(dtype=float)
    foll = float(grp["Followers"].iloc[0])
    med_eng = float(np.median(eng))
    mean_eng = float(np.mean(eng))
    c2l = float(np.median(comms / np.maximum(likes, 1.0)))
    spike_ratio = float(np.max(eng) / max(med_eng, 1.0))
    eng_cv = float(np.std(eng) / max(mean_eng, 1.0))
    like_to_foll = float(np.median(likes) / max(foll, 1.0))
    avg_hash = float(grp["hashtag_count"].mean())
    spon_rate = float(grp["Sponsored"].mean())
    give_rate = float(grp["is_giveaway"].mean())
    tut_rate = float(grp["is_tutorial"].mean())

    # Dominant topic
    non_gen = grp[grp["topic"] != "general_lifestyle"]["topic"]
    primary_topic = non_gen.value_counts().index[0] if len(non_gen) > 0 else "general_lifestyle"
    topic_dist = (grp["topic"].value_counts(normalize=True)).to_dict()
    topic_counts = grp["topic"].value_counts().to_dict()

    # Cited KollabKit 2026 India Instagram rate card
    # https://kollabkit.com/blog/influencer-cost-per-post-india/
    fee_inr = kollabkit_india_rate_inr(int(foll), primary_topic)

    # Tier label
    if foll < 25000:
        tier = "Micro"
    elif foll < 100000:
        tier = "Mid-Tier"
    elif foll < 500000:
        tier = "Macro"
    else:
        tier = "Mega"

    # Last-known pre-2019 state for live inference on "Today = 2019-01-01"
    last = grp.iloc[-1]
    r5_le = grp["log_eng"].iloc[-5:].to_numpy()
    r10_le = grp["log_eng"].iloc[-10:].to_numpy()
    all_le = grp["log_eng"].to_numpy()
    ema_val = float(all_le[0])
    for v in all_le[1:]:
        ema_val = 0.3 * float(v) + 0.7 * ema_val

    spon_le = grp[grp["Sponsored"] == 1]["log_eng"].to_numpy()
    org_le = grp[grp["Sponsored"] == 0]["log_eng"].to_numpy()
    tut_le = grp[grp["is_tutorial"] == 1]["log_eng"].to_numpy()

    spon_lift = float((np.mean(spon_le) - np.mean(org_le)) * (len(spon_le)/(len(spon_le)+3.0))) if (len(spon_le)>0 and len(org_le)>0) else 0.0
    tut_lift = float((np.mean(tut_le) - np.mean(all_le)) * (len(tut_le)/(len(tut_le)+3.0))) if len(tut_le)>0 else 0.0

    # Real 2019 held-out outcomes (ONLY for offline Check 4 backtest, never exposed to optimizer!)
    p2019 = post_df[post_df["creator_id"] == cid]
    real_2019_mean_eng = float(p2019["total_engagement"].mean()) if len(p2019) > 0 else med_eng
    real_2019_med_eng = float(p2019["total_engagement"].median()) if len(p2019) > 0 else med_eng
    real_2019_likes = float(p2019["like_count"].mean()) if len(p2019) > 0 else float(np.median(likes))
    real_2019_posts = int(len(p2019))

    creator_rows.append({
        "creator_id": cid,
        "primary_topic": primary_topic,
        "category": str(grp["Category"].iloc[0]),
        "tier": tier,
        "followers": int(foll),
        "following": int(grp["Following"].iloc[0]),
        "n_pre_posts": int(len(grp)),
        "fee_inr": fee_inr,
        "med_eng": round(med_eng, 1),
        "mean_eng": round(mean_eng, 1),
        "c2l_ratio": round(c2l, 4),
        "spike_ratio": round(spike_ratio, 2),
        "eng_cv": round(eng_cv, 3),
        "like_to_foll": round(like_to_foll, 4),
        "avg_hashtags": round(avg_hash, 1),
        "sponsored_rate": round(spon_rate, 3),
        "giveaway_rate": round(give_rate, 3),
        "tutorial_rate": round(tut_rate, 3),
        "avg_wc": round(float(grp["WC"].mean()), 1),
        "avg_valence": round(float(grp["Valence"].mean()), 3),
        "avg_arousal": round(float(grp["Arousal"].mean()), 3),
        "avg_tone": round(float(grp["Tone"].mean()), 2),
        "avg_authentic": round(float(grp["Authentic"].mean()), 2),
        "avg_clout": round(float(grp["Clout"].mean()), 2),
        "avg_analytic": round(float(grp["Analytic"].mean()), 2),
        "avg_emoji": round(float(grp["Emoji"].mean()), 2),
        "prev_mean_5": float(np.mean(r5_le)),
        "prev_std_5": float(np.std(r5_le)) if len(r5_le) >= 2 else 0.45,
        "prev_med_10": float(np.median(r10_le)),
        "prev_mean_all": float(np.mean(all_le)),
        "prev_ema": ema_val,
        "prev_momentum": float(np.mean(r5_le) - np.mean(all_le)),
        "prev_spon_lift": spon_lift,
        "prev_tut_lift": tut_lift,
        "topic_counts": {k: int(v) for k, v in topic_counts.items()},
        "topic_share": {k: round(float(v), 3) for k, v in topic_dist.items()},
        "real_2019_mean_eng": round(real_2019_mean_eng, 1),
        "real_2019_med_eng": round(real_2019_med_eng, 1),
        "real_2019_likes": round(real_2019_likes, 1),
        "real_2019_posts": real_2019_posts,
    })

cdf = pd.DataFrame(creator_rows)
AUDIT_FEATS = ["c2l_ratio", "spike_ratio", "eng_cv", "like_to_foll", "avg_hashtags", "sponsored_rate", "giveaway_rate"]
iso = IsolationForest(contamination=0.14, random_state=42).fit(cdf[AUDIT_FEATS].fillna(0))
audit_scores = iso.decision_function(cdf[AUDIT_FEATS].fillna(0))  # lower = more anomalous
cdf["audit_score"] = np.round(audit_scores, 4)

med_c2l = float(cdf["c2l_ratio"].median())
p85_spike = float(cdf["spike_ratio"].quantile(0.85))
p85_cv = float(cdf["eng_cv"].quantile(0.85))
p85_spon = float(cdf["sponsored_rate"].quantile(0.85))

statuses, notes_list = [], []
for _, r in cdf.iterrows():
    reasons = []
    if r["c2l_ratio"] < med_c2l * 0.35:
        reasons.append(f"Low comment-to-like ratio ({r['c2l_ratio']:.3f} vs {med_c2l:.3f} peer median) — worth verifying audience authenticity")
    if r["spike_ratio"] > p85_spike:
        reasons.append(f"High engagement spike ({r['spike_ratio']:.1f}x median) — check whether past peaks were giveaways or boosted posts")
    if r["eng_cv"] > p85_cv:
        reasons.append(f"Erratic post-to-post variance (CV={r['eng_cv']:.2f}) — reach is less predictable")
    if r["sponsored_rate"] > 0.35:
        reasons.append(f"Heavy ad saturation ({r['sponsored_rate']*100:.0f}% sponsored posts) — audience may tune out ads")
    if r["giveaway_rate"] > 0.15:
        reasons.append(f"Frequent giveaway posts ({r['giveaway_rate']*100:.0f}%) — engagement may be contest-driven")

    if r["audit_score"] < -0.04 or len(reasons) >= 2:
        st = "Flagged"
    elif r["audit_score"] < 0.03 or len(reasons) == 1:
        st = "Verify"
    else:
        st = "Clear"
    if not reasons:
        reasons.append("Consistent organic engagement, normal comment-to-like ratio, and balanced sponsored cadence")
    statuses.append(st)
    notes_list.append(reasons)

cdf["audit_status"] = statuses
cdf["audit_notes"] = notes_list
print("Audit status counts:", cdf["audit_status"].value_counts().to_dict(), flush=True)

# ------------------------------------------------------------------
# 7. Check 4: Backtest the Spending Plan on REAL 2019 Held-Out Posts
# ------------------------------------------------------------------
print("7. Running Check 4: Campaign Plan Backtest on REAL 2019 held-out posts...", flush=True)

def predict_creator_for_topic(row, target_topic, is_tutorial=0):
    t_id = TOPIC_TO_ID.get(target_topic, len(TOPICS)-1)
    t_cnt = row["topic_counts"].get(target_topic, 0)
    t_share = row["topic_share"].get(target_topic, 0.0)
    feat = pd.DataFrame([{
        "prev_mean_5": row["prev_mean_5"],
        "prev_std_5": row["prev_std_5"],
        "prev_med_10": row["prev_med_10"],
        "prev_mean_all": row["prev_mean_all"],
        "prev_ema": row["prev_ema"],
        "prev_momentum": row["prev_momentum"],
        "prev_count": row["n_pre_posts"],
        "days_since_prev": 4.0,
        "prev_c2l": row["c2l_ratio"],
        "prev_spon_rate": row["sponsored_rate"],
        "prev_topic_count": t_cnt,
        "prev_topic_lift": 0.08 * t_share,
        "prev_spon_lift": row["prev_spon_lift"],
        "prev_tut_lift": row["prev_tut_lift"],
        "Sponsored": 1,
        "hashtag_count": min(row["avg_hashtags"], 12.0),
        "mention_count": 2.0,
        "caption_len": max(row["avg_wc"] * 5.5, 120.0),
        "WC": row["avg_wc"],
        "Valence": row["avg_valence"],
        "Arousal": row["avg_arousal"],
        "Tone": row["avg_tone"],
        "Authentic": row["avg_authentic"],
        "Clout": row["avg_clout"],
        "Analytic": row["avg_analytic"],
        "Emoji": row["avg_emoji"],
        "is_tutorial": is_tutorial,
        "is_giveaway": 0,
        "has_promo_code": 1,
        "has_question": 1,
        "has_exclam": 1,
        "dow": 2,
        "hour": 14,
        "topic_id": t_id,
    }])[PRE_POST_FEATURES]
    p50 = float(m_q50.predict(feat)[0])
    p10 = float(m_q10.predict(feat)[0]) - q_hat
    p90 = float(m_q90.predict(feat)[0]) + q_hat
    return float(np.expm1(p50)), float(np.expm1(max(p10, 0.0))), float(np.expm1(min(p90, 16.0))), p90 - p10

BACKTEST_CAMPAIGNS = [
    {"name": "College Sunscreen Launch", "topic": "skincare_beauty", "budget": 1000000},
    {"name": "Plant Protein & Gym Line", "topic": "fitness_wellness", "budget": 1000000},
    {"name": "Healthy Campus Snacks", "topic": "food_beverages", "budget": 1000000},
    {"name": "Student Audio & Tech", "topic": "tech_gadgets", "budget": 1000000},
    {"name": "Sustainable Streetwear", "topic": "fashion_style", "budget": 1000000},
]

backtest_results = []
for camp in BACKTEST_CAMPAIGNS:
    t = camp["topic"]
    B = camp["budget"]
    pool = cdf[(cdf["primary_topic"] == t) | (cdf["topic_share"].apply(lambda d: d.get(t, 0) >= 0.12))].copy()
    if len(pool) < 15:
        pool = cdf.copy()

    # Score each creator with our 3-agent system (strictly pre-2019 info!)
    scored = []
    for _, r in pool.iterrows():
        p50, p10, p90, width = predict_creator_for_topic(r, t, is_tutorial=1)
        fit = 0.5 + 0.5 * min(1.0, r["topic_share"].get(t, 0.0) * 2.5)
        audit_mult = 1.0 if r["audit_status"] == "Clear" else (0.78 if r["audit_status"] == "Verify" else 0.35)
        risk_adj_eng = (0.65 * p50 + 0.35 * p10) * fit * audit_mult
        roi = risk_adj_eng / r["fee_inr"]
        max_posts = 2 if r["audit_status"] == "Clear" else (1 if r["audit_status"] == "Verify" else 0)
        scored.append({
            "creator_id": r["creator_id"],
            "fee": int(r["fee_inr"]),
            "followers": int(r["followers"]),
            "audit_status": r["audit_status"],
            "p50": p50, "roi": roi, "max_posts": max_posts,
            "real_2019_eng": float(r["real_2019_mean_eng"]),
            "recent_avg_eng": float(np.expm1(r["prev_mean_5"])),
        })

    # Strategy 1: Spend It Right (3-Agent Co-Pilot)
    rem = B
    our_real_eng = 0.0
    our_spend = 0
    our_flagged = 0
    for item in sorted(scored, key=lambda x: x["roi"], reverse=True):
        if item["max_posts"] == 0:
            continue
        posts = min(item["max_posts"], rem // item["fee"])
        if posts > 0:
            our_spend += posts * item["fee"]
            rem -= posts * item["fee"]
            our_real_eng += posts * item["real_2019_eng"]
            if item["audit_status"] == "Flagged":
                our_flagged += 1

    # Strategy 2: Most-Followed Creators Baseline (same ₹10,00,000 budget!)
    rem_f = B
    foll_real_eng = 0.0
    foll_spend = 0
    foll_flagged = 0
    for item in sorted(scored, key=lambda x: x["followers"], reverse=True):
        posts = min(2, rem_f // item["fee"])
        if posts > 0:
            foll_spend += posts * item["fee"]
            rem_f -= posts * item["fee"]
            foll_real_eng += posts * item["real_2019_eng"]
            if item["audit_status"] == "Flagged":
                foll_flagged += 1

    lift_pct = ((our_real_eng - foll_real_eng) / max(foll_real_eng, 1.0)) * 100.0
    backtest_results.append({
        "campaign": camp["name"],
        "topic": t,
        "budget_inr": B,
        "spend_it_right_spend": our_spend,
        "spend_it_right_real_2019_eng": round(our_real_eng, 0),
        "most_followed_spend": foll_spend,
        "most_followed_real_2019_eng": round(foll_real_eng, 0),
        "real_lift_vs_most_followed_pct": round(lift_pct, 1),
        "our_flagged_creators": our_flagged,
        "most_followed_flagged_creators": foll_flagged,
    })

avg_lift = float(np.mean([b["real_lift_vs_most_followed_pct"] for b in backtest_results]))
print("Check 4 Plan Backtest (Real 2019 Held-Out Engagement):")
for b in backtest_results:
    print(f"  {b['campaign']}: Ours={b['spend_it_right_real_2019_eng']:,.0f} vs MostFollowed={b['most_followed_real_2019_eng']:,.0f} ({b['real_lift_vs_most_followed_pct']:+.1f}%)")
print(f"  Average real 2019 engagement lift vs Most-Followed: {avg_lift:+.1f}%", flush=True)

# ------------------------------------------------------------------
# 8. Save Models, Artifacts, Creator Profiles & Publication Charts
# ------------------------------------------------------------------
joblib.dump({"q50": m_q50, "q10": m_q10, "q90": m_q90, "q_hat": q_hat, "features": PRE_POST_FEATURES, "topics": TOPICS}, os.path.join(ART_DIR, "influencer_intel_model.joblib"))
joblib.dump({"iso": iso, "features": AUDIT_FEATS}, os.path.join(ART_DIR, "campaign_auditor_model.joblib"))

with open(os.path.join(ART_DIR, "trend_scout.json"), "w") as f:
    json.dump(trend_profiles, f, indent=2)

with open(os.path.join(ART_DIR, "creator_profiles.json"), "w") as f:
    json.dump(cdf.to_dict(orient="records"), f)

eval_summary = {
    "dataset": {
        "source": "ishanayal16/influencer_data (Hugging Face, public Instagram influencer posts)",
        "total_posts": int(len(df)),
        "unique_creators": int(df["creator_id"].nunique()),
        "train_posts": int(len(train_df)),
        "cal_posts": int(len(cal_df)),
        "test_posts_2019": int(len(test_df)),
        "split_date": "2019-01-01",
        "scrape_time_disclosure": "Followers, Following, and Posts were recorded at scrape time; primary model excludes them completely. Ablation with Followers is reported separately."
    },
    "check1_temporal_test": {
        "influencer_intel_pre_post_only": m_intel,
        "ablation_with_scrape_followers": m_abl_res,
        "subgroups": subgroups,
    },
    "check2_baselines": {
        "full_test_8336": {
            "influencer_intel": m_intel,
            "creator_recent_5_avg": m_base1,
        },
        "llm_150_slice": llm_comparison,
    },
    "check3_confidence_calibration": {
        "target_coverage_pct": 80.0,
        "raw_quantile_coverage_pct": round(raw_cov, 2),
        "conformal_calibrated_coverage_pct": round(cal_cov, 2),
        "conformal_q_hat": round(q_hat, 4),
        "avg_log_interval_width": round(cal_width, 3),
        "low_topic_exp_lt3": {"coverage_pct": round(cov_low_exp, 2), "avg_width": round(width_low_exp, 3)},
        "high_topic_exp_ge3": {"coverage_pct": round(cov_high_exp, 2), "avg_width": round(width_high_exp, 3)},
    },
    "check4_plan_backtest_2019": {
        "campaigns": backtest_results,
        "avg_real_lift_vs_most_followed_pct": round(avg_lift, 1),
        "pricing_note": "Creator fees in INR use the KollabKit 2026 India Instagram rate card (https://kollabkit.com/blog/influencer-cost-per-post-india/). All engagement outcomes are REAL 2019 held-out posts. This initial backtest reports raw total engagement; scripts/update_rate_card.py produces the final per-rupee efficiency results and also reports raw lift.",
    }
}
with open(os.path.join(ART_DIR, "eval_metrics.json"), "w") as f:
    json.dump(eval_summary, f, indent=2)

# Generate clean publication charts for the PDF report
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})

# Chart 1: Model vs Baselines (MAE & Spearman on 150-post LLM slice + full test)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), dpi=200)
models_lbl = ["Influencer Intel\n(Trained HGB)", "Creator Recent\n5-Post Avg", "Llama-3.1-8B\n(Zero-Shot LLM)"]
maes = [
    llm_comparison["influencer_intel"]["mae_log"],
    llm_comparison["recent_avg_baseline"]["mae_log"],
    llm_comparison["llm_baseline"]["mae_log"] if llm_comparison["llm_baseline"] else 0
]
colors = ["#0F766E", "#64748B", "#D97706"]
bars = axes[0].bar(models_lbl, maes, color=colors, width=0.55)
axes[0].set_title("Check 2: Log-Engagement MAE (Lower is Better)", fontsize=10, fontweight="bold", color="#0F172A")
axes[0].set_ylabel("MAE on log1p(engagement)", fontsize=9)
axes[0].set_ylim(0, max(maes) * 1.25)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(bars, maes):
    axes[0].text(b.get_x() + b.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

# Chart 1b: 80% Confidence Interval Calibration
cal_lbls = ["Target\n(80%)", "Raw Q10-Q90\n(Uncalibrated)", "Conformal CQR\n(Calibrated)", "<3 Topic Posts\n(Calibrated)", ">=3 Topic Posts\n(Calibrated)"]
cal_vals = [80.0, raw_cov, cal_cov, cov_low_exp, cov_high_exp]
cal_cols = ["#94A3B8", "#F59E0B", "#0F766E", "#0284C7", "#0D9488"]
b2 = axes[1].bar(cal_lbls, cal_vals, color=cal_cols, width=0.58)
axes[1].axhline(80.0, color="#DC2626", linestyle="--", linewidth=1.2, label="80% Target")
axes[1].set_title("Check 3: 80% Prediction Interval Coverage (2019 Test)", fontsize=10, fontweight="bold", color="#0F172A")
axes[1].set_ylabel("Empirical Coverage (%)", fontsize=9)
axes[1].set_ylim(50, 95)
axes[1].tick_params(axis="x", labelsize=7.5)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(b2, cal_vals):
    axes[1].text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "model_eval_calibration.png"), bbox_inches="tight")
plt.close()

# Chart 2: Check 4 Plan Backtest on Real 2019 Posts
fig, ax = plt.subplots(figsize=(9.2, 3.2), dpi=200)
x = np.arange(len(backtest_results))
w = 0.36
our_vals = [b["spend_it_right_real_2019_eng"] / 1000.0 for b in backtest_results]
foll_vals = [b["most_followed_real_2019_eng"] / 1000.0 for b in backtest_results]
names = [b["campaign"].replace(" ", "\n", 1) for b in backtest_results]
b1 = ax.bar(x - w/2, our_vals, w, label="Spend It Right (3-Agent Co-Pilot)", color="#0F766E")
b2 = ax.bar(x + w/2, foll_vals, w, label="Most-Followed Creators Baseline", color="#94A3B8")
ax.set_title("Check 4: Realized 2019 Engagement per ₹10,00,000 Campaign Budget (Held-Out Future Posts)", fontsize=10, fontweight="bold", color="#0F172A")
ax.set_ylabel("Realized 2019 Engagement (Thousands)", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8.5)
ax.legend(frameon=False, fontsize=8.5)
ax.grid(axis="y", linestyle="--", alpha=0.4)
for bar, b in zip(b1, backtest_results):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(our_vals)*0.02, f"{b['real_lift_vs_most_followed_pct']:+.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F766E")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "plan_backtest_2019.png"), bbox_inches="tight")
plt.close()

print("ALL DONE! Artifacts saved to", ART_DIR, flush=True)
