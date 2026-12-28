
import os, re, json, time, urllib.request
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = "/workspace/hackathon-r1/encode/repo"
DATA_PATH = os.path.join(REPO_DIR, "data", "posts_anonymized.csv")
ART_DIR = os.path.join(REPO_DIR, "artifacts")
CHART_DIR = os.path.join(ART_DIR, "charts")

bundle = joblib.load(os.path.join(ART_DIR, "influencer_intel_model.joblib"))
m_q50 = bundle["q50"]
PRE_POST_FEATURES = bundle["features"]
TOPICS = bundle["topics"]
TOPIC_TO_ID = {t: i for i, t in enumerate(TOPICS)}

df = pd.read_csv(DATA_PATH)
df["dt"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values(["creator_id", "dt"]).reset_index(drop=True)
df["log_eng"] = np.log1p(df["total_engagement"].clip(lower=1.0))
df["topic_id"] = df["topic"].map(TOPIC_TO_ID).fillna(len(TOPICS)-1).astype(int)

# Recompute pre-post features cleanly (same logic)
n = len(df)
cols = {k: np.zeros(n) for k in [
    "prev_mean_5", "prev_std_5", "prev_med_10", "prev_mean_all", "prev_ema",
    "prev_momentum", "prev_count", "days_since_prev", "prev_c2l",
    "prev_spon_rate", "prev_topic_count", "prev_topic_lift", "prev_spon_lift", "prev_tut_lift"
]}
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
    hist_le, hist_c2l, topic_hist, spon_hist, org_hist, tut_hist = [], [], {}, [], [], []
    ema = global_prior
    for j, idx in enumerate(idxs):
        cnt = len(hist_le)
        cols["prev_count"][idx] = cnt
        if cnt == 0:
            for k in ["prev_mean_5", "prev_med_10", "prev_mean_all", "prev_ema"]:
                cols[k][idx] = global_prior
            cols["prev_std_5"][idx] = 0.65
            cols["days_since_prev"][idx] = 7.0
            cols["prev_c2l"][idx] = 0.02
            cols["prev_spon_rate"][idx] = 0.1
        else:
            r5, r10 = hist_le[-5:], hist_le[-10:]
            m5, mall = float(np.mean(r5)), float(np.mean(hist_le))
            cols["prev_mean_5"][idx] = m5
            cols["prev_std_5"][idx] = float(np.std(r5)) if len(r5) >= 2 else 0.45
            cols["prev_med_10"][idx] = float(np.median(r10))
            cols["prev_mean_all"][idx] = mall
            cols["prev_ema"][idx] = ema
            cols["prev_momentum"][idx] = m5 - mall
            cols["days_since_prev"][idx] = float(np.clip(dts[j] - dts[j-1], 0.01, 180.0))
            cols["prev_c2l"][idx] = float(np.median(hist_c2l[-10:]))
            cols["prev_spon_rate"][idx] = len(spon_hist) / cnt
            th = topic_hist.get(tops[j], [])
            cols["prev_topic_count"][idx] = len(th)
            cols["prev_topic_lift"][idx] = (float(np.mean(th)) - mall) * (len(th)/(len(th)+3.0)) if th else 0.0
            if spon_hist and org_hist:
                cols["prev_spon_lift"][idx] = (float(np.mean(spon_hist)) - float(np.mean(org_hist))) * (len(spon_hist)/(len(spon_hist)+3.0))
            if tut_hist:
                cols["prev_tut_lift"][idx] = (float(np.mean(tut_hist)) - mall) * (len(tut_hist)/(len(tut_hist)+3.0))
        val = float(le[j])
        hist_le.append(val)
        ema = val if cnt == 0 else (0.3 * val + 0.7 * ema)
        hist_c2l.append(comms[j] / max(likes[j], 1.0))
        topic_hist.setdefault(tops[j], []).append(val)
        (spon_hist if spons[j] == 1 else org_hist).append(val)
        if tuts[j] == 1:
            tut_hist.append(val)

for k, v in cols.items():
    df[k] = v

test_df = df[df["dt"] >= "2019-01-01"].copy().reset_index(drop=True)
rng = np.random.default_rng(123)
sample_idx = rng.choice(len(test_df), size=100, replace=False)
sample_df = test_df.iloc[sample_idx].copy().reset_index(drop=True)

y_true = sample_df["log_eng"].to_numpy()
y_intel = m_q50.predict(sample_df[PRE_POST_FEATURES].fillna(0))
y_avg = sample_df["prev_mean_5"].to_numpy()

hf_token = os.environ.get("HF_WRITE_TOKEN", "")
llm_preds = np.full(len(sample_df), np.nan)

# Batch 10 posts per request -> only 10 API calls!
for start in range(0, len(sample_df), 10):
    batch = sample_df.iloc[start:start+10]
    lines = []
    for i, (_, r) in enumerate(batch.iterrows(), 1):
        avg5 = int(round(np.expm1(r["prev_mean_5"])))
        all_m = int(round(np.expm1(r["prev_mean_all"])))
        lines.append(
            f"{i}. recent5_avg={avg5}, all_avg={all_m}, n_prior={int(r['prev_count'])}, "
            f"volatility={r['prev_std_5']:.2f}, topic={r['topic']} (topic_posts={int(r['prev_topic_count'])}), "
            f"sponsored={int(r['Sponsored'])}, tutorial={int(r['is_tutorial'])}, giveaway={int(r['is_giveaway'])}, "
            f"hashtags={int(r['hashtag_count'])}, words={int(r['WC'])}, days_gap={r['days_since_prev']:.1f}"
        )
    prompt = (
        "You are predicting total Instagram post engagement (likes + 5*comments) from pre-post creator history.\n"
        "For each of the 10 posts below, estimate the integer total engagement.\n"
        "Return ONLY a JSON array of 10 numbers, e.g. [1200, 450, ...], with no extra text.\n\n"
        + "\n".join(lines)
    )
    for attempt in range(3):
        try:
            body = json.dumps({
                "model": "meta-llama/Llama-3.1-8B-Instruct",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 140,
                "temperature": 0.0
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://router.huggingface.co/v1/chat/completions",
                data=body,
                headers={"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                j = json.loads(resp.read().decode("utf-8"))
                txt = j["choices"][0]["message"]["content"].strip()
                m = re.search(r"\[[^\]]+\]", txt)
                if m:
                    arr = json.loads(m.group(0))
                    if len(arr) == len(batch):
                        for k, val in enumerate(arr):
                            llm_preds[start + k] = np.log1p(max(float(val), 1.0))
                        print(f"Batch {start}-{start+9}: OK ({len(arr)} preds)", flush=True)
                        break
        except Exception as e:
            print(f"Batch {start} attempt {attempt+1} err: {e}", flush=True)
            time.sleep(2.5)
    time.sleep(1.2)

valid = ~np.isnan(llm_preds)
print(f"Valid LLM predictions: {valid.sum()}/{len(sample_df)}", flush=True)

def eval_preds(yt, yp):
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    sp = float(spearmanr(yt, yp).statistic)
    tr, pr = np.expm1(yt), np.expm1(np.clip(yp, 0, 18))
    mdape = float(np.median(np.abs(tr - pr) / np.maximum(tr, 1.0)) * 100.0)
    return {"mae_log": round(mae, 4), "rmse_log": round(rmse, 4), "r2_log": round(r2, 4), "spearman": round(sp, 4), "mdape_pct": round(mdape, 2)}

llm_comp = {
    "n_posts": int(valid.sum()),
    "llm_model": "meta-llama/Llama-3.1-8B-Instruct (zero-shot via HF Router)",
    "influencer_intel": eval_preds(y_true[valid], y_intel[valid]),
    "recent_avg_baseline": eval_preds(y_true[valid], y_avg[valid]),
    "llm_baseline": eval_preds(y_true[valid], llm_preds[valid]) if valid.sum() >= 10 else None
}
print("UPDATED LLM COMPARISON:", json.dumps(llm_comp, indent=2), flush=True)

metrics_path = os.path.join(ART_DIR, "eval_metrics.json")
with open(metrics_path) as f:
    ev = json.load(f)
ev["check2_baselines"]["llm_100_slice"] = llm_comp
ev["check2_baselines"].pop("llm_150_slice", None)
with open(metrics_path, "w") as f:
    json.dump(ev, f, indent=2)

# Regenerate Chart 1 with real LLM baseline!
c3 = ev["check3_confidence_calibration"]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), dpi=200)
models_lbl = ["Influencer Intel\n(Trained HGB)", "Creator Recent\n5-Post Avg", "Llama-3.1-8B\n(Zero-Shot LLM)"]
maes = [
    llm_comp["influencer_intel"]["mae_log"],
    llm_comp["recent_avg_baseline"]["mae_log"],
    llm_comp["llm_baseline"]["mae_log"] if llm_comp["llm_baseline"] else 0
]
bars = axes[0].bar(models_lbl, maes, color=["#0F766E", "#64748B", "#D97706"], width=0.52)
axes[0].set_title(f"Check 2: Log-Engagement MAE (n={llm_comp['n_posts']} Held-Out 2019 Posts)", fontsize=9.5, fontweight="bold", color="#0F172A")
axes[0].set_ylabel("MAE on log1p(engagement)", fontsize=9)
axes[0].set_ylim(0, max(maes) * 1.25)
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(bars, maes):
    axes[0].text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

cal_lbls = ["Target\n(80%)", "Raw Q10-Q90\n(Uncalibrated)", "Conformal CQR\n(Calibrated)", "<3 Topic Posts\n(Calibrated)", ">=3 Topic Posts\n(Calibrated)"]
cal_vals = [80.0, c3["raw_quantile_coverage_pct"], c3["conformal_calibrated_coverage_pct"], c3["low_topic_exp_lt3"]["coverage_pct"], c3["high_topic_exp_ge3"]["coverage_pct"]]
b2 = axes[1].bar(cal_lbls, cal_vals, color=["#94A3B8", "#F59E0B", "#0F766E", "#0284C7", "#0D9488"], width=0.56)
axes[1].axhline(80.0, color="#DC2626", linestyle="--", linewidth=1.2)
axes[1].set_title("Check 3: 80% Prediction Interval Coverage (8,336 2019 Posts)", fontsize=9.5, fontweight="bold", color="#0F172A")
axes[1].set_ylabel("Empirical Coverage (%)", fontsize=9)
axes[1].set_ylim(55, 92)
axes[1].tick_params(axis="x", labelsize=7.5)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
for b, v in zip(b2, cal_vals):
    axes[1].text(b.get_x() + b.get_width()/2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "model_eval_calibration.png"), bbox_inches="tight")
plt.close()
print("Chart 1 updated!", flush=True)
