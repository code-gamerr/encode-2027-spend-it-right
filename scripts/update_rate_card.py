
import os, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_DIR = "/workspace/hackathon-r1/encode/repo"
ART_DIR = os.path.join(REPO_DIR, "artifacts")
CHART_DIR = os.path.join(ART_DIR, "charts")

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

with open(os.path.join(ART_DIR, "creator_profiles.json")) as f:
    creators = json.load(f)

for c in creators:
    c["fee_inr"] = kollabkit_india_rate_inr(c["followers"], c["primary_topic"])
    c.pop("fee_inr_simulated", None)

with open(os.path.join(ART_DIR, "creator_profiles.json"), "w") as f:
    json.dump(creators, f)

bundle = joblib.load(os.path.join(ART_DIR, "influencer_intel_model.joblib"))
m_q50, m_q10, m_q90, q_hat = bundle["q50"], bundle["q10"], bundle["q90"], float(bundle["q_hat"])
PRE_POST_FEATURES, TOPICS = bundle["features"], bundle["topics"]
TOPIC_TO_ID = {t: i for i, t in enumerate(TOPICS)}
cdf = pd.DataFrame(creators)

def predict_creator(row, target_topic, is_tutorial=1):
    t_id = TOPIC_TO_ID.get(target_topic, len(TOPICS)-1)
    t_cnt = row["topic_counts"].get(target_topic, 0)
    t_share = row["topic_share"].get(target_topic, 0.0)
    feat = pd.DataFrame([{
        "prev_mean_5": row["prev_mean_5"], "prev_std_5": row["prev_std_5"],
        "prev_med_10": row["prev_med_10"], "prev_mean_all": row["prev_mean_all"],
        "prev_ema": row["prev_ema"], "prev_momentum": row["prev_momentum"],
        "prev_count": row["n_pre_posts"], "days_since_prev": 4.0,
        "prev_c2l": row["c2l_ratio"], "prev_spon_rate": row["sponsored_rate"],
        "prev_topic_count": t_cnt, "prev_topic_lift": 0.08 * t_share,
        "prev_spon_lift": row["prev_spon_lift"], "prev_tut_lift": row["prev_tut_lift"],
        "Sponsored": 1, "hashtag_count": min(row["avg_hashtags"], 12.0),
        "mention_count": 2.0, "caption_len": max(row["avg_wc"] * 5.5, 120.0),
        "WC": row["avg_wc"], "Valence": row["avg_valence"], "Arousal": row["avg_arousal"],
        "Tone": row["avg_tone"], "Authentic": row["avg_authentic"], "Clout": row["avg_clout"],
        "Analytic": row["avg_analytic"], "Emoji": row["avg_emoji"],
        "is_tutorial": is_tutorial, "is_giveaway": 0, "has_promo_code": 1,
        "has_question": 1, "has_exclam": 1, "dow": 2, "hour": 14, "topic_id": t_id,
    }])[PRE_POST_FEATURES]
    p50 = float(m_q50.predict(feat)[0])
    p10 = float(m_q10.predict(feat)[0]) - q_hat
    return float(np.expm1(p50)), float(np.expm1(max(p10, 0.0)))

BACKTEST_CAMPAIGNS = [
    {"name": "College Sunscreen Launch", "topic": "skincare_beauty", "budget": 1000000},
    {"name": "Plant Protein & Gym Line", "topic": "fitness_wellness", "budget": 1000000},
    {"name": "Healthy Campus Snacks", "topic": "food_beverages", "budget": 1000000},
    {"name": "Student Audio & Tech", "topic": "tech_gadgets", "budget": 1000000},
    {"name": "Sustainable Streetwear", "topic": "fashion_style", "budget": 1000000},
]

backtest_results = []
for camp in BACKTEST_CAMPAIGNS:
    t, B = camp["topic"], camp["budget"]
    pool = cdf[(cdf["primary_topic"] == t) | (cdf["topic_share"].apply(lambda d: d.get(t, 0) >= 0.12))].copy()
    scored = []
    for _, r in pool.iterrows():
        p50, p10 = predict_creator(r, t, is_tutorial=1)
        fit = 0.5 + 0.5 * min(1.0, r["topic_share"].get(t, 0.0) * 2.5)
        audit_mult = 1.0 if r["audit_status"] == "Clear" else (0.78 if r["audit_status"] == "Verify" else 0.35)
        roi = ((0.65 * p50 + 0.35 * p10) * fit * audit_mult) / r["fee_inr"]
        max_posts = 3 if r["audit_status"] == "Clear" else (1 if r["audit_status"] == "Verify" else 0)
        scored.append({
            "creator_id": r["creator_id"], "fee": int(r["fee_inr"]), "followers": int(r["followers"]),
            "audit_status": r["audit_status"], "roi": roi, "max_posts": max_posts,
            "real_2019_eng": float(r["real_2019_mean_eng"]),
        })

    rem, our_eng, our_spend, our_flag, our_cnt = B, 0.0, 0, 0, 0
    for item in sorted(scored, key=lambda x: x["roi"], reverse=True):
        if item["max_posts"] == 0 or our_cnt >= 10: continue
        posts = min(item["max_posts"], rem // item["fee"])
        if posts > 0:
            our_spend += posts * item["fee"]; rem -= posts * item["fee"]
            our_eng += posts * item["real_2019_eng"]; our_cnt += 1
            if item["audit_status"] == "Flagged": our_flag += 1

    rem_f, foll_eng, foll_spend, foll_flag, foll_cnt = B, 0.0, 0, 0, 0
    for item in sorted(scored, key=lambda x: x["followers"], reverse=True):
        if foll_cnt >= 10: continue
        posts = min(3, rem_f // item["fee"])
        if posts > 0:
            foll_spend += posts * item["fee"]; rem_f -= posts * item["fee"]
            foll_eng += posts * item["real_2019_eng"]; foll_cnt += 1
            if item["audit_status"] == "Flagged": foll_flag += 1

    # Compare engagement per Rs 1,000 actually spent (and total realized engagement)
    our_eff = (our_eng / max(our_spend, 1)) * 1000.0
    foll_eff = (foll_eng / max(foll_spend, 1)) * 1000.0
    lift = ((our_eng - foll_eng) / max(foll_eng, 1.0)) * 100.0
    eff_lift = ((our_eff - foll_eff) / max(foll_eff, 1.0)) * 100.0
    backtest_results.append({
        "campaign": camp["name"], "topic": t, "budget_inr": B,
        "spend_it_right_spend": our_spend, "spend_it_right_real_2019_eng": round(our_eng, 0),
        "most_followed_spend": foll_spend, "most_followed_real_2019_eng": round(foll_eng, 0),
        "real_lift_vs_most_followed_pct": round(lift, 1),
        "efficiency_lift_per_rupee_pct": round(eff_lift, 1),
        "our_flagged_creators": our_flag, "most_followed_flagged_creators": foll_flag,
    })

avg_lift = round(float(np.mean([b["real_lift_vs_most_followed_pct"] for b in backtest_results])), 1)
avg_eff_lift = round(float(np.mean([b["efficiency_lift_per_rupee_pct"] for b in backtest_results])), 1)

with open(os.path.join(ART_DIR, "eval_metrics.json")) as f:
    ev = json.load(f)
ev["check4_plan_backtest_2019"] = {
    "campaigns": backtest_results,
    "avg_real_lift_vs_most_followed_pct": avg_lift,
    "avg_efficiency_lift_per_rupee_pct": avg_eff_lift,
    "interpretation": (
        f"Across {len(backtest_results)} campaigns, average per-rupee efficiency lift was {avg_eff_lift:+.1f}% "
        f"versus the most-followed baseline. Average raw lift in total engagement was {avg_lift:+.1f}%. "
        "The efficiency gain does not mean higher total engagement: Spend It Right spent less and left part of the budget unallocated."
    ),
    "pricing_source": "KollabKit India Instagram Influencer Rate Card (Oct 2026, https://kollabkit.com/blog/influencer-cost-per-post-india/): continuous piecewise-linear INR benchmark by follower tier (Rs 1K-3K Nano, Rs 3K-10K Micro, Rs 10K-30K Mid, Rs 30K-70K Macro, Rs 70K + Rs 133.3/1K above 500K, +15% Fashion/Beauty). All engagement outcomes are REAL 2019 held-out posts."
}
with open(os.path.join(ART_DIR, "eval_metrics.json"), "w") as f:
    json.dump(ev, f, indent=2)

# Regenerate Chart 2 (Realized 2019 Engagement per Rs 1,000 spent — apples-to-apples efficiency + total)
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})
fig, ax = plt.subplots(figsize=(9.2, 3.2), dpi=200)
x = np.arange(len(backtest_results)); w = 0.36
our_vals = [(b["spend_it_right_real_2019_eng"] / max(b["spend_it_right_spend"],1)) * 1000.0 for b in backtest_results]
foll_vals = [(b["most_followed_real_2019_eng"] / max(b["most_followed_spend"],1)) * 1000.0 for b in backtest_results]
names = [b["campaign"].replace(" ", "\n", 1) for b in backtest_results]
b1 = ax.bar(x - w/2, our_vals, w, label="Spend It Right (3-Agent Co-Pilot)", color="#0F766E")
b2 = ax.bar(x + w/2, foll_vals, w, label="Most-Followed Creators Baseline", color="#94A3B8")
ax.set_title(
    "Check 4: Realized 2019 Engagement per ₹1,000 Spent (KollabKit 2026 India Rate Card, Max 10 Creators)\n"
    f"Average per-rupee efficiency lift {avg_eff_lift:+.1f}% | Average raw total engagement lift {avg_lift:+.1f}%",
    fontsize=9.5, fontweight="bold", color="#0F172A")
ax.set_ylabel("Real 2019 Engagement per ₹1,000", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
ax.set_ylim(0, max(max(our_vals), max(foll_vals)) * 1.15)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2); ax.grid(axis="y", linestyle="--", alpha=0.4)
for bar, b in zip(b1, backtest_results):
    lbl = f"{b['efficiency_lift_per_rupee_pct']:+.0f}%"
    col = "#0F766E" if b["efficiency_lift_per_rupee_pct"] >= 0 else "#B91C1C"
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(our_vals)*0.025, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "plan_backtest_2019.png"), bbox_inches="tight")
plt.close()

print("CHECK 4 UPDATED (Continuous KollabKit 2026 India Rate Card, Max 10 Creators):")
for b in backtest_results:
    print(f"  {b['campaign']}: Ours={b['spend_it_right_real_2019_eng']:,.0f} (₹{b['spend_it_right_spend']:,}) vs MF={b['most_followed_real_2019_eng']:,.0f} (₹{b['most_followed_spend']:,}) | eff lift {b['efficiency_lift_per_rupee_pct']:+.1f}% | flags {b['our_flagged_creators']} vs {b['most_followed_flagged_creators']}")
print(f"  AVG REAL EFFICIENCY LIFT PER RUPEE: {avg_eff_lift:+.1f}% | AVG TOTAL LIFT: {avg_lift:+.1f}%")
