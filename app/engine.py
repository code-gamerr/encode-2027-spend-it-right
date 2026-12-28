
import os, re, json, math, copy
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART_DIR = os.path.join(BASE_DIR, "artifacts")

TOPIC_LABELS = {
    "skincare_beauty": "Skincare & Beauty",
    "fitness_wellness": "Fitness & Wellness",
    "food_beverages": "Food & Beverages",
    "fashion_style": "Fashion & Style",
    "travel_lifestyle": "Travel & Lifestyle",
    "tech_gadgets": "Tech & Gadgets",
    "home_decor": "Home & Decor",
    "parenting_family": "Parenting & Family",
    "campus_career": "Campus & Career",
    "entertainment_pop": "Entertainment & Pop",
    "general_lifestyle": "General Lifestyle",
}

GOAL_TOPIC_HINTS = {
    "skincare_beauty": ["sunscreen", "spf", "skincare", "skin", "beauty", "serum", "makeup", "cosmetic", "glow", "acne", "cleanser", "moisturizer", "haircare", "shampoo", "derma", "lotion", "lip"],
    "fitness_wellness": ["fitness", "gym", "protein", "workout", "yoga", "wellness", "health", "supplement", "run", "running", "athlete", "nutrition", "pilates", "sport", "weight"],
    "food_beverages": ["food", "snack", "snacks", "coffee", "tea", "drink", "beverage", "chocolate", "recipe", "vegan", "organic", "cafe", "bakery", "nutrition bar", "cereal", "meal"],
    "fashion_style": ["fashion", "clothing", "streetwear", "apparel", "sneaker", "shoes", "dress", "denim", "style", "outfit", "jewelry", "eyewear", "sunglasses", "watch", "bag", "wardrobe"],
    "travel_lifestyle": ["travel", "hotel", "resort", "luggage", "backpack", "trip", "vacation", "airline", "flight", "beach", "staycation", "tourism", "hostel"],
    "tech_gadgets": ["tech", "phone", "laptop", "headphone", "headphones", "earbuds", "audio", "camera", "app", "gadget", "gaming", "smartwatch", "software", "ai", "device", "charger", "speaker"],
    "home_decor": ["home", "decor", "furniture", "candle", "kitchen", "bedding", "mattress", "minimalist", "plant", "interior", "apartment", "lamp"],
    "parenting_family": ["baby", "kids", "mom", "parent", "family", "toddler", "diaper", "stroller", "toy", "school", "mother"],
    "campus_career": ["college", "student", "students", "campus", "university", "study", "career", "course", "edtech", "notebook", "finance", "fintech", "productivity", "upskill"],
    "entertainment_pop": ["music", "concert", "movie", "film", "podcast", "festival", "streaming", "art", "event", "comedy", "party"]
}


class SpendItRightEngine:
    def __init__(self):
        bundle = joblib.load(os.path.join(ART_DIR, "influencer_intel_model.joblib"))
        self.m_q50 = bundle["q50"]
        self.m_q10 = bundle["q10"]
        self.m_q90 = bundle["q90"]
        self.q_hat = float(bundle["q_hat"])
        self.features = bundle["features"]
        self.topics = bundle["topics"]
        self.topic_to_id = {t: i for i, t in enumerate(self.topics)}

        with open(os.path.join(ART_DIR, "trend_scout.json")) as f:
            self.trends = json.load(f)
        with open(os.path.join(ART_DIR, "creator_profiles.json")) as f:
            self.creators = json.load(f)
        with open(os.path.join(ART_DIR, "eval_metrics.json")) as f:
            self.eval_metrics = json.load(f)

        self.creator_by_id = {c["creator_id"]: c for c in self.creators}

    def parse_budget_inr(self, text: str, default: int = 1000000) -> int:
        t = text.lower().replace(",", "")
        # Match "₹10 lakh" / "10 lakhs" / "10L"
        m = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l\b)", t)
        if m:
            return int(round(float(m.group(1)) * 100000))
        # Match "1.5 crore" / "1 cr"
        m = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crore|crores|cr\b)", t)
        if m:
            return int(round(float(m.group(1)) * 10000000))
        # Match "600k" / "50k"
        m = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*k\b", t)
        if m:
            return int(round(float(m.group(1)) * 1000))
        # Match raw INR numbers >= 50000 like "₹600000" or "600000"
        m = re.search(r"(?:₹|rs\.?|inr)?\s*(\d{5,9})\b", t)
        if m:
            return int(m.group(1))
        return default

    def infer_goal(self, goal_text: str) -> Dict[str, Any]:
        tl = goal_text.lower()
        budget = self.parse_budget_inr(goal_text, default=1000000)

        # Score topics (product/category nouns outweigh generic audience words like college/students)
        audience_words = {"college", "student", "students", "campus", "university"}
        scores = {}
        for t, kws in GOAL_TOPIC_HINTS.items():
            s = 0.0
            for k in kws:
                w = 0.6 if k in audience_words else 2.5
                if re.search(r"\b" + re.escape(k) + r"\b", tl):
                    s += w
                elif k in tl:
                    s += w * 0.5
            scores[t] = s
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary_topic = ranked[0][0] if ranked[0][1] > 0 else "skincare_beauty"
        secondary_topics = [t for t, sc in ranked[1:3] if sc > 0]

        prefer_tutorials = bool(re.search(r"\b(tutorial|routine|how to|demo|guide|review|unboxing|sunscreen|skincare|tech|protein)\b", tl))
        prefer_micro = bool(re.search(r"\b(micro|nano|college|student|students|campus|authentic|niche|grassroots)\b", tl))
        strict_audit = bool(re.search(r"\b(no flag|no audit|clean only|strict|verified only|zero risk|safe only)\b", tl))
        avoid_giveaways = bool(re.search(r"\b(avoid giveaway|no giveaway|no spam|authentic|college|student)\b", tl)) or True

        audience = "College students & Gen-Z" if re.search(r"\b(college|student|campus|gen-?z|young)\b", tl) else (
            "Fitness & active consumers" if primary_topic == "fitness_wellness" else (
                "Everyday urban shoppers"
            )
        )
        avoid_list = ["Giveaway-inflated accounts", "Heavy ad-saturated feeds (>35% #ad)"]
        if strict_audit:
            avoid_list.append("Any creator with Verify or Flagged audit notes")
        if re.search(r"\b(mega|celebrity)\b", tl) and re.search(r"\b(avoid|no)\b", tl):
            avoid_list.append("Mega-creators / celebrity accounts")

        return {
            "raw_goal": goal_text.strip(),
            "budget_inr": int(np.clip(budget, 100000, 5000000)),
            "primary_topic": primary_topic,
            "primary_topic_label": TOPIC_LABELS.get(primary_topic, primary_topic),
            "secondary_topics": secondary_topics,
            "audience": audience,
            "prefer_tutorials": prefer_tutorials,
            "prefer_micro": prefer_micro,
            "strict_audit": strict_audit,
            "avoid": avoid_list,
            "excluded_ids": [],
            "forced_ids": [],
            "uncertainty_aversion": 0.35,
            "prediction_shock_id": None,
            "prediction_shock_mult": 1.0,
        }

    def predict_batch(self, candidates: List[Dict], target_topic: str, is_tutorial: int) -> List[Dict]:
        t_id = self.topic_to_id.get(target_topic, len(self.topics) - 1)
        rows = []
        for c in candidates:
            t_cnt = c["topic_counts"].get(target_topic, 0)
            t_share = c["topic_share"].get(target_topic, 0.0)
            rows.append({
                "prev_mean_5": c["prev_mean_5"],
                "prev_std_5": c["prev_std_5"],
                "prev_med_10": c["prev_med_10"],
                "prev_mean_all": c["prev_mean_all"],
                "prev_ema": c["prev_ema"],
                "prev_momentum": c["prev_momentum"],
                "prev_count": c["n_pre_posts"],
                "days_since_prev": 4.0,
                "prev_c2l": c["c2l_ratio"],
                "prev_spon_rate": c["sponsored_rate"],
                "prev_topic_count": t_cnt,
                "prev_topic_lift": 0.08 * t_share,
                "prev_spon_lift": c["prev_spon_lift"],
                "prev_tut_lift": c["prev_tut_lift"],
                "Sponsored": 1,
                "hashtag_count": min(c["avg_hashtags"], 12.0),
                "mention_count": 2.0,
                "caption_len": max(c["avg_wc"] * 5.5, 120.0),
                "WC": c["avg_wc"],
                "Valence": c["avg_valence"],
                "Arousal": c["avg_arousal"],
                "Tone": c["avg_tone"],
                "Authentic": c["avg_authentic"],
                "Clout": c["avg_clout"],
                "Analytic": c["avg_analytic"],
                "Emoji": c["avg_emoji"],
                "is_tutorial": is_tutorial,
                "is_giveaway": 0,
                "has_promo_code": 1,
                "has_question": 1,
                "has_exclam": 1,
                "dow": 2,
                "hour": 14,
                "topic_id": t_id,
            })
        X = pd.DataFrame(rows)[self.features]
        p50 = self.m_q50.predict(X)
        p10 = self.m_q10.predict(X) - self.q_hat
        p90 = self.m_q90.predict(X) + self.q_hat

        out = []
        for i, c in enumerate(candidates):
            med = float(np.expm1(np.clip(p50[i], 0, 16)))
            lo = float(np.expm1(np.clip(p10[i], 0, 16)))
            hi = float(np.expm1(np.clip(p90[i], 0, 16)))
            recent_avg = float(np.expm1(c["prev_mean_5"]))
            lift_vs_usual = ((med - recent_avg) / max(recent_avg, 1.0)) * 100.0
            out.append({
                "pred_p50": round(med, 0),
                "pred_p10": round(lo, 0),
                "pred_p90": round(hi, 0),
                "interval_width_log": round(float(p90[i] - p10[i]), 3),
                "recent_avg": round(recent_avg, 0),
                "lift_vs_usual_pct": round(lift_vs_usual, 1),
            })
        return out

    def build_plan(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        topic = spec["primary_topic"]
        budget = int(spec["budget_inr"])
        is_tut = 1 if spec.get("prefer_tutorials", True) else 0
        lam = float(spec.get("uncertainty_aversion", 0.35))
        excluded = set(spec.get("excluded_ids", []))
        forced = list(spec.get("forced_ids", []))
        strict_audit = bool(spec.get("strict_audit", False))
        prefer_micro = bool(spec.get("prefer_micro", False))
        shock_id = spec.get("prediction_shock_id")
        shock_mult = float(spec.get("prediction_shock_mult", 1.0))

        trend_info = self.trends.get(topic, {
            "topic": topic, "stage": "Stable", "forecast_growth_pct": 0.0,
            "momentum_8w_pct": 0.0, "recent_8w_share_pct": 5.0, "sparkline_12w": []
        })
        trend_mult = 1.12 if trend_info["stage"] == "Rising" else (0.90 if trend_info["stage"] == "Cooling" else 1.0)

        # Candidate pool: relevant to primary or secondary topic
        rel_topics = [topic] + list(spec.get("secondary_topics", []))
        pool = [
            c for c in self.creators
            if c["primary_topic"] in rel_topics
            or any(c["topic_share"].get(rt, 0.0) >= 0.12 for rt in rel_topics)
            or c["creator_id"] in forced
        ]
        if len(pool) < 20:
            pool = list(self.creators)

        preds = self.predict_batch(pool, topic, is_tut)
        scored = []
        for c, pr in zip(pool, preds):
            p50, p10, p90 = pr["pred_p50"], pr["pred_p10"], pr["pred_p90"]
            if shock_id and c["creator_id"] == shock_id:
                p50 = round(p50 * shock_mult, 0)
                p10 = round(p10 * shock_mult, 0)
                p90 = round(p90 * shock_mult, 0)

            t_cnt = c["topic_counts"].get(topic, 0)
            t_share = c["topic_share"].get(topic, 0.0)
            brand_fit = 0.48 + 0.52 * min(1.0, t_share * 2.4 + (0.25 if c["primary_topic"] == topic else 0.0))
            if prefer_micro and c["tier"] in ("Micro", "Mid-Tier"):
                brand_fit *= 1.10
            if is_tut and c["tutorial_rate"] >= 0.12:
                brand_fit *= 1.06

            status = c["audit_status"]
            if status == "Clear":
                audit_mult = 1.0
                max_posts = 3
            elif status == "Verify":
                audit_mult = 0.78
                max_posts = 0 if strict_audit else 1
            else:
                audit_mult = 0.35
                max_posts = 0

            # Risk-adjusted expected engagement (explicitly blends p50 and conservative p10)
            risk_eng = ((1.0 - lam) * p50 + lam * p10) * brand_fit * audit_mult * trend_mult
            fee = int(c["fee_inr"])
            roi = risk_eng / max(fee, 1)

            # Plain-English reasoning & honest uncertainty
            conf_label = "High" if (t_cnt >= 8 and pr["interval_width_log"] < 0.95) else (
                "Moderate" if t_cnt >= 3 else "Lower (Limited topic history)"
            )
            why_parts = []
            if t_cnt >= 5:
                why_parts.append(f"Proven in {TOPIC_LABELS.get(topic, topic)} ({t_cnt} prior posts)")
            else:
                why_parts.append(f"Relevant {c['tier'].lower()} creator in {TOPIC_LABELS.get(c['primary_topic'], c['primary_topic'])}")
            if pr["lift_vs_usual_pct"] >= 3:
                why_parts.append(f"predicted {pr['lift_vs_usual_pct']:+.0f}% above their usual posts")
            elif pr["lift_vs_usual_pct"] <= -3:
                why_parts.append(f"slight sponsored discount ({pr['lift_vs_usual_pct']:+.0f}% vs organic) already priced in")
            if trend_info["stage"] == "Rising":
                why_parts.append(f"riding a Rising topic ({trend_info['forecast_growth_pct']:+.1f}% 4-wk forecast)")
            if status == "Clear":
                why_parts.append("clean Campaign Auditor check")
            elif status == "Verify":
                why_parts.append("capped to 1 pilot post due to Auditor verification note")

            risk_note = (
                f"Only {t_cnt} prior posts in {TOPIC_LABELS.get(topic, topic)}, so the 80% reach range is wider."
                if t_cnt < 5 else (
                    f"Engagement varies post-to-post (CV={c['eng_cv']:.2f}); actual outcome could land near the lower 80% bound ({int(p10):,})."
                    if c["eng_cv"] > 0.55 else
                    f"Sponsored saturation or creative mismatch could push engagement toward the lower 80% bound ({int(p10):,})."
                )
            )

            scored.append({
                "creator_id": c["creator_id"],
                "persona": f"{TOPIC_LABELS.get(c['primary_topic'], c['primary_topic'])} · {c['tier']}",
                "tier": c["tier"],
                "primary_topic": c["primary_topic"],
                "followers": c["followers"],
                "fee_inr": fee,
                "pred_p50": int(p50),
                "pred_p10": int(p10),
                "pred_p90": int(p90),
                "recent_avg": int(pr["recent_avg"]),
                "lift_vs_usual_pct": pr["lift_vs_usual_pct"],
                "interval_width_log": pr["interval_width_log"],
                "confidence_label": conf_label,
                "topic_posts": int(t_cnt),
                "topic_share_pct": round(t_share * 100.0, 1),
                "brand_fit_pct": int(round(min(99, brand_fit * 92))),
                "audit_status": status,
                "audit_notes": c["audit_notes"],
                "sponsored_rate_pct": round(c["sponsored_rate"] * 100.0, 1),
                "c2l_ratio": c["c2l_ratio"],
                "trend_stage": trend_info["stage"],
                "roi_score": roi,
                "max_posts": max_posts,
                "why_text": "; ".join(why_parts) + ".",
                "risk_text": risk_note,
            })

        # Constrained Budget Allocation (max 35% of budget per creator unless forced)
        rem = budget
        max_per_creator_spend = max(int(budget * 0.35), 150000)
        picked = []
        picked_ids = set()

        # First honor manager's explicit forced inclusions
        for fid in forced:
            if fid in excluded:
                continue
            match = next((x for x in scored if x["creator_id"] == fid), None)
            if match and match["fee_inr"] <= rem:
                posts = 1
                item = dict(match)
                item["posts"] = posts
                item["spend_inr"] = posts * match["fee_inr"]
                item["override_note"] = "Included by manager override"
                picked.append(item)
                picked_ids.add(fid)
                rem -= item["spend_inr"]

        # Greedy risk-adjusted ROI knapsack
        for cand in sorted(scored, key=lambda x: x["roi_score"], reverse=True):
            if len(picked) >= 10:
                break
            cid = cand["creator_id"]
            if cid in picked_ids or cid in excluded or cand["max_posts"] == 0:
                continue
            if cand["fee_inr"] > rem:
                continue
            max_by_cap = max(1, max_per_creator_spend // cand["fee_inr"])
            posts = min(cand["max_posts"], rem // cand["fee_inr"], max_by_cap)
            if posts > 0:
                item = dict(cand)
                item["posts"] = int(posts)
                item["spend_inr"] = int(posts * cand["fee_inr"])
                item["override_note"] = None
                picked.append(item)
                picked_ids.add(cid)
                rem -= item["spend_inr"]

        # Second pass: add 1 extra post to top Clear picks if meaningful budget remains
        for item in picked:
            if item["audit_status"] == "Clear" and item["posts"] < 3 and item["fee_inr"] <= rem:
                if (item["spend_inr"] + item["fee_inr"]) <= max_per_creator_spend:
                    item["posts"] += 1
                    item["spend_inr"] += item["fee_inr"]
                    rem -= item["fee_inr"]

        # Compute totals
        total_spend = sum(p["spend_inr"] for p in picked)
        exp_p50 = sum(p["posts"] * p["pred_p50"] for p in picked)
        exp_p10 = sum(p["posts"] * p["pred_p10"] for p in picked)
        exp_p90 = sum(p["posts"] * p["pred_p90"] for p in picked)
        # Real Cost per 1,000 Expected Engagements (CPE) + 80% calibrated bounds
        cpe_p50 = round((total_spend / max(exp_p50, 1)) * 1000.0, 1)
        cpe_lo = round((total_spend / max(exp_p90, 1)) * 1000.0, 1)
        cpe_hi = round((total_spend / max(exp_p10, 1)) * 1000.0, 1)

        # Compare against Most-Followed baseline at the exact same budget
        rem_f = budget
        foll_picks = []
        for cand in sorted(scored, key=lambda x: x["followers"], reverse=True):
            if len(foll_picks) >= 10:
                break
            posts = min(3, rem_f // cand["fee_inr"])
            if posts > 0:
                foll_picks.append((cand, posts))
                rem_f -= posts * cand["fee_inr"]
        foll_spend = sum(c["fee_inr"] * p for c, p in foll_picks)
        foll_p50 = sum(c["pred_p50"] * p for c, p in foll_picks)
        foll_followers = sum(c["followers"] for c, _ in foll_picks)
        our_followers = sum(p["followers"] for p in picked)
        foll_flags = sum(1 for c, _ in foll_picks if c["audit_status"] != "Clear")
        our_flags = sum(1 for p in picked if p["audit_status"] != "Clear")
        our_eff = exp_p50 / max(total_spend, 1)
        foll_eff = foll_p50 / max(foll_spend, 1)
        vs_foll_pct = round(((our_eff - foll_eff) / max(foll_eff, 1e-9)) * 100.0, 1)

        # Identify explicit Agent Disagreements (high predicted ROI or high followers, but Auditor flagged/verify!)
        disagreements = []
        held_back = [c for c in sorted(scored, key=lambda x: x["pred_p50"] / max(x["fee_inr"], 1), reverse=True) if c["creator_id"] not in picked_ids]
        for c in held_back:
            if c["audit_status"] in ("Flagged", "Verify") and len(disagreements) < 3:
                settlement = (
                    "Excluded from primary plan — Campaign Auditor override protects budget from unverified engagement."
                    if c["audit_status"] == "Flagged"
                    else "Held back in favor of Clear-status creators with comparable ROI; available as a 1-post pilot if you override."
                )
                disagreements.append({
                    "creator_id": c["creator_id"],
                    "persona": c["persona"],
                    "fee_inr": c["fee_inr"],
                    "pred_p50": c["pred_p50"],
                    "audit_status": c["audit_status"],
                    "trend_view": f"Topic '{TOPIC_LABELS.get(topic, topic)}' is {trend_info['stage']} ({trend_info['forecast_growth_pct']:+.1f}% 4-wk forecast).",
                    "intel_view": f"Strong raw predicted engagement ({c['pred_p50']:,}/post, {c['lift_vs_usual_pct']:+.1f}% vs usual).",
                    "auditor_view": c["audit_notes"][0],
                    "settlement": settlement,
                })
        # Also include any Verify creator that WAS capped to 1 pilot post
        for p in picked:
            if p["audit_status"] == "Verify" and len(disagreements) < 3:
                disagreements.append({
                    "creator_id": p["creator_id"],
                    "persona": p["persona"],
                    "fee_inr": p["fee_inr"],
                    "pred_p50": p["pred_p50"],
                    "audit_status": p["audit_status"],
                    "trend_view": f"Aligned with {trend_info['stage']} topic velocity.",
                    "intel_view": f"High risk-adjusted ROI ({p['pred_p50']:,} expected engagement/post).",
                    "auditor_view": p["audit_notes"][0],
                    "settlement": "Capped at 1 pilot post instead of 2–3 posts to test performance before scaling spend.",
                })

        # Top held-back alternatives for "Why not CR-XXX?"
        alternatives = held_back[:6]

        tradeoffs = [
            f"Follower count difference versus picking the most-followed creators under the same budget cap: {our_followers - foll_followers:+,}. "
            f"Predicted engagement per rupee: {vs_foll_pct:+.1f}% versus the most-followed baseline "
            f"(this plan spends ₹{total_spend:,}; the baseline spends ₹{foll_spend:,}). "
            f"Total predicted engagement: {int(exp_p50):,} versus {int(foll_p50):,}.",
            f"Kept unallocated reserve of ₹{budget - total_spend:,} rather than forcing spend into low-confidence or audit-flagged accounts.",
            f"Audit exposure: {our_flags} creator(s) needing verification in our plan vs {foll_flags} in the naive most-followed plan."
        ]

        return {
            "spec": spec,
            "as_of_date": "2019-01-01 (Historical Sandbox)",
            "trend_scout": trend_info,
            "summary": {
                "budget_inr": budget,
                "total_spend_inr": total_spend,
                "remaining_inr": budget - total_spend,
                "num_creators": len(picked),
                "total_posts": sum(p["posts"] for p in picked),
                "expected_engagement_p50": int(exp_p50),
                "expected_engagement_p10": int(exp_p10),
                "expected_engagement_p90": int(exp_p90),
                "cost_per_1k_eng_inr": cpe_p50,
                "cost_per_1k_eng_lo": cpe_lo,
                "cost_per_1k_eng_hi": cpe_hi,
                "vs_most_followed_pct": vs_foll_pct,
                "most_followed_eng_p50": int(foll_p50),
                "our_audit_flags": our_flags,
                "most_followed_audit_flags": foll_flags,
            },
            "picks": picked,
            "disagreements": disagreements,
            "alternatives": alternatives,
            "tradeoffs": tradeoffs,
        }

    def handle_pushback(self, message: str, current_spec: Dict[str, Any], current_plan: Dict[str, Any]) -> Dict[str, Any]:
        msg = message.strip()
        ml = msg.lower()
        new_spec = copy.deepcopy(current_spec)
        cid_match = re.search(r"\b(cr-\d{3})\b", ml, re.I)
        cid = cid_match.group(1).upper() if cid_match else None

        # 1. "Why not CR-XXX?" question (explains without forcing a change)
        if cid and re.search(r"\b(why not|why didn|explain|about|check)\b", ml) and not re.search(r"\b(swap|add|include|put|force)\b", ml):
            cand = next((x for x in current_plan["alternatives"] if x["creator_id"] == cid), None)
            in_plan = next((x for x in current_plan["picks"] if x["creator_id"] == cid), None)
            if in_plan:
                reply = (
                    f"{cid} is already in your plan for {in_plan['posts']} post(s) at ₹{in_plan['spend_inr']:,} "
                    f"(expected {in_plan['pred_p50']:,} engagement/post, 80% range {in_plan['pred_p10']:,}–{in_plan['pred_p90']:,}). "
                    f"Reason: {in_plan['why_text']}"
                )
                return {"reply": reply, "plan_changed": False, "plan": current_plan, "diff": None}
            raw_c = self.creator_by_id.get(cid)
            if not raw_c:
                return {"reply": f"I couldn't find creator {cid} in our anonymized pool (IDs run CR-001 to CR-450).", "plan_changed": False, "plan": current_plan, "diff": None}
            if not cand:
                pr = self.predict_batch([raw_c], current_spec["primary_topic"], 1 if current_spec.get("prefer_tutorials") else 0)[0]
                cand = {
                    "creator_id": cid, "persona": f"{TOPIC_LABELS.get(raw_c['primary_topic'], raw_c['primary_topic'])} · {raw_c['tier']}",
                    "fee_inr": raw_c["fee_inr"], "pred_p50": int(pr["pred_p50"]),
                    "pred_p10": int(pr["pred_p10"]), "pred_p90": int(pr["pred_p90"]),
                    "audit_status": raw_c["audit_status"], "audit_notes": raw_c["audit_notes"],
                    "topic_posts": raw_c["topic_counts"].get(current_spec["primary_topic"], 0),
                }
            # Simulate what swapping them in would do
            sim_spec = copy.deepcopy(current_spec)
            if cid not in sim_spec["forced_ids"]:
                sim_spec["forced_ids"].append(cid)
            sim_plan = self.build_plan(sim_spec)
            eng_delta = sim_plan["summary"]["expected_engagement_p50"] - current_plan["summary"]["expected_engagement_p50"]
            reason_bits = []
            if cand["audit_status"] == "Flagged":
                reason_bits.append(f"Campaign Auditor marked them Flagged ({cand['audit_notes'][0]})")
            elif cand["audit_status"] == "Verify":
                reason_bits.append(f"Campaign Auditor flagged a verification check ({cand['audit_notes'][0]})")
            if cand["topic_posts"] < 3:
                reason_bits.append(f"only {cand['topic_posts']} prior posts in {current_spec['primary_topic_label']}")
            if not reason_bits:
                reason_bits.append(f"lower risk-adjusted engagement per rupee at ₹{cand['fee_inr']:,}/post compared to the selected roster")
            reply = (
                f"Here is why {cid} ({cand['persona']}) was held back: " + "; ".join(reason_bits) + ". "
                f"Influencer Intel predicts {cand['pred_p50']:,} engagement/post (80% range: {cand['pred_p10']:,}–{cand['pred_p90']:,}) at ₹{cand['fee_inr']:,} (KollabKit 2026 India Rate Card). "
                f"If we force {cid} into the plan, total expected engagement shifts by {eng_delta:+,}. "
                f"Say 'Swap in {cid} anyway' if you want me to override and include them."
            )
            return {"reply": reply, "plan_changed": False, "plan": current_plan, "diff": None}

        changes = []
        # 2. Budget change ("cut budget to ₹1.5 lakh", "increase to 15 lakh")
        if re.search(r"\b(budget|cut|reduce|increase|raise|lakh|lac|₹|rs\.?|inr|\d{5,})\b", ml):
            new_b = self.parse_budget_inr(msg, default=0)
            if new_b >= 100000 and new_b != new_spec["budget_inr"]:
                old_b = new_spec["budget_inr"]
                new_spec["budget_inr"] = int(np.clip(new_b, 100000, 5000000))
                changes.append(f"adjusted budget from ₹{old_b:,} to ₹{new_spec['budget_inr']:,}")

        # 3. Swap / include / exclude specific creator
        if cid and re.search(r"\b(swap|add|include|put|force|back|override)\b", ml):
            if cid in new_spec["excluded_ids"]:
                new_spec["excluded_ids"].remove(cid)
            if cid not in new_spec["forced_ids"]:
                new_spec["forced_ids"].append(cid)
            changes.append(f"included {cid} as a manager override")
        elif cid and re.search(r"\b(exclude|remove|drop|cut|skip|no)\b", ml):
            if cid in new_spec["forced_ids"]:
                new_spec["forced_ids"].remove(cid)
            if cid not in new_spec["excluded_ids"]:
                new_spec["excluded_ids"].append(cid)
            changes.append(f"excluded {cid} from the plan")

        # 4. Qualitative preferences
        if re.search(r"\b(no flag|no audit|clean only|strict|verified only|remove verify|zero flag)\b", ml):
            new_spec["strict_audit"] = True
            changes.append("enabled strict audit mode (Clear creators only)")
        if re.search(r"\b(micro|smaller|niche|more creators)\b", ml):
            new_spec["prefer_micro"] = True
            changes.append("tilted allocation toward micro & mid-tier creators")
        if re.search(r"\b(tutorial|how to|guide|routine)\b", ml):
            new_spec["prefer_tutorials"] = True
            changes.append("prioritized tutorial/routine format")
        conservative = bool(re.search(r"\b(conservative|safer|lower risk|less risk)\b", ml))
        aggressive = bool(re.search(r"\b(aggressive|upside|higher risk|growth)\b", ml))
        old_lam = float(current_spec.get("uncertainty_aversion", 0.35))
        if conservative:
            new_spec["uncertainty_aversion"] = max(old_lam, 0.60)
            changes.append("raised uncertainty aversion (giving more weight to lower-bound engagement)")
        elif aggressive:
            new_spec["uncertainty_aversion"] = min(old_lam, 0.15)
            changes.append("lowered uncertainty aversion (favoring higher upside)")

        if not changes:
            # Treat as a fresh campaign goal if it looks like a new brief
            if len(msg.split()) >= 5:
                new_spec = self.infer_goal(msg)
                changes.append(f"re-planned for new goal ({new_spec['primary_topic_label']}, ₹{new_spec['budget_inr']:,})")
            else:
                return {
                    "reply": "Try asking me things like 'Cut the budget to ₹1.5 lakh', 'Why not CR-XXX?', 'Swap in CR-XXX anyway', 'Strict audit — Clear creators only', or 'Focus on micro-creators'.",
                    "plan_changed": False,
                    "plan": current_plan,
                    "diff": None,
                }

        def allocations(plan):
            return {p["creator_id"]: (p["posts"], p["spend_inr"]) for p in plan["picks"]}

        def allocation_changed(plan):
            return allocations(plan) != allocations(current_plan)

        new_plan = self.build_plan(new_spec)

        # Reordering the same creators is not an allocation change. If the first
        # risk setting does not alter allocations, try progressively stronger ones.
        if (conservative or aggressive) and not allocation_changed(new_plan):
            if conservative:
                candidates = [v for v in (0.70, 0.80, 0.90, 1.0) if v > float(new_spec["uncertainty_aversion"])]
            else:
                candidates = [v for v in (0.10, 0.05, 0.0) if v < float(new_spec["uncertainty_aversion"])]
            for value in candidates:
                trial_spec = copy.deepcopy(new_spec)
                trial_spec["uncertainty_aversion"] = value
                trial_plan = self.build_plan(trial_spec)
                if allocation_changed(trial_plan):
                    new_spec, new_plan = trial_spec, trial_plan
                    break

        # If raising uncertainty aversion alone cannot change the allocation,
        # reduce exposure by excluding creators that need audit verification.
        if conservative and not allocation_changed(new_plan) and not new_spec.get("strict_audit", False):
            trial_spec = copy.deepcopy(new_spec)
            trial_spec["uncertainty_aversion"] = 1.0
            trial_spec["strict_audit"] = True
            trial_plan = self.build_plan(trial_spec)
            if allocation_changed(trial_plan) and trial_plan["picks"]:
                new_spec, new_plan = trial_spec, trial_plan
                changes.append("restricted the plan to Clear-status creators")

        budget_changed = int(new_spec["budget_inr"]) != int(current_spec["budget_inr"])
        if not allocation_changed(new_plan):
            if budget_changed:
                diff = {
                    "spend_delta_inr": 0,
                    "eng_delta_p50": 0,
                    "added": [],
                    "removed": [],
                    "resized": [],
                }
                # Keep the requested budget cap, but do not claim other settings
                # changed the creator allocation.
                kept_spec = copy.deepcopy(current_spec)
                kept_spec["budget_inr"] = new_spec["budget_inr"]
                kept_plan = self.build_plan(kept_spec)
                reply = (
                    f"Budget cap changed from ₹{int(current_spec['budget_inr']):,} to ₹{int(new_spec['budget_inr']):,}. "
                    f"Creator allocations are unchanged: the plan still spends ₹{kept_plan['summary']['total_spend_inr']:,} "
                    f"on the same creators and posts."
                )
                return {"reply": reply, "plan_changed": True, "plan": kept_plan, "diff": diff}
            if conservative:
                reply = (
                    "Plan unchanged. Raising uncertainty aversion, up to relying entirely on lower-bound engagement, "
                    "and checking stricter audit settings did not produce a different creator allocation under the current constraints. "
                    "The existing creators and post counts are retained."
                )
            elif aggressive:
                reply = (
                    "Plan unchanged. Lowering uncertainty aversion did not produce a different creator allocation "
                    "under the current constraints. The existing creators and post counts are retained."
                )
            else:
                reply = (
                    "Plan unchanged. This request does not change which creators are selected or how many posts they receive "
                    "under the current constraints. The existing plan is retained."
                )
            return {"reply": reply, "plan_changed": False, "plan": current_plan, "diff": None}

        if conservative or aggressive:
            new_lam = float(new_spec.get("uncertainty_aversion", 0.35))
            changes = [
                (c + f" from {old_lam:.2f} to {new_lam:.2f}") if ("uncertainty aversion" in c) else c
                for c in changes
            ]

        old_ids = {p["creator_id"] for p in current_plan["picks"]}
        new_ids = {p["creator_id"] for p in new_plan["picks"]}
        added = sorted(new_ids - old_ids)
        removed = sorted(old_ids - new_ids)
        before_alloc, after_alloc = allocations(current_plan), allocations(new_plan)
        resized = sorted(c for c in old_ids & new_ids if before_alloc[c] != after_alloc[c])
        spend_delta = new_plan["summary"]["total_spend_inr"] - current_plan["summary"]["total_spend_inr"]
        eng_delta = new_plan["summary"]["expected_engagement_p50"] - current_plan["summary"]["expected_engagement_p50"]

        diff = {
            "spend_delta_inr": spend_delta,
            "eng_delta_p50": eng_delta,
            "added": added,
            "removed": removed,
            "resized": resized,
        }
        reply = (
            f"Updated plan: " + "; ".join(changes) + ". "
            f"Spend moved by {spend_delta:+,} INR (now ₹{new_plan['summary']['total_spend_inr']:,}), "
            f"expected engagement changed by {eng_delta:+,} (now {new_plan['summary']['expected_engagement_p50']:,}, "
            f"80% range {new_plan['summary']['expected_engagement_p10']:,}–{new_plan['summary']['expected_engagement_p90']:,})."
        )
        if added:
            reply += f" Added: {', '.join(added)}."
        if removed:
            reply += f" Dropped: {', '.join(removed)}."
        if resized:
            reply += f" Changed post counts: {', '.join(resized)}."
        return {"reply": reply, "plan_changed": True, "plan": new_plan, "diff": diff}
