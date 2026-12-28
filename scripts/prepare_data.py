
import os, re, hashlib
import numpy as np
import pandas as pd

RAW_PATH = "/workspace/hackathon-r1/encode/raw_influencer_data.csv"
OUT_DIR = "/workspace/hackathon-r1/encode/repo/data"
os.makedirs(OUT_DIR, exist_ok=True)

TOPIC_KEYWORDS = {
    "skincare_beauty": ["skincare", "sunscreen", "spf", "serum", "moisturizer", "glow", "makeup", "lipstick", "foundation", "beauty", "cleanser", "acne", "routine", "cosmetic", "haircare", "shampoo", "lotion", "facial", "mask", "derma"],
    "fitness_wellness": ["workout", "fitness", "gym", "yoga", "protein", "running", "training", "muscle", "cardio", "wellness", "health", "healthy", "pilates", "sweat", "marathon", "nutrition", "supplement", "crossfit"],
    "food_beverages": ["food", "recipe", "snack", "snacks", "coffee", "tea", "chocolate", "breakfast", "dinner", "lunch", "vegan", "organic", "baking", "dessert", "restaurant", "cafe", "smoothie", "meal", "delicious", "kitchen"],
    "fashion_style": ["fashion", "outfit", "ootd", "style", "dress", "shoes", "sneakers", "denim", "streetwear", "wardrobe", "jewelry", "handbag", "sunglasses", "vintage", "apparel", "jacket", "boutique", "accessories"],
    "travel_lifestyle": ["travel", "vacation", "trip", "beach", "hotel", "flight", "wanderlust", "adventure", "explore", "resort", "island", "mountains", "roadtrip", "holiday", "passport", "destination", "sunset", "ocean"],
    "tech_gadgets": ["tech", "phone", "laptop", "camera", "app", "gadget", "headphones", "gaming", "setup", "software", "digital", "smartwatch", "audio", "speaker", "drone", "unboxing", "coding", "startup", "device"],
    "home_decor": ["home", "decor", "interior", "furniture", "bedroom", "livingroom", "candle", "plants", "diy", "organize", "minimalist", "design", "cozy", "apartment", "renovation", "garden", "patio"],
    "parenting_family": ["mom", "mama", "baby", "kids", "family", "toddler", "parenting", "motherhood", "child", "children", "stroller", "nursery", "pregnant", "pregnancy", "dad", "playtime", "diaper"],
    "campus_career": ["college", "university", "student", "study", "campus", "career", "business", "entrepreneur", "productivity", "books", "reading", "desk", "planner", "finance", "money", "investing", "hustle", "freelance"],
    "entertainment_pop": ["music", "concert", "movie", "film", "podcast", "art", "artist", "comedy", "dance", "festival", "netflix", "album", "song", "photography", "portrait", "creative", "party"]
}

TOPIC_REGEX = {t: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in kws) + r")\b", re.I) for t, kws in TOPIC_KEYWORDS.items()}
TUTORIAL_RE = re.compile(r"\b(?:tutorial|how to|guide|routine|tips|step by step|review|unboxing|haul|demo)\b", re.I)
GIVEAWAY_RE = re.compile(r"\b(?:giveaway|win|contest|tag a friend|enter to win)\b", re.I)
DISCOUNT_RE = re.compile(r"\b(?:code|discount|promo|coupon|link in bio|shop now|use code)\b", re.I)

usecols = [
    "Name_x", "Json_Name", "caption", "hashtag_count", "mention_count",
    "Sponsored", "like_count", "comment_count", "Followers", "Following",
    "Posts", "Category", "WC", "Valence", "Arousal", "Tone", "Authentic",
    "Clout", "Analytic", "Emoji"
]
print("Reading CSV...", flush=True)
df = pd.read_csv(RAW_PATH, usecols=usecols)
df["media_id"] = pd.to_numeric(df["Json_Name"], errors="coerce")
df = df.dropna(subset=["media_id", "like_count", "comment_count", "Followers", "Name_x"]).copy()
df = df[(df["like_count"] >= 5) & (df["Followers"] >= 1000)].copy()

mids = df["media_id"].to_numpy(dtype=np.int64)
ts_ms = np.right_shift(mids, 23) + 1314220021721
df["dt"] = pd.to_datetime(ts_ms, unit="ms", utc=True)
df = df[(df["dt"] >= "2017-01-01") & (df["dt"] <= "2019-05-08")].copy()

SPLIT_DATE = pd.Timestamp("2019-01-01", tz="UTC")
pre_counts = df[df["dt"] < SPLIT_DATE].groupby("Name_x").size()
post_counts = df[df["dt"] >= SPLIT_DATE].groupby("Name_x").size()
eligible = sorted(pre_counts.index.intersection(post_counts.index))
eligible = [c for c in eligible if pre_counts[c] >= 18 and post_counts[c] >= 6]
print(f"Eligible creators: {len(eligible)}", flush=True)

# Pre-sample 1800 eligible creators stratified by follower tier for fast topic tagging
rng = np.random.default_rng(42)
elig_meta = df[df["Name_x"].isin(eligible)].groupby("Name_x")["Followers"].first().sort_values()
if len(elig_meta) > 1800:
    idx = np.linspace(0, len(elig_meta) - 1, 1800, dtype=int)
    cand_creators = elig_meta.iloc[np.unique(idx)].index.tolist()
else:
    cand_creators = elig_meta.index.tolist()

sub = df[df["Name_x"].isin(cand_creators)].copy()
print(f"Tagging topics on {len(sub)} posts ({len(cand_creators)} creators)...", flush=True)
caps = sub["caption"].fillna("").astype(str)
topic_scores = {t: caps.str.count(rx).to_numpy() for t, rx in TOPIC_REGEX.items()}
ts_mat = np.column_stack([topic_scores[t] for t in TOPIC_KEYWORDS.keys()])
t_names = np.array(list(TOPIC_KEYWORDS.keys()))
best_idx = ts_mat.argmax(axis=1)
best_val = ts_mat.max(axis=1)
sub["topic"] = np.where(best_val > 0, t_names[best_idx], "general_lifestyle")

creator_topics = (
    sub[sub["topic"] != "general_lifestyle"]
    .groupby("Name_x")["topic"]
    .agg(lambda s: s.value_counts().index[0])
)
cmeta = sub.groupby("Name_x").agg(followers=("Followers", "first")).join(creator_topics.rename("primary_topic"), how="left")
cmeta["primary_topic"] = cmeta["primary_topic"].fillna("general_lifestyle")

selected = []
per_topic = 45
for t in TOPIC_KEYWORDS.keys():
    pool = cmeta[cmeta["primary_topic"] == t].sort_values("followers")
    if len(pool) <= per_topic:
        selected.extend(pool.index.tolist())
    else:
        idx = np.linspace(0, len(pool) - 1, per_topic, dtype=int)
        selected.extend(pool.iloc[np.unique(idx)].index.tolist())

selected = sorted(set(selected))
if len(selected) < 450:
    rem = [c for c in cmeta.index if c not in selected and cmeta.loc[c, "primary_topic"] != "general_lifestyle"]
    if rem:
        selected.extend(rng.choice(rem, size=min(450 - len(selected), len(rem)), replace=False).tolist())

cur = sub[sub["Name_x"].isin(selected)].copy()
selected_sorted = sorted(selected, key=lambda x: hashlib.sha256(str(x).encode()).hexdigest())
id_map = {name: f"CR-{i+1:03d}" for i, name in enumerate(selected_sorted)}
cur["creator_id"] = cur["Name_x"].map(id_map)

cur_caps = cur["caption"].fillna("").astype(str)
cur["is_tutorial"] = cur_caps.str.contains(TUTORIAL_RE).astype(int)
cur["is_giveaway"] = cur_caps.str.contains(GIVEAWAY_RE).astype(int)
cur["has_promo_code"] = cur_caps.str.contains(DISCOUNT_RE).astype(int)
cur["caption_len"] = cur_caps.str.len().astype(int)
cur["has_question"] = cur_caps.str.contains(r"\?").astype(int)
cur["has_exclam"] = cur_caps.str.contains(r"!").astype(int)
cur["total_engagement"] = cur["like_count"].astype(float) + 5.0 * cur["comment_count"].astype(float)
cur["timestamp"] = cur["dt"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
cur["dow"] = cur["dt"].dt.dayofweek
cur["hour"] = cur["dt"].dt.hour

keep_cols = [
    "creator_id", "timestamp", "topic", "Category",
    "like_count", "comment_count", "total_engagement",
    "Sponsored", "hashtag_count", "mention_count",
    "caption_len", "WC", "Valence", "Arousal", "Tone",
    "Authentic", "Clout", "Analytic", "Emoji",
    "is_tutorial", "is_giveaway", "has_promo_code",
    "has_question", "has_exclam", "dow", "hour",
    "Followers", "Following", "Posts"
]
out = cur[keep_cols].sort_values(["creator_id", "timestamp"]).reset_index(drop=True)
out_path = os.path.join(OUT_DIR, "posts_anonymized.csv")
out.to_csv(out_path, index=False)

print(f"DONE! Saved {len(out)} real anonymized posts across {out['creator_id'].nunique()} creators -> {out_path}")
print("Pre-2019:", (out["timestamp"] < "2019-01-01").sum(), "2019+:", (out["timestamp"] >= "2019-01-01").sum())
print("Topics:", out["topic"].value_counts().to_dict())
print("Sponsored rate:", round(float(out["Sponsored"].mean()), 4))
print("CSV MB:", round(os.path.getsize(out_path) / (1024*1024), 2))
