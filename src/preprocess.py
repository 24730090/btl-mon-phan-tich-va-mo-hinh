"""Đọc và tiền xử lý MovieLens 100K: kiểm tra trùng, thiếu, giá trị lạ, lọc k-core."""

import pandas as pd

from .config import K_CORE, PROCESSED_DIR

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def load_raw(raw_dir):
    """Đọc ba bảng gốc: tương tác (u.data), người dùng (u.user), phim (u.item)."""
    ratings = pd.read_csv(
        raw_dir / "u.data", sep="\t", names=["user_id", "item_id", "rating", "timestamp"]
    )
    users = pd.read_csv(
        raw_dir / "u.user", sep="|", names=["user_id", "age", "gender", "occupation", "zip_code"]
    )
    items = pd.read_csv(
        raw_dir / "u.item", sep="|", encoding="latin-1",
        names=["item_id", "title", "release_date", "video_release_date", "imdb_url"] + GENRES,
    )
    return ratings, users, items


def k_core_filter(ratings, k):
    """Lặp bỏ người dùng và phim có ít hơn k tương tác cho tới khi không còn gì để bỏ."""
    rounds = 0
    while True:
        user_counts = ratings["user_id"].value_counts()
        item_counts = ratings["item_id"].value_counts()
        keep = ratings["user_id"].map(user_counts).ge(k) & ratings["item_id"].map(item_counts).ge(k)
        if keep.all():
            return ratings, rounds
        ratings = ratings[keep]
        rounds += 1


def preprocess(raw_dir):
    """Làm sạch dữ liệu, trả về (ratings, users, items, stats) và ghi bản đã xử lý ra data/processed."""
    ratings, users, items = load_raw(raw_dir)
    stats = {
        "raw_interactions": len(ratings),
        "raw_users": ratings["user_id"].nunique(),
        "raw_items": ratings["item_id"].nunique(),
        "missing_values_ratings": int(ratings.isna().sum().sum()),
    }

    # 1. Trùng lặp: cùng một cặp (người dùng, phim) chỉ giữ lần đánh giá mới nhất.
    ratings = ratings.sort_values("timestamp")
    duplicated = ratings.duplicated(["user_id", "item_id"], keep="last")
    stats["duplicate_pairs_removed"] = int(duplicated.sum())
    ratings = ratings[~duplicated]

    # 2. Giá trị lạ: rating ngoài 1..5, timestamp không dương.
    invalid = ~ratings["rating"].between(1, 5) | (ratings["timestamp"] <= 0)
    stats["invalid_rows_removed"] = int(invalid.sum())
    ratings = ratings[~invalid]

    # 3. Phim nhiễu: tiêu đề "unknown" hoặc thiếu ngày phát hành, không có thông tin phụ.
    noisy_items = items.loc[
        items["title"].str.strip().str.lower().eq("unknown") | items["release_date"].isna(), "item_id"
    ]
    stats["noisy_items"] = len(noisy_items)
    noisy_rows = ratings["item_id"].isin(noisy_items)
    stats["noisy_item_interactions_removed"] = int(noisy_rows.sum())
    ratings = ratings[~noisy_rows]

    # Cột video_release_date trống hoàn toàn trong bản gốc nên bỏ.
    stats["items_missing_video_release_date"] = int(items["video_release_date"].isna().sum())
    items = items.drop(columns=["video_release_date"])

    # 4. Lọc k-core để bỏ người dùng và phim quá ít tương tác.
    before = len(ratings)
    ratings, rounds = k_core_filter(ratings, K_CORE)
    stats["k_core"] = K_CORE
    stats["k_core_rounds"] = rounds
    stats["k_core_interactions_removed"] = before - len(ratings)

    ratings = ratings.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
    users = users[users["user_id"].isin(ratings["user_id"])].reset_index(drop=True)
    items = items[items["item_id"].isin(ratings["item_id"])].reset_index(drop=True)
    items["genres"] = items[GENRES].apply(lambda row: "|".join(g for g in GENRES if row[g] == 1), axis=1)

    stats.update({
        "interactions": len(ratings),
        "users": ratings["user_id"].nunique(),
        "items": ratings["item_id"].nunique(),
        "density": len(ratings) / (ratings["user_id"].nunique() * ratings["item_id"].nunique()),
        "first_timestamp": int(ratings["timestamp"].min()),
        "last_timestamp": int(ratings["timestamp"].max()),
        "rating_counts": {int(k): int(v) for k, v in ratings["rating"].value_counts().sort_index().items()},
    })

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(PROCESSED_DIR / "interactions.csv", index=False)
    users.to_csv(PROCESSED_DIR / "users.csv", index=False)
    items.to_csv(PROCESSED_DIR / "items.csv", index=False)
    return ratings, users, items, stats
