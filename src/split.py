"""Chia train / validation / test theo thời gian, chuẩn bị cho mô hình động.

Chia theo mốc timestamp toàn cục: mô hình chỉ thấy quá khứ khi dự đoán tương lai,
khác với chia ngẫu nhiên (rò rỉ thông tin tương lai vào tập huấn luyện).
"""

import pandas as pd

from .config import PROCESSED_DIR, SPLIT_RATIOS


def temporal_split(ratings):
    ratings = ratings.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
    n = len(ratings)
    train_end = int(n * SPLIT_RATIOS[0])
    val_end = int(n * (SPLIT_RATIOS[0] + SPLIT_RATIOS[1]))
    parts = {
        "train": ratings.iloc[:train_end],
        "val": ratings.iloc[train_end:val_end],
        "test": ratings.iloc[val_end:],
    }

    train_users = set(parts["train"]["user_id"])
    train_items = set(parts["train"]["item_id"])
    stats = {}
    for name, part in parts.items():
        part.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        stats[name] = {
            "interactions": len(part),
            "users": part["user_id"].nunique(),
            "items": part["item_id"].nunique(),
            "start": str(pd.to_datetime(part["timestamp"].min(), unit="s").date()),
            "end": str(pd.to_datetime(part["timestamp"].max(), unit="s").date()),
        }
        if name != "train":
            # Người dùng / phim chưa từng xuất hiện trong train: bài toán cold-start.
            stats[name]["new_users"] = len(set(part["user_id"]) - train_users)
            stats[name]["new_items"] = len(set(part["item_id"]) - train_items)
            stats[name]["interactions_of_new_users"] = int((~part["user_id"].isin(train_users)).sum())
    return parts, stats
