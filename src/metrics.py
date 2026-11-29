"""Chỉ số đánh giá dự đoán liên kết: AUROC, AUPRC, AP@50 (cách tính của Decagon), tổng và theo loại quan hệ."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def auroc(labels, scores):
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels, scores):
    order = np.argsort(-scores, kind="stable")
    hits = labels[order] == 1
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].sum() / hits.sum())


def ap_at_k(labels, scores, k=50):
    """AP@k như Decagon: xếp mọi cặp (thật và giả) theo điểm, lấy k cặp đầu,
    cộng độ chính xác tại mỗi lần trúng cạnh thật, chia cho min(số cạnh thật, k)."""
    order = np.argsort(-scores, kind="stable")[:k]
    hits = labels[order] == 1
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].sum() / min(int(labels.sum()), k))


def roc_curve(labels, scores):
    order = np.argsort(-scores, kind="stable")
    hits = labels[order] == 1
    tpr = np.concatenate([[0], np.cumsum(hits) / hits.sum()])
    fpr = np.concatenate([[0], np.cumsum(~hits) / (~hits).sum()])
    return fpr, tpr


def evaluate(pos_scores, pos_rel, neg_scores, neg_rel, relations):
    """Trả DataFrame một dòng cho mỗi loại quan hệ (cột auroc, auprc, ap50, n_pos) và dòng tổng `all`
    (chỉ số tính trên toàn bộ cặp gộp lại)."""
    rows = []
    for r in range(len(relations)):
        p, n = pos_scores[pos_rel == r], neg_scores[neg_rel == r]
        if len(p) == 0 or len(n) == 0:
            continue
        labels = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
        scores = np.concatenate([p, n])
        rows.append({"id": r, "auroc": auroc(labels, scores), "auprc": average_precision(labels, scores),
                     "ap50": ap_at_k(labels, scores), "n_pos": len(p)})
    table = pd.DataFrame(rows)
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    scores = np.concatenate([pos_scores, neg_scores])
    overall = {"auroc": auroc(labels, scores), "auprc": average_precision(labels, scores),
               "ap50": ap_at_k(labels, scores)}
    return table, overall
