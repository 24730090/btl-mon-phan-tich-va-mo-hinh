"""Phân tích khám phá trên đồ thị người dùng – phim bằng các độ đo đã học trên lớp:
bậc và histogram bậc, kiểm tra luật lũy thừa, hệ số phân cụm (bản cho đồ thị hai phía),
degree / betweenness / closeness centrality, và phân bố tương tác theo thời gian.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import bipartite

from .config import FIGURES_DIR, K_BETWEENNESS, SEED, TOP_N_CENTRALITY
from .graph import item_node, node_sets, user_node

USER_COLOR = "#4c78a8"
ITEM_COLOR = "#f58518"


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def describe(values):
    values = np.asarray(values)
    return {
        "min": int(values.min()), "max": int(values.max()),
        "mean": float(values.mean()), "median": float(np.median(values)),
    }


# ---------------------------------------------------------------- bậc

def degree_analysis(graph):
    users, items = node_sets(graph)
    user_deg = np.array([graph.degree(n) for n in users])
    item_deg = np.array([graph.degree(n) for n in items])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, deg, color, label in [
        (axes[0], user_deg, USER_COLOR, "Người dùng"),
        (axes[1], item_deg, ITEM_COLOR, "Phim"),
    ]:
        ax.hist(deg, bins=50, color=color, edgecolor="white")
        ax.set_title(f"Histogram bậc – {label}")
        ax.set_xlabel("Bậc (số lượt đánh giá)")
        ax.set_ylabel("Số nút")
    save(fig, "degree_histogram.png")

    fits = {}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for deg, color, label, key in [
        (user_deg, USER_COLOR, "Người dùng", "users"),
        (item_deg, ITEM_COLOR, "Phim", "items"),
    ]:
        fit = fit_power_law(deg)
        fits[key] = fit
        x, ccdf = ccdf_points(deg)
        ax.loglog(x, ccdf, "o", ms=3, color=color, alpha=0.7, label=f"{label} (dữ liệu)")
        # Đường lũy thừa P(X ≥ x) = c · x^(1-α) cho phần đuôi x ≥ x_min.
        tail = x[x >= fit["xmin"]]
        scale = (deg >= fit["xmin"]).mean()
        ax.loglog(tail, scale * (tail / fit["xmin"]) ** (1 - fit["alpha"]), "--", color=color,
                  label=f"{label}: α = {fit['alpha']:.2f}, x_min = {fit['xmin']}")
    ax.set_xlabel("Bậc k (thang log)")
    ax.set_ylabel("P(bậc ≥ k) (thang log)")
    ax.set_title("Phân bố bậc bù tích luỹ (CCDF) trên log-log")
    ax.legend(fontsize=8)
    save(fig, "degree_ccdf_loglog.png")

    return {"users": describe(user_deg), "items": describe(item_deg), "power_law": fits}


def ccdf_points(degrees):
    values = np.sort(np.unique(degrees))
    ccdf = np.array([(degrees >= v).mean() for v in values])
    return values, ccdf


def fit_power_law(degrees):
    """Ước lượng α theo MLE rời rạc xấp xỉ (Clauset, Shalizi, Newman 2009),
    chọn x_min sao cho khoảng cách KS giữa dữ liệu đuôi và mô hình nhỏ nhất.
    Kèm R² của đường thẳng khớp CCDF trên log-log ở phần đuôi để tham khảo.
    """
    degrees = np.asarray(degrees, dtype=float)
    best = None
    for xmin in np.unique(degrees)[:-5]:
        tail = degrees[degrees >= xmin]
        if len(tail) < 50:
            break
        alpha = 1 + len(tail) / np.sum(np.log(tail / (xmin - 0.5)))
        values = np.sort(np.unique(tail))
        empirical = np.array([(tail >= v).mean() for v in values])
        model = (values / xmin) ** (1 - alpha)
        ks = np.max(np.abs(empirical - model))
        if best is None or ks < best["ks"]:
            best = {"xmin": int(xmin), "alpha": float(alpha), "ks": float(ks), "tail_size": int(len(tail))}

    tail = degrees[degrees >= best["xmin"]]
    x, ccdf = ccdf_points(tail)
    slope, intercept = np.polyfit(np.log(x), np.log(ccdf), 1)
    predicted = slope * np.log(x) + intercept
    residual = np.sum((np.log(ccdf) - predicted) ** 2)
    total = np.sum((np.log(ccdf) - np.log(ccdf).mean()) ** 2)
    best["loglog_r2"] = float(1 - residual / total)
    best["tail_fraction"] = float(len(tail) / len(degrees))
    return best


# ---------------------------------------------------------------- phân cụm

def clustering_analysis(graph):
    """Đồ thị hai phía không có tam giác nên hệ số phân cụm thường luôn bằng 0;
    dùng hệ số phân cụm hai phía (Latapy và cộng sự, 2008) để đo mức chồng lấn láng giềng.
    """
    users, items = node_sets(graph)
    return {
        "standard_average": float(nx.average_clustering(graph)),
        "bipartite_users": float(bipartite.average_clustering(graph, users)),
        "bipartite_items": float(bipartite.average_clustering(graph, items)),
    }


# ---------------------------------------------------------------- độ trung tâm

def centrality_analysis(graph, items_df, ratings):
    users, items = node_sets(graph)
    degree_c = bipartite.degree_centrality(graph, users)
    # Betweenness chính xác cần duyệt từ mọi đỉnh; lấy mẫu K_BETWEENNESS đỉnh nguồn để xấp xỉ.
    betweenness = nx.betweenness_centrality(graph, k=K_BETWEENNESS, seed=SEED, normalized=True)

    mean_rating = ratings.groupby("item_id")["rating"].mean()
    titles = items_df.set_index("item_id")["title"]
    top_items = sorted(items, key=lambda n: graph.degree(n), reverse=True)[:TOP_N_CENTRALITY]
    rows = []
    for node in top_items:
        item_id = int(node[1:])
        rows.append({
            "item_id": item_id,
            "title": titles[item_id],
            "degree": graph.degree(node),
            "mean_rating": round(float(mean_rating[item_id]), 2),
            "degree_centrality": round(degree_c[node], 4),
            "betweenness": round(betweenness[node], 5),
            "closeness": round(nx.closeness_centrality(graph, u=node), 4),
        })
    top_table = pd.DataFrame(rows)

    # So sánh: closeness của các phim ít tương tác nhất để thấy chênh lệch.
    low_items = sorted(items, key=lambda n: graph.degree(n))[:TOP_N_CENTRALITY]
    low_closeness = [nx.closeness_centrality(graph, u=n) for n in low_items]

    item_bet = np.array([betweenness[n] for n in items])
    user_bet = np.array([betweenness[n] for n in users])
    top_bet_share = np.sort(np.concatenate([item_bet, user_bet]))[::-1]
    top_1pct = max(1, len(top_bet_share) // 100)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    item_deg = np.array([graph.degree(n) for n in items])
    positive = item_bet > 0  # thang log không vẽ được giá trị 0
    ax.scatter(item_deg[positive], item_bet[positive], s=8, color=ITEM_COLOR, alpha=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Bậc của phim (thang log)")
    ax.set_ylabel("Betweenness xấp xỉ")
    ax.set_title("Bậc và betweenness của phim")
    save(fig, "item_degree_vs_betweenness.png")

    return {
        "top_items": top_table,
        "low_degree_items_mean_closeness": float(np.mean(low_closeness)),
        "betweenness_k": K_BETWEENNESS,
        "items_zero_betweenness": int((~positive).sum()),
        "betweenness_mean_users": float(user_bet.mean()),
        "betweenness_mean_items": float(item_bet.mean()),
        "betweenness_share_top_1pct": float(top_bet_share[:top_1pct].sum() / top_bet_share.sum()),
        "spearman_item_degree_betweenness": float(
            pd.Series(item_deg).corr(pd.Series(item_bet), method="spearman")
        ),
    }


# ---------------------------------------------------------------- thời gian

def temporal_analysis(ratings, split_parts):
    times = pd.to_datetime(ratings["timestamp"], unit="s")
    weekly = times.dt.to_period("W").value_counts().sort_index()
    weekly.index = weekly.index.to_timestamp()

    first_seen_users = ratings.groupby("user_id")["timestamp"].min()
    new_users_weekly = pd.to_datetime(first_seen_users, unit="s").dt.to_period("W").value_counts().sort_index()
    new_users_weekly.index = new_users_weekly.index.to_timestamp()

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axes[0].bar(weekly.index, weekly.values, width=6, color=USER_COLOR)
    axes[0].set_ylabel("Số tương tác / tuần")
    axes[0].set_title("Số lượt đánh giá theo tuần")
    axes[1].bar(new_users_weekly.index, new_users_weekly.values, width=6, color=ITEM_COLOR)
    axes[1].set_ylabel("Người dùng mới / tuần")
    axes[1].set_title("Số người dùng có tương tác đầu tiên trong tuần")
    for name, height, align in (("val", 0.97, "right"), ("test", 0.97, "left")):
        start = pd.to_datetime(split_parts[name]["timestamp"].min(), unit="s")
        for ax in axes:
            ax.axvline(start, color="#555555", ls="--", lw=1)
        axes[0].text(start, weekly.max() * height, f" {name} " if align == "left" else f"{name} ",
                     ha=align, va="top", fontsize=8)
    fig.autofmt_xdate()
    save(fig, "interactions_over_time.png")

    # Khoảng thời gian hoạt động của mỗi người dùng (từ lần đầu đến lần cuối), tính bằng giờ.
    span_hours = ratings.groupby("user_id")["timestamp"].agg(lambda t: t.max() - t.min()) / 3600

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bins = np.logspace(np.log10(1 / 60), np.log10(span_hours.max() + 1), 40)
    ax.hist(span_hours.clip(lower=1 / 60), bins=bins, color=USER_COLOR, edgecolor="white")
    ax.set_xscale("log")
    for hours, label in ((1, "1 giờ"), (24, "1 ngày"), (24 * 30, "30 ngày")):
        ax.axvline(hours, color="#555555", ls=":", lw=1)
        ax.text(hours, ax.get_ylim()[1] * 0.95, f" {label}", fontsize=8, va="top")
    ax.set_xlabel("Số giờ từ lượt đánh giá đầu đến lượt cuối (thang log)")
    ax.set_ylabel("Số người dùng")
    ax.set_title("Khoảng thời gian hoạt động của người dùng")
    save(fig, "user_activity_span.png")

    return {
        "weeks": len(weekly),
        "peak_week": str(weekly.idxmax().date()),
        "peak_week_interactions": int(weekly.max()),
        "median_weekly_interactions": float(weekly.median()),
        "users_span_under_1_hour_pct": float((span_hours < 1).mean() * 100),
        "users_span_under_1_day_pct": float((span_hours < 24).mean() * 100),
        "users_span_over_30_days_pct": float((span_hours > 24 * 30).mean() * 100),
        "median_user_span_hours": float(span_hours.median()),
    }


def rating_distribution(ratings):
    counts = ratings["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(counts.index, counts.values, color=USER_COLOR)
    ax.set_xlabel("Rating (trọng số cạnh)")
    ax.set_ylabel("Số cạnh")
    ax.set_title("Phân bố trọng số cạnh")
    save(fig, "rating_distribution.png")


def draw_sample_subgraph(graph, ratings, n_users=6, n_items=8):
    """Vẽ một đồ thị con nhỏ để minh hoạ cách mô hình hoá: nút, cạnh, trọng số."""
    top_items = ratings["item_id"].value_counts().index[:n_items]
    rng = np.random.default_rng(SEED)
    candidates = ratings[ratings["item_id"].isin(top_items)]["user_id"].unique()
    users = sorted(rng.choice(candidates, size=n_users, replace=False))
    user_nodes = [user_node(u) for u in users]
    item_nodes = [item_node(i) for i in top_items]
    # Dựng đồ thị con theo thứ tự cố định để hình giống nhau giữa các lần chạy.
    sub = nx.Graph()
    sub.add_nodes_from(user_nodes + item_nodes)
    sub.add_edges_from((u, i, graph.edges[u, i]) for u in user_nodes for i in item_nodes if graph.has_edge(u, i))

    pos = {n: (0, -i) for i, n in enumerate(user_nodes)}
    pos.update({n: (1, -i * (n_users - 1) / (n_items - 1)) for i, n in enumerate(item_nodes)})
    weights = [sub.edges[e]["weight"] for e in sub.edges]

    fig, ax = plt.subplots(figsize=(8, 5))
    nx.draw_networkx_edges(sub, pos, ax=ax, width=[0.6 * w for w in weights], edge_color="#999999")
    nx.draw_networkx_nodes(sub, pos, nodelist=user_nodes, node_color=USER_COLOR, node_size=260, ax=ax)
    nx.draw_networkx_nodes(sub, pos, nodelist=item_nodes, node_color=ITEM_COLOR, node_size=260, ax=ax)
    for n in user_nodes:
        ax.text(pos[n][0] - 0.05, pos[n][1], n, ha="right", va="center", fontsize=8)
    for n in item_nodes:
        ax.text(pos[n][0] + 0.05, pos[n][1], graph.nodes[n]["title"][:30], ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.4, 1.9)
    ax.set_title("Đồ thị con minh hoạ: người dùng (xanh) – phim (cam), độ dày cạnh = rating")
    ax.axis("off")
    save(fig, "bipartite_sample.png")
