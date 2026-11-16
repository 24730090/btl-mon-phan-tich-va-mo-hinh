"""Chạy toàn bộ phần dữ liệu: tải → tiền xử lý → dựng đồ thị → chia theo thời gian → EDA.

Chạy từ thư mục gốc repo:  python -m src.pipeline
Kết quả: reports/figures/*.png, reports/summary.json, reports/summary.md.
"""

import json
import time

import networkx as nx

from . import eda
from .config import POSITIVE_RATING, REPORTS_DIR
from .download import download_movielens
from .graph import build_bipartite_graph
from .preprocess import preprocess
from .split import temporal_split


def step(message):
    print(f"\n== {message}")
    return time.perf_counter()


def main():
    started = time.perf_counter()

    step("Tải dữ liệu MovieLens 100K")
    raw_dir = download_movielens()

    step("Tiền xử lý")
    ratings, users, items, data_stats = preprocess(raw_dir)
    print(f"{data_stats['raw_interactions']} → {data_stats['interactions']} tương tác, "
          f"{data_stats['users']} người dùng, {data_stats['items']} phim")

    step("Dựng đồ thị hai phía người dùng – phim")
    graph = build_bipartite_graph(ratings, users, items)
    graph_stats = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "is_bipartite": nx.is_bipartite(graph),
        "connected_components": nx.number_connected_components(graph),
        "positive_edges": int((ratings["rating"] >= POSITIVE_RATING).sum()),
    }
    print(graph_stats)

    step("Chia train / validation / test theo thời gian")
    parts, split_stats = temporal_split(ratings)
    print(split_stats)

    t = step("Bậc và luật lũy thừa")
    degree_stats = eda.degree_analysis(graph)
    eda.rating_distribution(ratings)
    eda.draw_sample_subgraph(graph, ratings)
    print(f"{time.perf_counter() - t:.1f}s")

    t = step("Hệ số phân cụm")
    clustering_stats = eda.clustering_analysis(graph)
    print(clustering_stats, f"{time.perf_counter() - t:.1f}s")

    t = step("Độ trung tâm")
    centrality_stats = eda.centrality_analysis(graph, items, ratings)
    print(centrality_stats["top_items"].to_string(index=False), f"\n{time.perf_counter() - t:.1f}s")

    step("Tương tác theo thời gian")
    temporal_stats = eda.temporal_analysis(ratings, parts)
    print(temporal_stats)

    top_items = centrality_stats.pop("top_items")
    summary = {
        "data": data_stats,
        "graph": graph_stats,
        "split": split_stats,
        "degree": degree_stats,
        "clustering": clustering_stats,
        "centrality": centrality_stats,
        "top_items": top_items.to_dict(orient="records"),
        "temporal": temporal_stats,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "summary.json").write_text(
        json.dumps(round_floats(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (REPORTS_DIR / "summary.md").write_text(render_markdown(summary, top_items), encoding="utf-8")
    print(f"\nXong sau {time.perf_counter() - started:.0f}s. Kết quả ở {REPORTS_DIR}")


def round_floats(value, digits=6):
    """Làm tròn số thực (6 chữ số có nghĩa) để sai khác ở chữ số cuối do thứ tự cộng
    không làm file kết quả đổi giữa các lần chạy."""
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [round_floats(v, digits) for v in value]
    return value


def render_markdown(s, top_items):
    d, g, sp, deg, cl, ce, te = (s["data"], s["graph"], s["split"], s["degree"],
                                 s["clustering"], s["centrality"], s["temporal"])
    pl_u, pl_i = deg["power_law"]["users"], deg["power_law"]["items"]
    lines = [
        "# Tóm tắt số liệu MovieLens 100K",
        "",
        "File này do `python -m src.pipeline` sinh ra, không sửa tay.",
        "",
        "## Dữ liệu và tiền xử lý",
        "",
        "| Bước | Kết quả |",
        "|---|---|",
        f"| Dữ liệu gốc | {d['raw_interactions']:,} tương tác, {d['raw_users']} người dùng, {d['raw_items']:,} phim |",
        f"| Ô thiếu trong bảng tương tác | {d['missing_values_ratings']} |",
        f"| Cặp (người dùng, phim) trùng đã bỏ | {d['duplicate_pairs_removed']} |",
        f"| Dòng rating/timestamp không hợp lệ đã bỏ | {d['invalid_rows_removed']} |",
        f"| Phim nhiễu (tên «unknown» hoặc thiếu ngày phát hành) | {d['noisy_items']} phim, {d['noisy_item_interactions_removed']} tương tác đã bỏ |",
        f"| Phim thiếu `video_release_date` (cột bỏ) | {d['items_missing_video_release_date']:,} |",
        f"| Lọc {d['k_core']}-core ({d['k_core_rounds']} vòng) | bỏ {d['k_core_interactions_removed']:,} tương tác |",
        f"| Sau xử lý | {d['interactions']:,} tương tác, {d['users']} người dùng, {d['items']:,} phim, mật độ {d['density']:.2%} |",
        "",
        "Phân bố rating: " + ", ".join(f"{k}★ {v:,}" for k, v in d["rating_counts"].items())
        + f". Số cạnh tích cực (rating ≥ {POSITIVE_RATING}): {g['positive_edges']:,}.",
        "",
        "## Đồ thị",
        "",
        f"- {g['nodes']:,} nút, {g['edges']:,} cạnh, hai phía: {g['is_bipartite']}, "
        f"số thành phần liên thông: {g['connected_components']}.",
        f"- Bậc người dùng: nhỏ nhất {deg['users']['min']}, trung vị {deg['users']['median']:.0f}, "
        f"trung bình {deg['users']['mean']:.1f}, lớn nhất {deg['users']['max']}.",
        f"- Bậc phim: nhỏ nhất {deg['items']['min']}, trung vị {deg['items']['median']:.0f}, "
        f"trung bình {deg['items']['mean']:.1f}, lớn nhất {deg['items']['max']}.",
        "",
        "## Luật lũy thừa",
        "",
        "| Phía | x_min | α (MLE) | KS | Tỉ lệ nút ở đuôi | R² log-log (đuôi) |",
        "|---|---|---|---|---|---|",
        f"| Người dùng | {pl_u['xmin']} | {pl_u['alpha']:.2f} | {pl_u['ks']:.3f} | {pl_u['tail_fraction']:.0%} | {pl_u['loglog_r2']:.3f} |",
        f"| Phim | {pl_i['xmin']} | {pl_i['alpha']:.2f} | {pl_i['ks']:.3f} | {pl_i['tail_fraction']:.0%} | {pl_i['loglog_r2']:.3f} |",
        "",
        "## Hệ số phân cụm",
        "",
        f"- Hệ số phân cụm thường (trung bình): {cl['standard_average']:.4f}.",
        f"- Hệ số phân cụm hai phía trung bình: người dùng {cl['bipartite_users']:.4f}, phim {cl['bipartite_items']:.4f}.",
        "",
        "## Độ trung tâm",
        "",
        f"Betweenness xấp xỉ với {ce['betweenness_k']} đỉnh nguồn lấy mẫu. "
        f"Trung bình: người dùng {ce['betweenness_mean_users']:.2e}, phim {ce['betweenness_mean_items']:.2e}; "
        f"1% nút có betweenness cao nhất chiếm {ce['betweenness_share_top_1pct']:.0%} tổng betweenness. "
        f"Tương quan Spearman giữa bậc và betweenness của phim: {ce['spearman_item_degree_betweenness']:.3f}. "
        f"Closeness trung bình của {len(top_items)} phim ít tương tác nhất: {ce['low_degree_items_mean_closeness']:.4f}.",
        "",
        "| Phim | Bậc | Rating TB | Degree centrality | Betweenness | Closeness |",
        "|---|---|---|---|---|---|",
    ]
    for row in top_items.itertuples(index=False):
        lines.append(f"| {row.title} | {row.degree} | {row.mean_rating} | {row.degree_centrality} | "
                     f"{row.betweenness} | {row.closeness} |")
    lines += [
        "",
        "## Thời gian và chia tập",
        "",
        f"- {te['weeks']} tuần có dữ liệu, trung vị {te['median_weekly_interactions']:,.0f} tương tác/tuần, "
        f"tuần cao nhất bắt đầu {te['peak_week']} với {te['peak_week_interactions']:,} tương tác.",
        f"- Khoảng thời gian từ lượt đánh giá đầu đến lượt cuối của mỗi người dùng: trung vị "
        f"{te['median_user_span_hours'] * 60:.0f} phút; {te['users_span_under_1_hour_pct']:.1f}% dưới 1 giờ, "
        f"{te['users_span_under_1_day_pct']:.1f}% dưới 1 ngày, {te['users_span_over_30_days_pct']:.1f}% trên 30 ngày.",
        "",
        "| Tập | Tương tác | Người dùng | Phim | Từ | Đến | Người dùng mới | Phim mới |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in ("train", "val", "test"):
        p = sp[name]
        lines.append(f"| {name} | {p['interactions']:,} | {p['users']} | {p['items']:,} | {p['start']} | "
                     f"{p['end']} | {p.get('new_users', '—')} | {p.get('new_items', '—')} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
