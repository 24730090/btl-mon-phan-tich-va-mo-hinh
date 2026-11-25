"""Chạy toàn bộ phần dữ liệu: tải → tiền xử lý → dựng đồ thị đa quan hệ → phân tích đồ thị.

Chạy từ thư mục gốc repo:  python -m src.pipeline
Kết quả: reports/figures/*.png, reports/summary.json, reports/summary.md.
"""

import json
import time

from . import eda
from .config import MIN_PAIRS_PER_RELATION, REPORTS_DIR, TOP_N
from .download import download_biosnap
from .graph import build_layers
from .preprocess import preprocess


def step(message):
    print(f"\n== {message}")
    return time.perf_counter()


def main():
    started = time.perf_counter()

    step("Tải dữ liệu Decagon từ BioSNAP")
    paths = download_biosnap()

    step("Tiền xử lý")
    tables, data_stats = preprocess(paths)
    print(data_stats)

    step("Dựng đồ thị đa quan hệ")
    layers = build_layers(tables)
    components = eda.component_analysis(layers)
    print(components)

    t = step("Thống kê theo loại quan hệ")
    relation_stats = eda.relation_analysis(tables, layers)
    print(relation_stats["top_table"].to_string(index=False), f"\n{time.perf_counter() - t:.1f}s")

    t = step("Bậc và luật lũy thừa")
    degree_stats = eda.degree_analysis(layers)
    print(f"{time.perf_counter() - t:.1f}s")

    t = step("Hệ số phân cụm")
    clustering_stats = eda.clustering_analysis(layers)
    print(clustering_stats, f"{time.perf_counter() - t:.1f}s")

    t = step("Độ trung tâm")
    centrality_stats = eda.centrality_analysis(layers)
    print(centrality_stats["top_bridges"].to_string(index=False), f"\n{time.perf_counter() - t:.1f}s")

    step("Đồ thị con nhiều quan hệ")
    subgraph_stats = eda.draw_multirelational_subgraph(tables, layers)
    print(subgraph_stats)

    tables_out = {
        "top_relations": relation_stats.pop("top_table"),
        "top_proteins": centrality_stats.pop("top_proteins"),
        "top_drugs": centrality_stats.pop("top_drugs"),
        "top_bridges": centrality_stats.pop("top_bridges"),
    }
    summary = {
        "data": data_stats,
        "components": components,
        "relations": relation_stats,
        "degree": degree_stats,
        "clustering": clustering_stats,
        "centrality": centrality_stats,
        "subgraph": subgraph_stats,
        "tables": {k: v.to_dict(orient="records") for k, v in tables_out.items()},
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "summary.json").write_text(
        json.dumps(round_floats(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (REPORTS_DIR / "summary.md").write_text(render_markdown(summary, tables_out), encoding="utf-8")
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


def power_law_row(label, fit):
    if not fit:
        return f"| {label} | — | — | — | — | — |"
    return (f"| {label} | {fit['xmin']} | {fit['alpha']:.2f} | {fit['ks']:.3f} | "
            f"{fit['tail_fraction']:.0%} | {fit['loglog_r2']:.3f} |")


def render_markdown(s, t):
    d, comp, rel, deg, cl, ce, sub = (s["data"], s["components"], s["relations"], s["degree"],
                                      s["clustering"], s["centrality"], s["subgraph"])
    stats, pl = deg["stats"], deg["power_law"]
    lines = [
        "# Tóm tắt số liệu Decagon (BioSNAP)",
        "",
        "File này do `python -m src.pipeline` sinh ra, không sửa tay.",
        "",
        "## Dữ liệu và tiền xử lý",
        "",
        "| Bước | Kết quả |",
        "|---|---|",
        f"| Dữ liệu gốc | PPI {d['raw_ppi_edges']:,} cạnh; thuốc – đích {d['raw_target_edges']:,} cạnh; "
        f"thuốc – thuốc {d['raw_polypharmacy_rows']:,} dòng (cặp thuốc, tác dụng phụ) trên "
        f"{d['raw_polypharmacy_pairs']:,} cặp, {d['raw_drugs_polypharmacy']} thuốc, {d['raw_side_effects']:,} loại tác dụng phụ |",
        f"| Ô thiếu | {d['missing_values']} |",
        f"| Vòng lặp (nút nối với chính nó) đã bỏ | PPI {d['ppi_self_loops_removed']}, thuốc – thuốc {d['poly_self_loops_removed']} |",
        f"| Cạnh trùng (kể cả cạnh lưu hai chiều) đã bỏ | PPI {d['ppi_duplicates_removed']}, thuốc – đích {d['target_duplicates_removed']}, thuốc – thuốc {d['poly_duplicates_removed']} |",
        f"| Loại tác dụng phụ hiếm (dưới {MIN_PAIRS_PER_RELATION} cặp thuốc) đã bỏ | {d['side_effects_removed_rare']} loại, {d['rare_side_effect_rows_removed']:,} dòng |",
        f"| Sau xử lý | {d['drugs']} thuốc, {d['proteins']:,} protein; PPI {d['ppi_edges']:,} cạnh; thuốc – đích {d['target_edges']:,} cạnh "
        f"({d['drugs_with_targets']} thuốc có đích); thuốc – thuốc {d['polypharmacy_rows']:,} cạnh theo loại trên {d['polypharmacy_pairs']:,} cặp, {d['side_effects']} loại quan hệ |",
        f"| Protein đích không có trong mạng PPI | {d['target_genes_not_in_ppi']} |",
        "",
        "## Đồ thị và thành phần liên thông",
        "",
        "| Đồ thị | Nút | Cạnh | Mật độ | Thành phần liên thông | Thành phần lớn nhất | Nút cô lập |",
        "|---|---|---|---|---|---|---|",
    ]
    names = {"ppi": "Protein – protein", "dti": "Thuốc – protein đích (hai phía)",
             "ddi": "Thuốc – thuốc (gộp các loại tác dụng phụ)", "combined": "Tổng hợp ba lớp"}
    for key, label in names.items():
        c = comp[key]
        lines.append(f"| {label} | {c['nodes']:,} | {c['edges']:,} | {c['density']:.4f} | {c['components']} | "
                     f"{c['largest']:,} ({c['largest_fraction']:.2%}) | {c['isolated_nodes']} |")
    lines += [
        "",
        "## Thống kê theo loại quan hệ",
        "",
        f"- {rel['relations']} loại tác dụng phụ; số cặp thuốc mỗi loại: nhỏ nhất {rel['pairs_per_relation']['min']}, "
        f"trung vị {rel['pairs_per_relation']['median']:,.0f}, trung bình {rel['pairs_per_relation']['mean']:,.0f}, "
        f"lớn nhất {rel['pairs_per_relation']['max']:,}.",
        f"- Mỗi cặp thuốc có trung vị {rel['pair_weight']['median']:.0f} loại tác dụng phụ (trung bình "
        f"{rel['pair_weight']['mean']:.1f}, lớn nhất {rel['pair_weight']['max']}); "
        f"{rel['pairs_with_over_100_relations_pct']:.1f}% số cặp có trên 100 loại.",
        "",
        f"{TOP_N} loại quan hệ lớn nhất (mật độ = số cặp / số cặp thuốc có thể có):",
        "",
        "| Mã | Tác dụng phụ | Số cặp thuốc | Số thuốc liên quan | Mật độ |",
        "|---|---|---|---|---|",
    ]
    for r in t["top_relations"].itertuples(index=False):
        lines.append(f"| {r.relation} | {r.name} | {r.pairs:,} | {r.drugs} | {r.density:.3f} |")
    lines += [
        "",
        "## Bậc",
        "",
        "| Phân bố bậc | Nhỏ nhất | Trung vị | Trung bình | Lớn nhất |",
        "|---|---|---|---|---|",
    ]
    labels = {"ppi": "Protein trong mạng PPI", "ddi": "Thuốc trong mạng thuốc – thuốc",
              "drug_targets": "Số đích của mỗi thuốc", "target_drugs": "Số thuốc nhắm vào mỗi protein đích"}
    for key, label in labels.items():
        v = stats[key]
        lines.append(f"| {label} | {v['min']} | {v['median']:.0f} | {v['mean']:.1f} | {v['max']} |")
    lines += [
        "",
        "## Luật lũy thừa",
        "",
        "| Phân bố | x_min | α (MLE) | KS | Tỉ lệ nút ở đuôi | R² log-log (đuôi) |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in labels.items():
        lines.append(power_law_row(label, pl[key]))
    lines.append(power_law_row("Kích thước loại quan hệ (số cặp)", rel["size_power_law"]))
    lines += [
        "",
        "## Hệ số phân cụm",
        "",
        f"- Mạng PPI: trung bình {cl['ppi_average']:.4f}, transitivity {cl['ppi_transitivity']:.4f} "
        f"(mật độ {comp['ppi']['density']:.4f}).",
        f"- Mạng thuốc – thuốc: trung bình {cl['ddi_average']:.4f}, transitivity {cl['ddi_transitivity']:.4f} "
        f"(mật độ {comp['ddi']['density']:.4f}).",
        f"- Mạng thuốc – đích (hai phía, không có tam giác nên hệ số thường {cl['dti_standard_average']:.4f}); "
        f"hệ số phân cụm hai phía: thuốc {cl['dti_bipartite_drugs']:.4f}, protein {cl['dti_bipartite_proteins']:.4f}.",
        "",
        "## Độ trung tâm",
        "",
        f"Betweenness mạng PPI và mạng tổng hợp xấp xỉ với {ce['betweenness_k']} đỉnh nguồn lấy mẫu; "
        f"mạng thuốc – thuốc tính chính xác. 1% nút có betweenness cao nhất chiếm "
        f"{ce['top_1pct_share_ppi']:.0%} tổng betweenness ở mạng PPI và {ce['top_1pct_share_ddi']:.0%} ở mạng thuốc – thuốc. "
        f"Tương quan Spearman giữa bậc và betweenness: PPI {ce['spearman_ppi']:.3f}, thuốc – thuốc {ce['spearman_ddi']:.3f}.",
        "",
        f"{TOP_N} protein bậc cao nhất trong mạng PPI (mã Entrez):",
        "",
        "| Protein | Bậc | Degree centrality | Betweenness | Closeness | Số thuốc nhắm vào |",
        "|---|---|---|---|---|---|",
    ]
    for r in t["top_proteins"].itertuples(index=False):
        lines.append(f"| {r.protein} | {r.degree} | {r.degree_centrality} | {r.betweenness} | "
                     f"{r.closeness} | {r.targeting_drugs} |")
    lines += [
        "",
        f"{TOP_N} thuốc bậc cao nhất trong mạng thuốc – thuốc (mã STITCH):",
        "",
        "| Thuốc | Số thuốc tương tác | Tổng số loại tác dụng phụ | Degree centrality | Betweenness | Closeness | Số đích |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in t["top_drugs"].itertuples(index=False):
        lines.append(f"| {r.drug} | {r.degree} | {r.side_effect_types:,} | {r.degree_centrality} | "
                     f"{r.betweenness} | {r.closeness} | {r.targets} |")
    lines += [
        "",
        f"{TOP_N} nút có betweenness cao nhất trong mạng tổng hợp ba lớp (nút nối các lớp):",
        "",
        "| Nút | Loại | Bậc | Betweenness | Bậc PPI | Bậc thuốc – thuốc | Bậc thuốc – đích |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in t["top_bridges"].itertuples(index=False):
        lines.append(f"| {r.node} | {r.type} | {r.degree} | {r.betweenness} | {r.ppi_degree} | "
                     f"{r.ddi_degree} | {r.target_degree} |")
    lines += [
        "",
        "## Đồ thị con minh hoạ",
        "",
        f"{sub['drugs']} thuốc có nhiều protein đích nhất, {sub['proteins']} protein đích (mỗi thuốc lấy tối đa 2 đích có bậc PPI cao nhất); "
        f"{sub['drug_drug_edges']} cạnh thuốc – thuốc thuộc {len(sub['relations_shown'])} loại tác dụng phụ phổ biến nhất "
        f"và {sub['ppi_edges']} cạnh PPI giữa các protein này.",
        "",
    ]
    return "\n".join(lines)




if __name__ == "__main__":
    main()
