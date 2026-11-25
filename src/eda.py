"""Phân tích khám phá mạng sinh học đa quan hệ bằng các độ đo đã học trên lớp:
thống kê theo loại quan hệ, bậc và luật lũy thừa, thành phần liên thông, hệ số phân cụm,
degree / betweenness / closeness centrality, và hình đồ thị con nhiều quan hệ.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.patches import FancyArrowPatch
from networkx.algorithms import bipartite

from .config import FIGURES_DIR, K_BETWEENNESS, SEED, TOP_N, TOP_RELATIONS
from .preprocess import drug_node

DRUG_COLOR = "#f58518"
PROTEIN_COLOR = "#4c78a8"
RELATION_COLORS = ["#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def describe(values):
    values = np.asarray(values)
    return {"min": int(values.min()), "max": int(values.max()),
            "mean": float(values.mean()), "median": float(np.median(values))}


# ---------------------------------------------------------------- loại quan hệ

def relation_analysis(tables, layers):
    poly, relations = tables["poly"], tables["relations"]
    ddi = relations[relations["kind"] == "drug-drug"].sort_values(
        ["edges", "relation"], ascending=[False, True]).reset_index(drop=True)
    sizes = ddi["edges"].to_numpy()
    n_drugs = layers["ddi"].number_of_nodes()
    possible_pairs = n_drugs * (n_drugs - 1) / 2

    rows = []
    for row in ddi.head(TOP_N).itertuples(index=False):
        subset = poly[poly["se_id"] == row.relation.removeprefix("se:")]
        involved = len(set(subset["drug_1"]) | set(subset["drug_2"]))
        rows.append({"relation": row.relation, "name": row.name, "pairs": int(row.edges),
                     "drugs": involved, "density": float(row.edges / possible_pairs)})
    top_table = pd.DataFrame(rows)

    pair_weights = np.array([d["weight"] for _, _, d in layers["ddi"].edges(data=True)])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    top = ddi.head(20).iloc[::-1]
    axes[0].barh(top["name"], top["edges"], color=DRUG_COLOR)
    axes[0].set_xlabel("Số cặp thuốc có tác dụng phụ này")
    axes[0].set_title("20 loại tác dụng phụ phổ biến nhất")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[1].loglog(np.arange(1, len(sizes) + 1), sizes, ".", ms=4, color=DRUG_COLOR)
    axes[1].set_xlabel("Hạng của loại quan hệ (log)")
    axes[1].set_ylabel("Số cặp thuốc (log)")
    axes[1].set_title(f"Kích thước {len(sizes)} loại quan hệ")
    axes[2].hist(pair_weights, bins=50, color=DRUG_COLOR, edgecolor="white")
    axes[2].set_xlabel("Số loại tác dụng phụ của một cặp thuốc")
    axes[2].set_ylabel("Số cặp thuốc")
    axes[2].set_title("Số quan hệ trên mỗi cặp thuốc")
    save(fig, "relation_distribution.png")

    return {
        "relations": len(sizes),
        "pairs_per_relation": describe(sizes),
        "size_power_law": fit_power_law(sizes),
        "pair_weight": describe(pair_weights),
        "pairs_with_over_100_relations_pct": float((pair_weights > 100).mean() * 100),
        "top_table": top_table,
    }


# ---------------------------------------------------------------- bậc

def ccdf_points(degrees):
    degrees = np.sort(np.asarray(degrees))
    values = np.unique(degrees)
    ccdf = (len(degrees) - np.searchsorted(degrees, values, side="left")) / len(degrees)
    return values, ccdf


def fit_power_law(degrees):
    """Ước lượng α theo MLE rời rạc xấp xỉ (Clauset, Shalizi, Newman 2009),
    chọn x_min sao cho khoảng cách KS giữa dữ liệu đuôi và mô hình nhỏ nhất.
    Kèm R² của đường thẳng khớp CCDF trên log-log ở phần đuôi để tham khảo.
    """
    degrees = np.sort(np.asarray(degrees, dtype=float))
    degrees = degrees[degrees > 0]
    best = None
    for xmin in np.unique(degrees)[:-5]:
        tail = degrees[degrees >= xmin]
        if len(tail) < 50:
            break
        alpha = 1 + len(tail) / np.sum(np.log(tail / (xmin - 0.5)))
        values, empirical = ccdf_points(tail)
        ks = np.max(np.abs(empirical - (values / xmin) ** (1 - alpha)))
        if best is None or ks < best["ks"]:
            best = {"xmin": int(xmin), "alpha": float(alpha), "ks": float(ks), "tail_size": int(len(tail))}
    if best is None:
        return None

    tail = degrees[degrees >= best["xmin"]]
    x, ccdf = ccdf_points(tail)
    slope, intercept = np.polyfit(np.log(x), np.log(ccdf[x > 0]), 1)
    log_ccdf = np.log(ccdf)
    residual = np.sum((log_ccdf - (slope * np.log(x) + intercept)) ** 2)
    total = np.sum((log_ccdf - log_ccdf.mean()) ** 2)
    best["loglog_r2"] = float(1 - residual / total)
    best["tail_fraction"] = float(len(tail) / len(degrees))
    return best


def degree_arrays(layers):
    ppi, ddi, dti = layers["ppi"], layers["ddi"], layers["dti"]
    drugs_in_dti = [n for n, d in dti.nodes(data=True) if d["node_type"] == "drug"]
    proteins_in_dti = [n for n, d in dti.nodes(data=True) if d["node_type"] == "protein"]
    return {
        "ppi": ("Protein trong mạng PPI", [d for _, d in ppi.degree()], PROTEIN_COLOR),
        "ddi": ("Thuốc trong mạng thuốc – thuốc", [d for _, d in ddi.degree()], DRUG_COLOR),
        "drug_targets": ("Số protein đích của mỗi thuốc", [dti.degree(n) for n in drugs_in_dti], DRUG_COLOR),
        "target_drugs": ("Số thuốc nhắm vào mỗi protein đích", [dti.degree(n) for n in proteins_in_dti], PROTEIN_COLOR),
    }


def degree_analysis(layers):
    series = degree_arrays(layers)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (label, deg, color) in zip(axes.ravel(), series.values()):
        ax.hist(deg, bins=50, color=color, edgecolor="white")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Bậc")
        ax.set_ylabel("Số nút")
    fig.tight_layout()
    save(fig, "degree_histogram.png")

    fits, summary = {}, {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (key, (label, deg, color)) in zip(axes.ravel(), series.items()):
        deg = np.asarray(deg)
        fit = fit_power_law(deg)
        fits[key], summary[key] = fit, describe(deg)
        x, ccdf = ccdf_points(deg)
        ax.loglog(x[x > 0], ccdf[x > 0], "o", ms=3, color=color, alpha=0.7, label="dữ liệu")
        title = label
        if fit:
            tail = x[x >= fit["xmin"]]
            scale = (deg >= fit["xmin"]).mean()
            ax.loglog(tail, scale * (tail / fit["xmin"]) ** (1 - fit["alpha"]), "--", color="black",
                      label=f"α = {fit['alpha']:.2f}, x_min = {fit['xmin']}")
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Bậc k (log)")
        ax.set_ylabel("P(bậc ≥ k) (log)")
    fig.tight_layout()
    save(fig, "degree_ccdf_loglog.png")
    return {"stats": summary, "power_law": fits}


# ---------------------------------------------------------------- liên thông

def component_analysis(layers):
    out = {}
    for key, graph in layers.items():
        comps = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
        out[key] = {
            "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
            "density": float(nx.density(graph)),
            "components": len(comps), "largest": comps[0],
            "largest_fraction": float(comps[0] / graph.number_of_nodes()),
            "isolated_nodes": int(sum(1 for c in comps if c == 1)),
        }
    return out


# ---------------------------------------------------------------- phân cụm

def clustering_sparse(graph, block=2000):
    """Hệ số phân cụm địa phương bằng ma trận thưa: số tam giác của v = (A²∘A) cộng theo hàng / 2.
    Nút bậc < 2 tính 0, giống networkx. Trả về (trung bình, transitivity)."""
    nodes = sorted(graph.nodes)
    a = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight=None, format="csr", dtype=np.float64)
    degree = np.asarray(a.sum(axis=1)).ravel()
    triangles = np.zeros(len(nodes))
    for start in range(0, len(nodes), block):
        rows = a[start:start + block]
        triangles[start:start + block] = np.asarray((rows @ a).multiply(rows).sum(axis=1)).ravel() / 2
    pairs = degree * (degree - 1) / 2
    local = np.divide(triangles, pairs, out=np.zeros_like(triangles), where=pairs > 0)
    return float(local.mean()), float(triangles.sum() / pairs.sum())


def clustering_analysis(layers):
    ppi_avg, ppi_trans = clustering_sparse(layers["ppi"])
    ddi_avg, ddi_trans = clustering_sparse(layers["ddi"])
    dti = layers["dti"]
    drugs = [n for n, d in dti.nodes(data=True) if d["node_type"] == "drug"]
    proteins = [n for n, d in dti.nodes(data=True) if d["node_type"] == "protein"]
    return {
        "ppi_average": ppi_avg, "ppi_transitivity": ppi_trans,
        "ddi_average": ddi_avg, "ddi_transitivity": ddi_trans,
        "dti_standard_average": float(nx.average_clustering(dti)),
        "dti_bipartite_drugs": float(bipartite.average_clustering(dti, drugs)),
        "dti_bipartite_proteins": float(bipartite.average_clustering(dti, proteins)),
    }


# ---------------------------------------------------------------- độ trung tâm

def centrality_analysis(layers):
    ppi, ddi, dti, combined = layers["ppi"], layers["ddi"], layers["dti"], layers["combined"]

    bet_ppi = nx.betweenness_centrality(ppi, k=K_BETWEENNESS, seed=SEED, normalized=True)
    bet_ddi = nx.betweenness_centrality(ddi, normalized=True)  # 645 nút: tính chính xác
    bet_all = nx.betweenness_centrality(combined, k=K_BETWEENNESS, seed=SEED, normalized=True)
    deg_c_ppi = nx.degree_centrality(ppi)
    deg_c_ddi = nx.degree_centrality(ddi)
    close_ddi = nx.closeness_centrality(ddi)

    def rank(graph, count):
        return sorted(graph.nodes, key=lambda n: (-graph.degree(n), n))[:count]

    rows = []
    for node in rank(ppi, TOP_N):
        rows.append({
            "protein": node.removeprefix("protein:"), "degree": ppi.degree(node),
            "degree_centrality": round(deg_c_ppi[node], 4),
            "betweenness": round(bet_ppi[node], 5),
            "closeness": round(nx.closeness_centrality(ppi, u=node), 4),
            "targeting_drugs": dti.degree(node) if node in dti else 0,
        })
    top_proteins = pd.DataFrame(rows)

    rows = []
    for node in rank(ddi, TOP_N):
        rows.append({
            "drug": node.removeprefix("drug:"), "degree": ddi.degree(node),
            "side_effect_types": int(ddi.degree(node, weight="weight")),
            "degree_centrality": round(deg_c_ddi[node], 4),
            "betweenness": round(bet_ddi[node], 5),
            "closeness": round(close_ddi[node], 4),
            "targets": dti.degree(node) if node in dti else 0,
        })
    top_drugs = pd.DataFrame(rows)

    rows = []
    for node in sorted(combined.nodes, key=lambda n: (-bet_all[n], n))[:TOP_N]:
        kind = combined.nodes[node]["node_type"]
        rows.append({
            "node": node, "type": kind,
            "degree": combined.degree(node), "betweenness": round(bet_all[node], 5),
            "ppi_degree": ppi.degree(node) if kind == "protein" else 0,
            "ddi_degree": ddi.degree(node) if kind == "drug" else 0,
            "target_degree": dti.degree(node) if node in dti else 0,
        })
    top_bridges = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, graph, bet, color, title in [
        (axes[0], ppi, bet_ppi, PROTEIN_COLOR, f"Mạng PPI (betweenness xấp xỉ, k = {K_BETWEENNESS})"),
        (axes[1], ddi, bet_ddi, DRUG_COLOR, "Mạng thuốc – thuốc (betweenness chính xác)"),
    ]:
        nodes = sorted(graph.nodes)
        deg = np.array([graph.degree(n) for n in nodes])
        b = np.array([bet[n] for n in nodes])
        positive = (b > 0) & (deg > 0)
        ax.scatter(deg[positive], b[positive], s=6, color=color, alpha=0.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Bậc (log)")
        ax.set_ylabel("Betweenness (log)")
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    save(fig, "degree_vs_betweenness.png")

    def spearman(graph, bet):
        nodes = sorted(graph.nodes)
        return float(pd.Series([graph.degree(n) for n in nodes]).corr(
            pd.Series([bet[n] for n in nodes]), method="spearman"))

    def top_share(bet):
        values = np.sort(np.array(list(bet.values())))[::-1]
        return float(values[:max(1, len(values) // 100)].sum() / values.sum())

    return {
        "betweenness_k": K_BETWEENNESS,
        "spearman_ppi": spearman(ppi, bet_ppi),
        "spearman_ddi": spearman(ddi, bet_ddi),
        "top_1pct_share_ppi": top_share(bet_ppi),
        "top_1pct_share_ddi": top_share(bet_ddi),
        "top_proteins": top_proteins, "top_drugs": top_drugs, "top_bridges": top_bridges,
    }


# ---------------------------------------------------------------- đồ thị con nhiều quan hệ

def draw_multirelational_subgraph(tables, layers, n_drugs=6, targets_per_drug=2):
    """Vẽ đồ thị con: vài thuốc có nhiều đích nhất; cạnh thuốc – thuốc tô màu theo loại tác dụng phụ
    (các loại phổ biến nhất), cạnh thuốc → protein màu xám, cạnh protein – protein nét đứt."""
    ppi, dti = layers["ppi"], layers["dti"]
    poly, relations = tables["poly"], tables["relations"]
    top = relations[relations["kind"] == "drug-drug"].sort_values(
        ["edges", "relation"], ascending=[False, True]).head(TOP_RELATIONS)
    top_ids = [r.removeprefix("se:") for r in top["relation"]]
    top_names = dict(zip(top_ids, top["name"]))

    target_drugs = sorted((n for n, d in dti.nodes(data=True) if d["node_type"] == "drug"),
                          key=lambda n: (-dti.degree(n), n))
    chosen = target_drugs[:n_drugs]
    chosen_ids = {n.removeprefix("drug:") for n in chosen}
    proteins = []
    for drug in chosen:
        ranked = sorted(dti.neighbors(drug), key=lambda p: (-ppi.degree(p) if p in ppi else 0, p))
        proteins += [p for p in ranked[:targets_per_drug] if p not in proteins]

    edges = poly[poly["drug_1"].isin(chosen_ids) & poly["drug_2"].isin(chosen_ids)
                 & poly["se_id"].isin(top_ids)]

    graph = nx.Graph()
    graph.add_nodes_from(chosen)
    graph.add_nodes_from(proteins)
    for d in chosen:
        for p in dti.neighbors(d):
            if p in proteins:
                graph.add_edge(d, p)
    for a, b in ppi.subgraph(proteins).edges:
        graph.add_edge(a, b)
    pos = nx.spring_layout(graph, seed=SEED, k=1.6 / np.sqrt(graph.number_of_nodes()), iterations=300)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    for a, b in ppi.subgraph(proteins).edges:
        ax.plot(*zip(pos[a], pos[b]), ls=":", color="#7f9fc4", lw=1.2, zorder=1)
    for d in chosen:
        for p in dti.neighbors(d):
            if p in proteins:
                ax.add_patch(FancyArrowPatch(pos[d], pos[p], arrowstyle="-|>", mutation_scale=10,
                                             color="#999999", lw=1, shrinkA=9, shrinkB=9, zorder=2))
    rads = np.linspace(-0.35, 0.35, len(top_ids))
    for rad, color, se_id in zip(rads, RELATION_COLORS, top_ids):
        for row in edges[edges["se_id"] == se_id].itertuples(index=False):
            ax.add_patch(FancyArrowPatch(pos[drug_node(row.drug_1)], pos[drug_node(row.drug_2)],
                                         arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
                                         color=color, lw=1.4, alpha=0.85, zorder=3))
    nx.draw_networkx_nodes(graph, pos, nodelist=chosen, node_color=DRUG_COLOR, node_size=520,
                           node_shape="s", ax=ax)
    nx.draw_networkx_nodes(graph, pos, nodelist=proteins, node_color=PROTEIN_COLOR, node_size=380, ax=ax)
    labels = {n: n.split(":")[1][-6:] if n.startswith("drug") else n.split(":")[1] for n in graph.nodes}
    nx.draw_networkx_labels(graph, pos, labels, font_size=6, ax=ax)
    handles = [plt.Line2D([], [], color=c, lw=2, label=top_names[i])
               for c, i in zip(RELATION_COLORS, top_ids)]
    handles += [plt.Line2D([], [], color="#999999", lw=1, label="thuốc → protein đích"),
                plt.Line2D([], [], color="#7f9fc4", lw=1.2, ls=":", label="protein – protein"),
                plt.Line2D([], [], marker="s", color="w", markerfacecolor=DRUG_COLOR, ms=10, label="thuốc"),
                plt.Line2D([], [], marker="o", color="w", markerfacecolor=PROTEIN_COLOR, ms=9, label="protein")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8,
              title="Loại quan hệ (cạnh thuốc – thuốc)")
    ax.set_title(f"Đồ thị con: {len(chosen)} thuốc có nhiều đích nhất, {len(proteins)} protein đích")
    ax.axis("off")
    save(fig, "multirelational_subgraph.png")
    return {"drugs": len(chosen), "proteins": len(proteins), "drug_drug_edges": int(len(edges)),
            "ppi_edges": int(ppi.subgraph(proteins).number_of_edges()),
            "relations_shown": [top_names[i] for i in top_ids]}
