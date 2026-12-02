"""Bảng, hình và báo cáo của phần mô hình: so sánh mô hình, ROC theo loại quan hệ, thí nghiệm nhiễu,
t-SNE của Z, ví dụ diễn giải. Gọi từ src/train.py."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch

from . import explain, metrics, split
from .config import FIGURES_DIR, MODEL_REPORTS_DIR, TOP_RELATIONS
from .eda import DRUG_COLOR, PROTEIN_COLOR, RELATION_COLORS
from .models import message_graph
from .tsne import tsne

MODEL_COLORS = {"distmult": "#7f7f7f", "gcn": "#8c564b", "gae": "#4c78a8", "vgae": "#d62728"}
NOISE_LEVELS = {"add": [0.2, 0.5], "drop": [0.3, 0.6]}


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def round_floats(value, digits=4):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [round_floats(v, digits) for v in value]
    return value


# ---------------------------------------------------------------- thí nghiệm nhiễu

def noise_experiment(graph, args, device, run_one):
    """Huấn luyện GAE và VGAE trên đồ thị train bị nhiễu rồi đo trên tập test sạch."""
    settings = [("clean", 0.0)] + [(kind, p) for kind, levels in NOISE_LEVELS.items() for p in levels]
    rows = []
    for kind, p in settings:
        for seed in range(args.seed, args.seed + args.noise_seeds):
            rng = np.random.default_rng(seed)
            if kind == "add":
                train = split.add_fake_edges(graph.train, graph, p, rng)
            elif kind == "drop":
                train = split.drop_edges(graph.train, p, rng)
            else:
                train = graph.train
            for name in ("gae", "vgae"):
                result = run_one(graph, name, train, args.noise_epochs, seed, device, args.kl_weight, lambda *_: None)
                t = result["table"]
                rows.append({"noise": kind, "level": p, "seed": seed, "model": name,
                             "train_edges": len(train), "auroc_macro": float(t["auroc"].mean()),
                             "auprc_macro": float(t["auprc"].mean()), "auroc_overall": result["overall"]["auroc"],
                             "seconds": result["info"]["seconds"]})
                print(f"  noise={kind} p={p} seed={seed} {name}: AUROC (TB theo loại) {rows[-1]['auroc_macro']:.4f}"
                      f"  ({rows[-1]['seconds']:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(MODEL_REPORTS_DIR / "noise_results.csv", index=False)
    return table


def noise_summary(table):
    grouped = table.groupby(["noise", "level", "model"])["auroc_macro"].agg(["mean", "std"]).reset_index()
    return grouped


def plot_noise(table):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    clean = table[table["noise"] == "clean"]
    for ax, kind, title in zip(axes, ("add", "drop"), ("Thêm cạnh sai vào tập train", "Xoá ngẫu nhiên cạnh train")):
        for name, label in (("gae", "GAE"), ("vgae", "VGAE")):
            part = pd.concat([clean[clean["model"] == name], table[(table["noise"] == kind) & (table["model"] == name)]])
            agg = part.groupby("level")["auroc_macro"].agg(["mean", "std", "min", "max"]).reset_index()
            ax.errorbar(agg["level"], agg["mean"], yerr=agg["std"].fillna(0), marker="o", capsize=4,
                        color=MODEL_COLORS[name], label=label)
        ax.set_title(title)
        ax.set_xlabel("tỉ lệ nhiễu (so với số cạnh train)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("AUROC test (trung bình theo loại quan hệ)")
    axes[0].legend()
    fig.tight_layout()
    save(fig, "model_noise.png")


# ---------------------------------------------------------------- ROC, t-SNE, diễn giải

def plot_roc(graph, results):
    rel = graph.relations
    se_top = rel[rel["kind"] == "drug-drug"].head(TOP_RELATIONS)["id"].tolist()
    panels = se_top + [0, 1]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, r in zip(axes.ravel(), panels):
        for name, res in results.items():
            sp, sn = res["scores"]
            p, n = sp[graph.test[:, 1] == r], sn[graph.test_neg[:, 1] == r]
            labels = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
            scores = np.concatenate([p, n])
            fpr, tpr = metrics.roc_curve(labels, scores)
            ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=1.4,
                    label=f"{name.upper() if name in ('gae', 'vgae') else name} ({metrics.auroc(labels, scores):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"{rel.loc[r, 'name']}\n({rel.loc[r, 'relation']}, {int((graph.test[:, 1] == r).sum()):,} cạnh test)",
                     fontsize=9)
        ax.set_xlabel("Tỉ lệ dương giả")
        ax.set_ylabel("Tỉ lệ dương thật")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Đường ROC trên tập test: 5 loại tác dụng phụ phổ biến nhất, protein – protein, thuốc – đích")
    fig.tight_layout()
    save(fig, "model_roc_top5.png")


def ppi_communities(graph, train_edges, seed):
    """Cộng đồng Louvain của mạng PPI (chỉ cạnh train): nhãn nhóm protein theo cấu trúc, thay cho nhãn chức năng
    mà dữ liệu không có."""
    ppi = train_edges[train_edges[:, 1] == 0]
    g = nx.Graph()
    g.add_edges_from(zip(ppi[:, 0].tolist(), ppi[:, 2].tolist()))
    groups = nx.community.louvain_communities(g, seed=seed)
    label = np.full(graph.n_nodes, -1)
    for rank, members in enumerate(sorted(groups, key=len, reverse=True)):
        label[list(members)] = rank
    return label


def knn_purity(z, label, k=10):
    """Tỉ lệ k láng giềng gần nhất (khoảng cách Euclid trong Z) cùng cộng đồng với protein đó,
    và mức ngẫu nhiên Σ p_c² để so."""
    z = torch.from_numpy(z)
    valid = np.flatnonzero(label >= 0)
    z, lab = z[valid], torch.from_numpy(label[valid])
    hits = 0.0
    for chunk in range(0, len(z), 2000):
        d = torch.cdist(z[chunk:chunk + 2000], z)
        d[torch.arange(d.shape[0]), torch.arange(chunk, chunk + d.shape[0])] = float("inf")
        nn_idx = d.topk(k, largest=False).indices
        hits += (lab[nn_idx] == lab[chunk:chunk + 2000, None]).float().sum().item()
    shares = np.bincount(label[valid]) / len(valid)
    return hits / (len(z) * k), float((shares ** 2).sum())


def plot_tsne(graph, name, z, train_edges, seed, max_proteins=2000):
    rng = np.random.default_rng(seed)
    label = ppi_communities(graph, train_edges, seed)
    protein_ids = np.arange(graph.n_drugs, graph.n_nodes)
    deg = np.bincount(train_edges[train_edges[:, 1] == 0][:, [0, 2]].ravel(), minlength=graph.n_nodes)
    protein_ids = protein_ids[deg[protein_ids] > 0]
    top = np.argsort(np.bincount(label[protein_ids][label[protein_ids] >= 0]))[::-1][:6]
    sample = rng.choice(protein_ids, min(max_proteins, len(protein_ids)), replace=False)
    drugs = np.arange(graph.n_drugs)
    ids = np.concatenate([drugs, sample])
    xy = tsne(z[ids], seed=seed)
    is_drug = np.arange(len(ids)) < graph.n_drugs
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(*xy[~is_drug].T, s=5, c=PROTEIN_COLOR, alpha=0.5, label=f"protein ({(~is_drug).sum():,} mẫu)")
    axes[0].scatter(*xy[is_drug].T, s=9, c=DRUG_COLOR, alpha=0.8, label=f"thuốc ({is_drug.sum()})")
    axes[0].set_title("Theo loại nút")
    axes[0].legend(markerscale=2)
    prot_xy, prot_label = xy[~is_drug], label[sample]
    other = ~np.isin(prot_label, top)
    axes[1].scatter(*prot_xy[other].T, s=4, c="#cccccc", alpha=0.5, label="cộng đồng khác")
    sizes = {c: int((label[protein_ids] == c).sum()) for c in top}
    for color, c in zip(RELATION_COLORS, top):
        mask = prot_label == c
        axes[1].scatter(*prot_xy[mask].T, s=6, c=color, alpha=0.8, label=f"cộng đồng PPI {c} ({sizes[c]:,} protein)")
    axes[1].set_title("Protein theo cộng đồng Louvain của mạng PPI")
    axes[1].legend(markerscale=2, fontsize=8)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"t-SNE của không gian nhúng Z ({name.upper()})")
    fig.tight_layout()
    save(fig, f"model_tsne_{name}.png")
    purity, chance = knn_purity(z[graph.n_drugs:], label[graph.n_drugs:])
    return {"knn10_same_community": purity, "chance": chance, "communities": int(label.max() + 1)}


def plot_explain(base, table, pair, graph, name):
    top = table.head(8).iloc[::-1]
    labels = [f"{'A' if r.attached_to == 'A' else 'B'}: {r.neighbor.split(':')[1]}  [{r.relation}]" for r in top.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels, top["logit_drop"], color=["#d62728" if v > 0 else "#4c78a8" for v in top["logit_drop"]])
    ax.set_xlabel("điểm (logit) tụt khi bỏ cạnh này khỏi đồ thị truyền tin")
    ax.set_title(f"Láng giềng đóng góp nhiều nhất cho cặp {graph.node_names[pair[0]].split(':')[1]} → "
                 f"gene {graph.node_names[pair[2]].split(':')[1]} ({name.upper()}, logit {base:.2f})", fontsize=9)
    fig.tight_layout()
    save(fig, "model_explain.png")


def build_explanation(graph, results, device):
    name = max(("gae", "vgae"), key=lambda n: results[n]["info"]["best_val_auroc"])
    model = results[name]["model"]
    pair = explain.pick_pair(model, graph, graph.train, device)
    base, table = explain.explain_pair(model, graph, graph.train, pair, device)
    s, o = int(pair[0]), int(pair[2])
    ppi = graph.train[graph.train[:, 1] == 0]
    dt = graph.train[graph.train[:, 1] == 1]
    a_targets = set(dt[dt[:, 0] == s][:, 2].tolist())
    b_ppi = set(ppi[ppi[:, 0] == o][:, 2].tolist()) | set(ppi[ppi[:, 2] == o][:, 0].tolist())
    facts = {"model": name, "drug": graph.node_names[s], "protein": graph.node_names[o], "logit": base,
             "probability": float(1 / (1 + np.exp(-base))), "train_targets_of_drug": len(a_targets),
             "ppi_neighbors_of_protein": len(b_ppi), "drug_targets_that_are_ppi_neighbors": len(a_targets & b_ppi),
             "candidate_edges": len(table)}
    table.to_csv(MODEL_REPORTS_DIR / "explain_edges.csv", index=False)
    plot_explain(base, table, pair, graph, name)
    return facts, table


def refresh_explanation(args, device):
    """Chạy lại riêng phần diễn giải từ checkpoint đã lưu (không huấn luyện lại), cập nhật summary.json / summary.md."""
    from .config import CHECKPOINT_DIR
    from .models import Autoencoder
    from .train import MODELS
    graph = split.load_graph(args.top_se, seed=args.seed)
    path = MODEL_REPORTS_DIR / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    results = {}
    for name in ("gae", "vgae"):
        model = Autoencoder(graph.n_nodes, graph.n_rel, MODELS[name]["encoder"], MODELS[name]["variational"], skip=True).to(device)   # skip=True như train_model
        model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{name}.pt", map_location=device))
        results[name] = {"model": model, "info": {"best_val_auroc": summary["models"][name]["best_val_auroc"]}}
    facts, table = build_explanation(graph, results, device)
    summary["explain"] = round_floats(facts)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (MODEL_REPORTS_DIR / "summary.md").write_text(render_markdown(summary, table, graph.relations), encoding="utf-8")


# ---------------------------------------------------------------- báo cáo

def write_report(graph, results, noise, args, device):
    from .train import MODELS, summarize
    rel = graph.relations
    summary = {"config": {"top_side_effects": args.top_se, "relations": graph.n_rel, "epochs": args.epochs,
                          "kl_weight": args.kl_weight, "seed": args.seed, "device": str(device),
                          "drugs": graph.n_drugs, "proteins": graph.n_nodes - graph.n_drugs,
                          "train_edges": len(graph.train), "val_edges": len(graph.val),
                          "test_edges": len(graph.test), "torch": torch.__version__},
               "models": {name: summarize(graph, res) | {"best_val_auroc": res["info"]["best_val_auroc"]}
                          for name, res in results.items()}}
    rows = []
    for name, res in results.items():
        t = res["table"].merge(rel, on="id")
        t.insert(0, "model", name)
        rows.append(t)
    by_rel = pd.concat(rows)
    by_rel.drop(columns=["id", "edges"]).to_csv(MODEL_REPORTS_DIR / "results_by_relation.csv", index=False)
    pd.DataFrame([{"model": MODELS[n]["label"], **{f"overall_{k}": v for k, v in m["overall"].items()},
                   **{f"{g}_{k}": m[g][k] for g in ("ppi", "drug_target", "side_effects") for k in ("auroc", "auprc", "ap50")},
                   "seconds": m["seconds"]} for n, m in summary["models"].items()]
                 ).to_csv(MODEL_REPORTS_DIR / "model_comparison.csv", index=False)

    plot_roc(graph, results)
    summary["tsne"] = {}
    for name in ("gae", "vgae"):
        print(f"  t-SNE {name}", flush=True)
        summary["tsne"][name] = plot_tsne(graph, name, results[name]["z"], graph.train, args.seed)
    print("  diễn giải", flush=True)
    facts, table = build_explanation(graph, results, device)
    summary["explain"] = facts
    if noise is not None:
        plot_noise(noise)
        summary["noise"] = noise_summary(noise).to_dict(orient="records")
    se = by_rel[by_rel["kind"] == "drug-drug"]
    summary["top5_side_effects"] = [
        {"relation": r.relation, "name": r.name, "model": r.model, "auroc": r.auroc, "auprc": r.auprc, "ap50": r.ap50}
        for r in se[se["id"].isin(rel[rel["kind"] == "drug-drug"].head(TOP_RELATIONS)["id"])].itertuples()]
    summary = round_floats(summary)
    (MODEL_REPORTS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    (MODEL_REPORTS_DIR / "summary.md").write_text(render_markdown(summary, table, rel), encoding="utf-8")
    return summary


def render_markdown(s, explain_table, rel):
    from .train import MODELS
    c = s["config"]
    lines = [
        "# Kết quả mô hình (R-GCN + DistMult)", "", "File này do `python -m src.train` sinh ra, không sửa tay.", "",
        f"Cấu hình: {c['relations']} loại quan hệ (ppi, drug_target, {c['top_side_effects']} loại tác dụng phụ phổ biến nhất), "
        f"{c['drugs']} thuốc, {c['proteins']:,} protein; cạnh train / val / test = {c['train_edges']:,} / {c['val_edges']:,} / "
        f"{c['test_edges']:,}; {c['epochs']} epoch; thiết bị {c['device']}; seed {c['seed']}; torch {c['torch']}.", "",
        "## So sánh mô hình trên tập test", "",
        "AUROC, AUPRC, AP@50 là trung bình theo từng loại quan hệ; cột «Tổng» tính trên mọi cặp gộp lại.", "",
        "| Mô hình | Tổng AUROC | ppi AUROC | thuốc–đích AUROC | Tác dụng phụ AUROC | Tác dụng phụ AUPRC | Tác dụng phụ AP@50 | Thời gian (s) |",
        "|---|---|---|---|---|---|---|---|"]
    for name, m in s["models"].items():
        lines.append(f"| {MODELS[name]['label']} | {m['overall']['auroc']:.4f} | {m['ppi']['auroc']:.4f} | "
                     f"{m['drug_target']['auroc']:.4f} | {m['side_effects']['auroc']:.4f} | {m['side_effects']['auprc']:.4f} | "
                     f"{m['side_effects']['ap50']:.4f} | {m['seconds']:.0f} |")
    lines += ["", "Chi tiết ppi và thuốc–đích:", "", "| Mô hình | ppi AUPRC | ppi AP@50 | thuốc–đích AUPRC | thuốc–đích AP@50 |", "|---|---|---|---|---|"]
    for name, m in s["models"].items():
        lines.append(f"| {MODELS[name]['label']} | {m['ppi']['auprc']:.4f} | {m['ppi']['ap50']:.4f} | "
                     f"{m['drug_target']['auprc']:.4f} | {m['drug_target']['ap50']:.4f} |")
    lines += ["", "## 5 loại tác dụng phụ phổ biến nhất", "", "| Loại | Mô hình | AUROC | AUPRC | AP@50 |", "|---|---|---|---|---|"]
    for r in s["top5_side_effects"]:
        lines.append(f"| {r['name']} | {r['model']} | {r['auroc']:.4f} | {r['auprc']:.4f} | {r['ap50']:.4f} |")
    if "noise" in s:
        lines += ["", "## Thí nghiệm nhiễu: AUROC test (trung bình theo loại quan hệ), trung bình ± độ lệch chuẩn qua các seed", "",
                  "| Nhiễu | Mức | GAE | VGAE |", "|---|---|---|---|"]
        names = {"clean": "không", "add": "thêm cạnh sai", "drop": "xoá cạnh"}
        by = {(r["noise"], r["level"], r["model"]): r for r in s["noise"]}
        for (kind, level) in sorted({(k[0], k[1]) for k in by}, key=lambda x: (["clean", "add", "drop"].index(x[0]), x[1])):
            cells = [f"{by[(kind, level, m)]['mean']:.4f} ± {by[(kind, level, m)]['std'] or 0:.4f}" for m in ("gae", "vgae")]
            lines.append(f"| {names[kind]} | {level:.0%} | {cells[0]} | {cells[1]} |")
    lines += ["", "## t-SNE của Z", ""]
    for name, t in s["tsne"].items():
        lines.append(f"- {name.upper()}: {t['knn10_same_community']:.3f} trong 10 láng giềng gần nhất của một protein "
                     f"(trong Z) cùng cộng đồng PPI với nó, mức ngẫu nhiên {t['chance']:.3f} ({t['communities']} cộng đồng).")
    e = s["explain"]
    lines += ["", "## Ví dụ diễn giải", "",
              f"Mô hình {e['model'].upper()}: cặp {e['drug']} – {e['protein']} quan hệ drug_target, logit {e['logit']:.2f} "
              f"(xác suất {e['probability']:.3f}). Thuốc có {e['train_targets_of_drug']} đích trong tập train, protein có "
              f"{e['ppi_neighbors_of_protein']} láng giềng PPI, trong đó {e['drug_targets_that_are_ppi_neighbors']} là đích "
              f"khác của thuốc. {e['candidate_edges']} cạnh nối với hai nút được bỏ thử từng cái; 8 cạnh làm điểm tụt nhiều nhất:", "",
              "| Gắn với | Láng giềng | Quan hệ | Logit tụt | Ghi chú |", "|---|---|---|---|---|"]
    for r in explain_table.head(8).itertuples():
        lines.append(f"| {'thuốc A' if r.attached_to == 'A' else 'protein B'} | {r.neighbor} | {r.relation_name} | {r.logit_drop:.3f} | {r.note} |")
    return "\n".join(lines) + "\n"
