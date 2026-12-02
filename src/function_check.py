"""Đối chiếu không gian nhúng Z với chức năng sinh học của protein (Gene Ontology).

Dữ liệu Decagon không có nhãn chức năng, nên bước này lấy nhãn từ hai nguồn công khai bên ngoài:
  - goa_human.gaf.gz      chú thích GO cho protein người (GO Consortium, current.geneontology.org)
  - Homo_sapiens.gene_info.gz   bảng mã gene Entrez -> ký hiệu gene (NCBI Gene)
để ghép mã gene Entrez của Decagon với các thuật ngữ GO "quá trình sinh học" (Biological Process).

Để tránh vòng lặp (nhãn được suy ra từ chính tương tác protein - protein), bỏ chú thích có bằng chứng IPI
(suy từ tương tác vật lý) và ND, bỏ chú thích mang qualifier NOT, chỉ giữ thuật ngữ có 5 - 500 protein
trong đồ thị (bỏ thuật ngữ quá chung hay quá hẹp).

Phép đo: với mỗi protein có chú thích, lấy 10 láng giềng gần nhất trong Z (khoảng cách Euclid, chỉ trong các
protein có chú thích), đo tỉ lệ cặp (protein, láng giềng) có chung ít nhất một thuật ngữ GO và hệ số Jaccard
trung bình giữa hai tập thuật ngữ. So với cặp protein ngẫu nhiên và với cặp láng giềng PPI trong đồ thị train.

    python -m src.function_check        # cần checkpoint data/checkpoints/*.pt và dữ liệu đã xử lý
"""

import gzip
import json
import urllib.request
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import DATA_DIR, REPORTS_DIR

GO_DIR = DATA_DIR / "raw" / "go"
SOURCES = {
    "goa_human.gaf.gz": "http://current.geneontology.org/annotations/goa_human.gaf.gz",
    "Homo_sapiens.gene_info.gz": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
}
EXCLUDED_EVIDENCE = {"IPI", "ND"}
MIN_TERM, MAX_TERM = 5, 500
K = 10
RANDOM_PAIRS = 200_000
MODEL_LABEL = {"distmult": "DistMult (không GNN)", "gcn": "GCN", "gae": "R-GCN GAE", "vgae": "R-GCN VGAE"}


def download():
    GO_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = GO_DIR / name
        if not path.exists():
            print(f"Tải {url}")
            urllib.request.urlretrieve(url, path)


def gaf_date():
    with gzip.open(GO_DIR / "goa_human.gaf.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("!"):
                break
            if line.startswith("!date-generated:"):
                return line.split(":", 1)[1].strip()
    return "không rõ"


def symbol_to_gene():
    table = {}
    with gzip.open(GO_DIR / "Homo_sapiens.gene_info.gz", "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if cols[0] == "9606":
                table[cols[2]] = cols[1]
    return table


def protein_terms(gene_ids):
    """Tập thuật ngữ GO quá trình sinh học cho mỗi mã gene Entrez có trong đồ thị."""
    sym = symbol_to_gene()
    wanted = set(gene_ids)
    terms = defaultdict(set)
    with gzip.open(GO_DIR / "goa_human.gaf.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if c[8] != "P" or c[6] in EXCLUDED_EVIDENCE or "NOT" in c[3].split("|"):
                continue
            gene = sym.get(c[2])
            if gene in wanted:
                terms[gene].add(c[4])
    count = defaultdict(int)
    for t in terms.values():
        for term in t:
            count[term] += 1
    keep = {term for term, n in count.items() if MIN_TERM <= n <= MAX_TERM}
    return {g: t & keep for g, t in terms.items() if t & keep}, len(keep)


def pair_stats(sets, a, b):
    shared = np.fromiter((len(sets[i] & sets[j]) > 0 for i, j in zip(a, b)), bool, len(a))
    jac = np.fromiter((len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i, j in zip(a, b)), float, len(a))
    return float(shared.mean()), float(jac.mean())


def knn_pairs(z, k=K):
    z = torch.from_numpy(z)
    rows, cols = [], []
    for chunk in range(0, len(z), 2000):
        d = torch.cdist(z[chunk:chunk + 2000], z)
        d[torch.arange(d.shape[0]), torch.arange(chunk, chunk + d.shape[0])] = float("inf")
        idx = d.topk(k, largest=False).indices.numpy()
        rows.append(np.repeat(np.arange(chunk, chunk + d.shape[0]), k))
        cols.append(idx.ravel())
    return np.concatenate(rows), np.concatenate(cols)


def main():
    from demo.core import MODEL_ORDER, Demo
    download()
    demo = Demo(log=lambda *_: None)
    g = demo.graph
    names = g.node_names
    proteins = [i for i in range(g.n_drugs, g.n_nodes)]
    gene_of = {i: names[i].split(":", 1)[1] for i in proteins}
    terms, n_terms = protein_terms(gene_of.values())
    annotated = np.array([i for i in proteins if gene_of[i] in terms])
    sets = [terms[gene_of[i]] for i in annotated]
    pos = {node: k for k, node in enumerate(annotated)}

    rng = np.random.default_rng(42)
    ra, rb = rng.integers(0, len(annotated), RANDOM_PAIRS), rng.integers(0, len(annotated), RANDOM_PAIRS)
    keep = ra != rb
    rows = {"random": pair_stats(sets, ra[keep], rb[keep])}

    ppi = g.train[g.train[:, 1] == 0]
    mask = np.array([a in pos and b in pos for a, b in zip(ppi[:, 0], ppi[:, 2])])
    pa = np.array([pos[a] for a in ppi[mask, 0]])
    pb = np.array([pos[b] for b in ppi[mask, 2]])
    rows["ppi_neighbors"] = pair_stats(sets, pa, pb)

    for name in MODEL_ORDER:
        z = demo.z[name].detach().numpy()[annotated]
        a, b = knn_pairs(z)
        rows[name] = pair_stats(sets, a, b)

    result = {
        "go_file_date": gaf_date(),
        "proteins_in_graph": len(proteins),
        "proteins_with_terms": int(len(annotated)),
        "terms_kept": n_terms,
        "k": K,
        "rows": {k: {"share_any_term": round(v[0], 4), "mean_jaccard": round(v[1], 4)} for k, v in rows.items()},
    }
    out = REPORTS_DIR / "model"
    (out / "go_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    label = {"random": "cặp protein ngẫu nhiên", "ppi_neighbors": "cặp láng giềng PPI (cạnh train)"}
    label.update({m: f"10 láng giềng gần nhất trong Z, {MODEL_LABEL[m]}" for m in MODEL_ORDER})
    lines = ["# Đối chiếu Z với chức năng protein (Gene Ontology)", "",
             "File này do `python -m src.function_check` sinh ra, không sửa tay.", "",
             f"Nhãn: thuật ngữ GO quá trình sinh học từ goa_human.gaf (GO Consortium, tạo ngày {result['go_file_date']}), "
             f"ghép mã gene Entrez qua Homo_sapiens.gene_info (NCBI Gene); bỏ bằng chứng IPI và ND, bỏ qualifier NOT, "
             f"chỉ giữ thuật ngữ có {MIN_TERM} - {MAX_TERM} protein trong đồ thị ({n_terms:,} thuật ngữ). "
             f"{len(annotated):,} trên {len(proteins):,} protein có ít nhất một thuật ngữ.", "",
             "| Cặp so sánh | Tỉ lệ cặp chung ≥ 1 thuật ngữ | Jaccard trung bình |", "|---|---|---|"]
    for key in ["random", "ppi_neighbors"] + MODEL_ORDER:
        s, j = rows[key]
        lines.append(f"| {label[key]} | {s:.4f} | {j:.4f} |")
    (out / "go_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 4))
    order = ["random", "ppi_neighbors"] + MODEL_ORDER
    vals = [rows[k][0] for k in order]
    colors = ["#999999", "#555555", "#9ecae1", "#6baed6", "#2171b5", "#d62728"]
    ax.barh([label[k] for k in order][::-1], vals[::-1], color=colors[::-1])
    for y, v in enumerate(vals[::-1]):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("tỉ lệ cặp có chung ít nhất một thuật ngữ GO quá trình sinh học")
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_title(f"Cặp protein có chung chức năng GO ({len(annotated):,} protein có nhãn)", fontsize=11)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "figures" / "model_go_knn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
