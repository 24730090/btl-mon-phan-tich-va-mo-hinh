"""Mô hình hoá Decagon thành mạng sinh học đa quan hệ.

- Nút: hai loại, thuốc (`drug:CID…`, mã STITCH) và protein (`protein:<Entrez>`).
- Cạnh, ba lớp quan hệ:
  * `ppi`: protein – protein, vô hướng, không trọng số;
  * `drug_target`: thuốc → protein đích, có hướng (khi lan truyền coi như hai chiều), không trọng số;
  * `se:<mã>`: thuốc – thuốc, vô hướng, mỗi loại tác dụng phụ là một loại quan hệ (hơn 900 loại).
- Đồ thị tổng hợp: một cặp thuốc có thể mang nhiều loại tác dụng phụ; trong đồ thị đơn các loại gộp thành
  một cạnh có trọng số `weight` = số loại tác dụng phụ của cặp.
"""

import networkx as nx

from .preprocess import drug_node, protein_node


def build_layers(tables):
    drugs, genes = tables["drugs"], tables["genes"]
    drug_nodes = [drug_node(d) for d in drugs]
    protein_nodes = [protein_node(g) for g in genes]

    ppi = nx.Graph()
    ppi.add_nodes_from(protein_nodes, node_type="protein")
    ppi.add_edges_from(
        (protein_node(a), protein_node(b))
        for a, b in zip(tables["ppi"]["gene_1"], tables["ppi"]["gene_2"])
    )

    dti = nx.Graph()  # hai phía: thuốc có đích – protein là đích
    target_drugs = sorted(set(tables["targets"]["drug"]))
    target_genes = sorted(set(tables["targets"]["gene"]))
    dti.add_nodes_from((drug_node(d) for d in target_drugs), node_type="drug")
    dti.add_nodes_from((protein_node(g) for g in target_genes), node_type="protein")
    dti.add_edges_from(
        (drug_node(d), protein_node(g))
        for d, g in zip(tables["targets"]["drug"], tables["targets"]["gene"])
    )

    ddi = nx.Graph()
    ddi.add_nodes_from(drug_nodes, node_type="drug")
    pair_counts = tables["poly"].groupby(["drug_1", "drug_2"]).size()
    ddi.add_weighted_edges_from(
        ((drug_node(a), drug_node(b), int(n)) for (a, b), n in pair_counts.items()),
        weight="weight",
    )

    combined = nx.Graph()
    combined.add_nodes_from(drug_nodes, node_type="drug")
    combined.add_nodes_from(protein_nodes, node_type="protein")
    combined.add_edges_from(ppi.edges, layer="ppi")
    combined.add_edges_from(dti.edges, layer="drug_target")
    combined.add_edges_from(ddi.edges, layer="ddi")
    return {"ppi": ppi, "dti": dti, "ddi": ddi, "combined": combined}
