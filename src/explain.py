"""Diễn giải một dự đoán: vì sao cặp (thuốc A, protein B) có điểm cao cho quan hệ drug_target.

Cách làm: bỏ lần lượt từng cạnh train nối với A hoặc B khỏi đồ thị truyền tin của R-GCN, mã hoá lại
(2 lớp nên chỉ cần đồ thị con trong 2 bước quanh A và B, kết quả đúng bằng chạy cả đồ thị) rồi đo điểm tụt
bao nhiêu. Cạnh làm điểm tụt nhiều nhất là láng giềng đóng góp nhiều nhất vào Z của A hoặc B.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import k_hop_subgraph

from .models import message_graph


def pair_logit(model, graph, train_edges, pair, device):
    """Logit của `pair` (s, r, o) khi mã hoá từ đồ thị con 2 bước quanh s và o."""
    edge_index, edge_type = message_graph(train_edges, graph.undirected, device)
    subset, sub_edges, mapping, mask = k_hop_subgraph([int(pair[0]), int(pair[2])], 2, edge_index,
                                                      relabel_nodes=True, num_nodes=graph.n_nodes)
    model.eval()
    with torch.no_grad():
        z, _ = model.encode(sub_edges, edge_type[mask], nodes=subset)
        local = torch.tensor([[int(mapping[0]), int(pair[1]), int(mapping[1])]], device=device)
        return model.score(z, local).item()


def neighbors_of(edges, node, relation):
    """Tập láng giềng của `node` qua quan hệ `relation` (cạnh vô hướng, hai chiều)."""
    part = edges[edges[:, 1] == relation]
    return set(part[part[:, 0] == node][:, 2].tolist()) | set(part[part[:, 2] == node][:, 0].tolist())


def has_targets(train_edges, drug):
    """Thuốc đã có ít nhất một đích trong train (loại thuốc chưa có đích nào, chỉ giải thích được bằng tác dụng phụ)."""
    return bool(((train_edges[:, 1] == 1) & (train_edges[:, 0] == drug)).any())


def pick_pair(model, graph, train_edges, device, max_candidates=250, min_candidates=20):
    """Cặp drug_target test có điểm cao nhất trong số cặp có số cạnh láng giềng vừa phải (dễ đọc)."""
    rows = np.flatnonzero(graph.test[:, 1] == 1)
    pairs = graph.test[rows]
    degree = np.bincount(np.concatenate([train_edges[:, 0], train_edges[:, 2]]), minlength=graph.n_nodes)
    n_cand = degree[pairs[:, 0]] + degree[pairs[:, 2]]
    ok = np.flatnonzero((n_cand >= min_candidates) & (n_cand <= max_candidates))
    ok = np.array([i for i in ok if has_targets(train_edges, pairs[i][0])], dtype=int)
    edge_index, edge_type = message_graph(train_edges, graph.undirected, device)
    model.eval()
    with torch.no_grad():
        z, _ = model.encode(edge_index, edge_type)
        scores = model.score(z, torch.from_numpy(pairs[ok]).to(device)).cpu().numpy()
    return pairs[ok[np.argsort(-scores, kind="stable")[0]]]


def explain_pair(model, graph, train_edges, pair, device):
    names, rel_names = graph.node_names, graph.relations
    drug_targets = lambda d: set(train_edges[(train_edges[:, 1] == 1) & (train_edges[:, 0] == d)][:, 2].tolist())
    a_targets = drug_targets(int(pair[0]))
    b_ppi = neighbors_of(train_edges, int(pair[2]), 0)
    b_drugs = set(train_edges[(train_edges[:, 1] == 1) & (train_edges[:, 2] == pair[2])][:, 0].tolist())
    base = pair_logit(model, graph, train_edges, pair, device)
    s, o = int(pair[0]), int(pair[2])
    incident = np.flatnonzero(np.isin(train_edges[:, 0], [s, o]) | np.isin(train_edges[:, 2], [s, o]))
    rows = []
    for index in incident:
        edge = train_edges[index]
        kept = np.delete(train_edges, index, axis=0)
        drop = base - pair_logit(model, graph, kept, pair, device)
        end = "A" if s in (edge[0], edge[2]) else "B"
        center = s if end == "A" else o
        other = int(edge[2] if int(edge[0]) == center else edge[0])
        if other >= graph.n_drugs:
            note = "; ".join(t for t, ok in (("đích của thuốc A", other in a_targets),
                                             ("láng giềng PPI của protein B", other in b_ppi)) if ok)
        else:
            note = "thuốc này nhắm vào protein B" if other in b_drugs else ""
        rows.append({"attached_to": end, "neighbor": names[other], "relation": rel_names.loc[edge[1], "relation"],
                     "relation_name": rel_names.loc[edge[1], "name"], "logit_drop": drop, "note": note})
    table = pd.DataFrame(rows).sort_values("logit_drop", ascending=False).reset_index(drop=True)
    return base, table
