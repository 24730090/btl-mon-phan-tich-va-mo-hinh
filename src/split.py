"""Dữ liệu cho mô hình: chọn loại quan hệ, đánh số nút, chia cạnh train / validation / test
theo từng loại quan hệ (cố định seed) và lấy mẫu âm bằng cách thay nút đích.

Nút được đánh số liên tiếp: thuốc trước (0 .. n_drugs-1), protein sau.
Quan hệ: 0 = ppi, 1 = drug_target, 2.. = các loại tác dụng phụ (thuốc – thuốc) đã chọn.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR, SEED

PPI, DRUG_TARGET = 0, 1


@dataclass
class Graph:
    n_drugs: int
    n_nodes: int
    node_names: list          # "drug:CID…" / "protein:<gene>"
    relations: pd.DataFrame   # cột: id, relation, kind, name, edges
    undirected: np.ndarray    # (n_rel,) bool: cạnh vô hướng (ppi, tác dụng phụ), drug_target có hướng
    object_range: np.ndarray  # (n_rel, 2): khoảng chỉ số của nút đích đúng loại [lo, hi)
    train: np.ndarray         # (E, 3) cột: chủ thể, quan hệ, đối tượng
    val: np.ndarray
    test: np.ndarray
    val_neg: np.ndarray       # cùng kích thước với val: bộ ba giả (thay nút đích)
    test_neg: np.ndarray

    @property
    def n_rel(self):
        return len(self.relations)

    def all_keys(self):
        """Khoá của mọi cạnh thật (train + val + test), dùng để lọc mẫu âm trùng cạnh thật."""
        return make_keys(np.concatenate([self.train, self.val, self.test]), self.undirected, self.n_nodes)


def make_keys(triples, undirected, n_nodes):
    """Mã hoá (chủ thể, quan hệ, đối tượng) thành một số nguyên; cạnh vô hướng đưa về (nhỏ, lớn)."""
    s, r, o = triples[:, 0], triples[:, 1], triples[:, 2]
    flip = undirected[r] & (s > o)
    a, b = np.where(flip, o, s), np.where(flip, s, o)
    return (r.astype(np.int64) * n_nodes + a) * n_nodes + b


def load_graph(top_se, seed=SEED, val_frac=0.1, test_frac=0.1):
    """Đọc bộ ba đã tiền xử lý, giữ ppi, drug_target và `top_se` loại tác dụng phụ nhiều cạnh nhất."""
    rel_table = pd.read_csv(PROCESSED_DIR / "relations.csv")
    se = rel_table[rel_table["kind"] == "drug-drug"].sort_values(["edges", "relation"], ascending=[False, True])
    if top_se:
        se = se.head(top_se)
    keep = pd.concat([rel_table[rel_table["kind"] != "drug-drug"], se], ignore_index=True)
    keep.insert(0, "id", range(len(keep)))
    rel_id = dict(zip(keep["relation"], keep["id"]))

    triples = pd.read_csv(PROCESSED_DIR / "triples.csv.gz")
    triples = triples[triples["relation"].isin(rel_id)]
    names = sorted(set(triples["subject"]) | set(triples["object"]))
    drugs = [n for n in names if n.startswith("drug:")]
    proteins = [n for n in names if n.startswith("protein:")]
    names = drugs + proteins
    index = {n: i for i, n in enumerate(names)}
    n_drugs, n_nodes = len(drugs), len(names)

    arr = np.stack([triples["subject"].map(index).to_numpy(), triples["relation"].map(rel_id).to_numpy(),
                    triples["object"].map(index).to_numpy()], axis=1).astype(np.int64)
    undirected = np.array([r != "drug_target" for r in keep["relation"]])
    object_range = np.array([(0, n_drugs) if k == "drug-drug" else (n_drugs, n_nodes) for k in keep["kind"]])

    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for r in range(len(keep)):
        edges = arr[arr[:, 1] == r]
        edges = edges[rng.permutation(len(edges))]
        n_val, n_test = int(len(edges) * val_frac), int(len(edges) * test_frac)
        parts["val"].append(edges[:n_val])
        parts["test"].append(edges[n_val:n_val + n_test])
        parts["train"].append(edges[n_val + n_test:])
    train, val, test = (np.concatenate(parts[k]) for k in ("train", "val", "test"))

    graph = Graph(n_drugs, n_nodes, names, keep, undirected, object_range, train, val, test, val, test)
    keys = np.sort(graph.all_keys())
    graph.val_neg = corrupt_objects(val, graph, keys, rng)
    graph.test_neg = corrupt_objects(test, graph, keys, rng)
    return graph


def corrupt_objects(triples, graph, sorted_keys, rng, rounds=20):
    """Mẫu âm: thay nút đích bằng nút ngẫu nhiên cùng loại, bỏ những bộ ba trùng một cạnh thật.
    Cạnh vô hướng có chiều (chủ thể, đối tượng) ngẫu nhiên nên không thiên về nút số nhỏ."""
    out = triples.copy()
    flip = graph.undirected[out[:, 1]] & (rng.random(len(out)) < 0.5)
    out[flip] = out[flip][:, [2, 1, 0]]
    lo, hi = graph.object_range[out[:, 1], 0], graph.object_range[out[:, 1], 1]
    bad = np.ones(len(out), dtype=bool)
    for _ in range(rounds):
        idx = np.flatnonzero(bad)
        if len(idx) == 0:
            break
        out[idx, 2] = lo[idx] + (rng.random(len(idx)) * (hi[idx] - lo[idx])).astype(np.int64)
        keys = make_keys(out[idx], graph.undirected, graph.n_nodes)
        pos = np.searchsorted(sorted_keys, keys)
        pos[pos == len(sorted_keys)] = 0
        bad[idx] = (sorted_keys[pos] == keys) | (out[idx, 0] == out[idx, 2])
    return out


def add_fake_edges(train, graph, fraction, rng):
    """Nhiễu 'thêm': thêm cạnh sai (bộ ba không có trong dữ liệu) bằng `fraction` số cạnh train, chia theo loại quan hệ."""
    keys = np.sort(graph.all_keys())
    take = train[rng.choice(len(train), int(len(train) * fraction), replace=True)]
    return np.concatenate([train, corrupt_objects(take, graph, keys, rng)])


def drop_edges(train, fraction, rng):
    """Nhiễu 'xoá': bỏ ngẫu nhiên `fraction` cạnh train."""
    keep = rng.random(len(train)) >= fraction
    return train[keep]
