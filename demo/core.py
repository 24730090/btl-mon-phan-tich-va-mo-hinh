"""Lõi của demo: nạp đồ thị và 4 checkpoint đã huấn luyện, mã hoá Z một lần, rồi trả lời
ba loại câu hỏi: điểm của một bộ ba, top-k đối tượng ứng viên, diễn giải bằng bỏ từng cạnh láng giềng.

Không huấn luyện lại: dùng đúng cấu hình và cách chia dữ liệu của `src/train.py`.
"""

import time

import numpy as np
import torch

from src import explain, split
from src.config import CHECKPOINT_DIR, SEED, TOP_SIDE_EFFECTS
from src.models import Autoencoder, message_graph
from src.train import MODELS

# Cấu hình lúc huấn luyện (`train_model`, skip=True): nối tắt x vào mu. Đã kiểm: với cấu hình này AUROC test
# của cả 4 checkpoint khớp `reports/model/summary.md` đến 4 chữ số thập phân.
SKIP = True
MODEL_ORDER = ["distmult", "gcn", "gae", "vgae"]
SPLIT_LABEL = {"train": "train (cạnh có trong đồ thị truyền tin)",
               "val": "val (cạnh bị giấu, dùng để chọn mô hình)",
               "test": "test (cạnh bị giấu khi huấn luyện)",
               "none": "không có trong dữ liệu"}


def sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


class Demo:
    def __init__(self, top_se=TOP_SIDE_EFFECTS, seed=SEED, log=print):
        self.timing = {}
        t0 = time.perf_counter()
        self.graph = g = split.load_graph(top_se, seed=seed)
        self.timing["nạp và chia đồ thị (s)"] = time.perf_counter() - t0
        self.device = torch.device("cpu")
        self.index = {n: i for i, n in enumerate(g.node_names)}
        # bảng tra nhanh: khoá bộ ba -> tập chứa nó (0 train, 1 val, 2 test)
        keys = np.concatenate([split.make_keys(a, g.undirected, g.n_nodes) for a in (g.train, g.val, g.test)])
        tags = np.concatenate([np.full(len(a), i, dtype=np.int8) for i, a in enumerate((g.train, g.val, g.test))])
        order = np.argsort(keys, kind="stable")
        self.keys, self.tags = keys[order], tags[order]

        t0 = time.perf_counter()
        self.edge_index, self.edge_type = message_graph(g.train, g.undirected, self.device)
        self.models, self.z = {}, {}
        for name in MODEL_ORDER:
            spec = MODELS[name]
            model = Autoencoder(g.n_nodes, g.n_rel, spec["encoder"], spec["variational"], dim=64, hidden=64,
                                num_bases=16, emb_std=0.1, skip=SKIP).to(self.device)
            model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{name}.pt", map_location=self.device))
            model.eval()
            with torch.no_grad():
                z, _ = model.encode(self.edge_index, self.edge_type)
            self.models[name], self.z[name] = model, z
            log(f"  đã nạp {name}")
        self.timing["nạp 4 checkpoint và mã hoá Z (s)"] = time.perf_counter() - t0
        self.rel_name = g.relations["relation"].tolist()
        self.rel_label = [self._label(i) for i in range(g.n_rel)]
        self.timing["tổng khởi động (s)"] = sum(self.timing.values())

    # ------------------------------------------------------------ tiện ích
    def _label(self, i):
        row = self.graph.relations.iloc[i]
        if row["kind"] == "drug-drug":
            return f"Tác dụng phụ: {row['name']} ({row['relation'].split(':')[1]})"
        return {"ppi": "protein – protein (ppi)", "drug_target": "thuốc – protein đích (drug_target)"}[row["relation"]]

    def relations(self):
        out = []
        for i in range(self.graph.n_rel):
            kind = self.graph.relations.iloc[i]["kind"]
            out.append({"id": i, "label": self.rel_label[i],
                        "subject_type": "protein" if kind == "protein-protein" else "drug",
                        "object_type": "drug" if kind == "drug-drug" else "protein"})
        return out

    def node_id(self, text, kind):
        """Chấp nhận «CID000004140», «drug:CID000004140» hoặc «9283»."""
        text = text.strip()
        for cand in (text, f"{kind}:{text}"):
            if cand in self.index:
                return self.index[cand]
        raise KeyError(f"Không tìm thấy nút {kind} «{text}»")

    def short(self, i):
        return self.graph.node_names[i].split(":", 1)[1]

    def suggest(self, kind, query, limit=10):
        g = self.graph
        lo, hi = (0, g.n_drugs) if kind == "drug" else (g.n_drugs, g.n_nodes)
        q = query.strip().lower()
        names = [n.split(":", 1)[1] for n in g.node_names[lo:hi]]
        if not q:
            return names[:limit]
        hits = [n for n in names if n.lower().startswith(q)]
        if len(hits) < limit:
            hits += [n for n in names if q in n.lower() and n not in hits]
        return hits[:limit]

    def status(self, s, r, o):
        key = split.make_keys(np.array([[s, r, o]]), self.graph.undirected, self.graph.n_nodes)[0]
        pos = np.searchsorted(self.keys, key)
        if pos < len(self.keys) and self.keys[pos] == key:
            return ("train", "val", "test")[int(self.tags[pos])]
        return "none"

    def _check(self, s, r, o=None):
        g = self.graph
        kind = g.relations.iloc[r]["kind"]
        slo, shi = (g.n_drugs, g.n_nodes) if kind == "protein-protein" else (0, g.n_drugs)
        olo, ohi = g.object_range[r]
        if not slo <= s < shi or (o is not None and not olo <= o < ohi):
            raise ValueError("Loại nút không khớp với loại quan hệ đã chọn")

    # ------------------------------------------------------------ (a) điểm
    def score(self, s, r, o):
        self._check(s, r, o)
        t0 = time.perf_counter()
        trip = torch.tensor([[s, r, o]])
        rows = []
        with torch.no_grad():
            for name in MODEL_ORDER:
                logit = self.models[name].score(self.z[name], trip).item()
                rows.append({"model": name, "label": MODELS[name]["label"], "logit": logit,
                             "probability": sigmoid(logit)})
        st = self.status(s, r, o)
        return {"subject": self.short(s), "object": self.short(o), "relation": self.rel_label[r], "split": st,
                "split_label": SPLIT_LABEL[st], "scores": rows, "ms": (time.perf_counter() - t0) * 1000}

    # ------------------------------------------------------------ (b) top-k
    def top_k(self, s, r, model="gae", k=10):
        self._check(s, r)
        g = self.graph
        lo, hi = g.object_range[r]
        t0 = time.perf_counter()
        cand = np.arange(lo, hi)
        with torch.no_grad():
            z = self.z[model]
            logits = ((z[s] * self.models[model].relation[r]) @ z[torch.from_numpy(cand)].T).numpy()
        trip = np.stack([np.full(len(cand), s), np.full(len(cand), r), cand], axis=1)
        keys = split.make_keys(trip, g.undirected, g.n_nodes)
        pos = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        tag = np.where(self.keys[pos] == keys, self.tags[pos], -1)
        logits = np.where((tag == 0) | (cand == s), -np.inf, logits)   # bỏ cạnh đã có trong train và chính nút đó
        top = np.argsort(-logits, kind="stable")[:k]
        label = {-1: "none", 1: "val", 2: "test"}
        rows = [{"rank": n + 1, "node": self.short(int(cand[i])), "logit": float(logits[i]),
                 "probability": sigmoid(logits[i]), "split": label[int(tag[i])],
                 "hidden_edge": int(tag[i]) in (1, 2)} for n, i in enumerate(top)]
        return {"subject": self.short(s), "relation": self.rel_label[r], "model": model, "rows": rows,
                "candidates": int(np.isfinite(logits).sum()), "hidden_total": int(((tag == 1) | (tag == 2)).sum()),
                "hidden_in_topk": sum(x["hidden_edge"] for x in rows), "ms": (time.perf_counter() - t0) * 1000}

    # ------------------------------------------------------------ (c) diễn giải
    def _prepare_explain(self, model):
        """Chuẩn bị một lần: cạnh truyền tin xếp theo nút đích và h lớp 1 của cả đồ thị."""
        if hasattr(self, "_csr"):
            return
        src, dst = self.edge_index[0].numpy(), self.edge_index[1].numpy()
        order = np.argsort(dst, kind="stable")
        self._csr = (src[order], dst[order], self.edge_type.numpy()[order],
                     np.searchsorted(dst[order], np.arange(self.graph.n_nodes + 1)))
        self._h1 = {}

    def _h1_full(self, name):
        if name not in self._h1:
            m = self.models[name]
            with torch.no_grad():
                self._h1[name] = torch.relu(m.conv1(m.embedding.weight, self.edge_index, self._etype(name, self.edge_type)))
        return self._h1[name]

    def _etype(self, name, et):
        return torch.zeros_like(et) if self.models[name].encoder_kind == "gcn" else et

    def _incoming(self, nodes, removed):
        """Cạnh truyền tin đi vào `nodes` (bỏ hai chiều của cạnh `removed` nếu có)."""
        src, dst, typ, ptr = self._csr
        ids = np.concatenate([np.arange(ptr[n], ptr[n + 1]) for n in nodes])
        s, d, t = src[ids], dst[ids], typ[ids]
        if removed is not None:
            a, r, b = (int(x) for x in removed)
            back = r if self.graph.undirected[r] else self.graph.n_rel
            keep = ~(((s == a) & (d == b) & (t == r)) | ((s == b) & (d == a) & (t == back)))
            s, d, t = s[keep], d[keep], t[keep]
        return s, d, t

    def _conv_rows(self, name, conv, feats, targets, removed):
        """Chạy một lớp R-GCN chỉ cho các nút `targets`: dùng toàn bộ cạnh đi vào chúng, nên kết quả đúng
        bằng chạy cả đồ thị. `feats(nodes)` trả đặc trưng đầu vào của các nút."""
        s, d, t = self._incoming(targets, removed)
        nodes = np.unique(np.concatenate([targets, s]))
        local = lambda a: np.searchsorted(nodes, a)
        ei = torch.from_numpy(np.stack([local(s), local(d)])).long()
        out = conv(feats(nodes), ei, self._etype(name, torch.from_numpy(t)))
        return out[torch.from_numpy(local(np.asarray(targets)))]

    def _pair_logit(self, name, s, r, o, removed=None):
        """Logit của (s, r, o) sau khi bỏ cạnh train `removed`; chỉ mã hoá lại các nút bị ảnh hưởng."""
        m, h1 = self.models[name], self._h1_full(name)
        emb = m.embedding.weight
        with torch.no_grad():
            h = h1
            if removed is not None:
                changed = np.unique([removed[0], removed[2]])
                h = h1.clone()
                h[torch.from_numpy(changed)] = torch.relu(
                    self._conv_rows(name, m.conv1, lambda n: emb[torch.from_numpy(n)], changed, removed))
            targets = np.array([s, o])
            mu = self._conv_rows(name, m.conv_mu, lambda n: h[torch.from_numpy(n)], targets, removed)
            if m.skip:
                mu = mu + emb[torch.from_numpy(targets)]
            return float((mu[0] * m.relation[r] * mu[1]).sum())

    def explain(self, s, r, o, model="gae", k=8):
        """Bỏ lần lượt từng cạnh train nối với s hoặc o rồi đo logit tụt bao nhiêu (cách làm của `src/explain.py`).
        R-GCN 2 lớp: bỏ một cạnh chỉ đổi h lớp 1 của hai đầu cạnh, nên chỉ mã hoá lại phần bị ảnh hưởng
        thay vì cả đồ thị (nhanh hơn hàng trăm lần, cùng kết quả; xem `python -m demo.cli --kiem-tra`)."""
        self._check(s, r, o)
        if self.models[model].encoder_kind != "rgcn":
            raise ValueError("Diễn giải chỉ áp dụng cho mô hình R-GCN (GAE, VGAE)")
        self._prepare_explain(model)
        g, train = self.graph, self.graph.train
        t0 = time.perf_counter()
        base = self._pair_logit(model, s, r, o)
        incident = np.flatnonzero(np.isin(train[:, 0], [s, o]) | np.isin(train[:, 2], [s, o]))
        a_targets = set(train[(train[:, 1] == 1) & (train[:, 0] == s)][:, 2].tolist())
        b_ppi = explain.neighbors_of(train, o, 0)
        b_drugs = set(train[(train[:, 1] == 1) & (train[:, 2] == o)][:, 0].tolist())
        rows = []
        for i in incident:
            a, rel, b = (int(x) for x in train[i])
            end = "A" if s in (a, b) else "B"
            center = s if end == "A" else o
            other = b if a == center else a
            if rel == r and other == (o if end == "A" else s):
                continue       # chính cạnh đang xét (nếu nằm trong train)
            note = ""
            if self.rel_name[r] == "drug_target":
                if other >= g.n_drugs:
                    note = "; ".join(x for x, ok in (("đích của thuốc A", other in a_targets),
                                                     ("láng giềng PPI của protein B", other in b_ppi)) if ok)
                elif other in b_drugs:
                    note = "thuốc này nhắm vào protein B"
            drop = base - self._pair_logit(model, s, r, o, removed=train[i])
            rows.append({"attached_to": "chủ thể" if end == "A" else "đối tượng", "neighbor": self.short(other),
                         "neighbor_type": "thuốc" if other < g.n_drugs else "protein",
                         "relation": g.relations.loc[rel, "name"], "logit_drop": drop, "note": note, "train_row": int(i)})
        rows.sort(key=lambda x: -x["logit_drop"])
        return {"subject": self.short(s), "object": self.short(o), "relation": self.rel_label[r], "model": model,
                "logit": base, "probability": sigmoid(base), "candidate_edges": len(rows), "rows": rows[:k],
                "ms": (time.perf_counter() - t0) * 1000}

    # ------------------------------------------------------------ ví dụ bấm một lần
    def examples(self):
        if not hasattr(self, "_examples"):
            self._examples = self._build_examples()
        return self._examples

    def _build_examples(self):
        g = self.graph
        dt = self.rel_name.index("drug_target")
        out = [{"title": "Cặp diễn giải của báo cáo (thuốc – đích, cạnh test)", "relation": dt,
                "subject": "CID000004140", "object": "9283", "action": "explain"}]
        # tác dụng phụ: cạnh test mà GAE xếp hạng 1 trong mọi ứng viên của chủ thể (sau khi bỏ cạnh train)
        se = 2
        best = None
        for s, _, o in g.test[g.test[:, 1] == se][:300]:
            rows = self.top_k(int(s), se, "gae", 1)["rows"]
            if rows and rows[0]["node"] == self.short(int(o)):
                best = (int(s), int(o))
                break
        if best is None:
            row = g.test[g.test[:, 1] == se][0]
            best = (int(row[0]), int(row[2]))
        out.append({"title": f"Tác dụng phụ «{g.relations.iloc[se]['name']}»: cạnh test bị giấu mà mô hình xếp hạng 1",
                    "relation": se, "subject": self.short(best[0]), "object": self.short(best[1]), "action": "top"})
        neg = g.test_neg[g.test_neg[:, 1] == dt][0]
        out.append({"title": "Cặp thuốc – đích ngẫu nhiên, không có trong dữ liệu (điểm thấp)", "relation": dt,
                    "subject": self.short(int(neg[0])), "object": self.short(int(neg[2])), "action": "score"})
        return out
