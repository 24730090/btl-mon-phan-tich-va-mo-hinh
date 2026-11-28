"""Mô hình: bộ mã hoá R-GCN 2 lớp, bộ giải mã DistMult, hai biến thể GAE và VGAE, cùng hai baseline."""

import torch
from torch import nn
from torch_geometric.nn import RGCNConv


class Autoencoder(nn.Module):
    """Graph autoencoder đa quan hệ.

    encoder:
      "rgcn"    R-GCN 2 lớp, mỗi loại quan hệ một ma trận trọng số (phân rã basis)
      "gcn"     cùng kiến trúc nhưng gộp mọi loại cạnh thành một (không phân biệt quan hệ)
      "none"    không có GNN, Z là bảng nhúng học trực tiếp (DistMult thuần)
    variational: True là VGAE (thêm nhánh log-độ lệch chuẩn, lấy mẫu z = mu + sigma * eps, thêm KL).
    Nút không có đặc trưng nên đầu vào của R-GCN là bảng nhúng học được (tương đương one-hot nhân ma trận).
    """

    def __init__(self, n_nodes, n_rel, encoder="rgcn", variational=False, dim=64, hidden=64, num_bases=16, emb_std=0.1, skip=False):
        super().__init__()
        self.encoder_kind, self.variational, self.skip = encoder, variational, skip
        self.n_enc_rel = n_rel + 1 if encoder == "rgcn" else 1   # +1: quan hệ ngược của drug_target
        self.embedding = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.embedding.weight, std=emb_std)
        if encoder != "none":
            bases = min(num_bases, self.n_enc_rel) if self.n_enc_rel > 1 else None
            self.conv1 = RGCNConv(dim, hidden, self.n_enc_rel, num_bases=bases)
            self.conv_mu = RGCNConv(hidden, dim, self.n_enc_rel, num_bases=bases)
            if variational:
                self.conv_logstd = RGCNConv(hidden, dim, self.n_enc_rel, num_bases=bases)
        elif variational:
            self.logstd = nn.Embedding(n_nodes, dim)
            nn.init.constant_(self.logstd.weight, -2.0)
        self.relation = nn.Parameter(torch.empty(n_rel, dim))
        nn.init.normal_(self.relation, mean=1.0, std=0.1)   # DistMult: đường chéo của ma trận quan hệ

    def encode(self, edge_index, edge_type, nodes=None):
        """Trả (mu, logstd); logstd là None với GAE. `nodes`: chỉ mã hoá một đồ thị con (chỉ số nút gốc),
        edge_index khi đó đã đánh số lại theo `nodes`."""
        x = self.embedding.weight if nodes is None else self.embedding.weight[nodes]
        if self.encoder_kind == "none":
            return x, (self.logstd.weight if self.variational else None)
        if self.encoder_kind == "gcn":
            edge_type = torch.zeros_like(edge_type)
        h = torch.relu(self.conv1(x, edge_index, edge_type))
        h = nn.functional.dropout(h, 0.1, self.training)
        mu = self.conv_mu(h, edge_index, edge_type)
        if self.skip:
            mu = mu + x
        logstd = (self.conv_logstd(h, edge_index, edge_type) - 3).clamp(max=6) if self.variational else None  # lệch -3: bắt đầu với nhiễu nhỏ
        return mu, logstd

    def sample(self, mu, logstd):
        if logstd is not None and self.training:
            return mu + torch.randn_like(mu) * logstd.exp()
        return mu

    def score(self, z, triples):
        """DistMult: điểm (s, r, o) = Σ_d z_s[d] · R_r[d] · z_o[d]."""
        return (z[triples[:, 0]] * self.relation[triples[:, 1]] * z[triples[:, 2]]).sum(-1)

    @staticmethod
    def kl(mu, logstd):
        """KL(q(z|X) || N(0, I)) trung bình trên các nút."""
        return -0.5 * torch.mean(torch.sum(1 + 2 * logstd - mu ** 2 - (2 * logstd).exp(), dim=1))


def message_graph(triples, undirected, device):
    """Đồ thị truyền tin từ các cạnh train: cạnh vô hướng thêm chiều ngược cùng loại quan hệ,
    drug_target thêm quan hệ ngược mang số hiệu n_rel (quan hệ thứ n_rel + 1 của bộ mã hoá)."""
    s, r, o = (torch.from_numpy(triples[:, i]) for i in range(3))
    und = torch.from_numpy(undirected)[r]
    n_rel = len(undirected)
    src = torch.cat([s, o])
    dst = torch.cat([o, s])
    typ = torch.cat([r, torch.where(und, r, torch.full_like(r, n_rel))])
    return torch.stack([src, dst]).to(device), typ.to(device)
