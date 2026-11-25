"""Huấn luyện và đánh giá graph autoencoder đa quan hệ (R-GCN + DistMult) trên Decagon.

Chạy từ gốc repo:
  python -m src.train                 # đầy đủ: so sánh mô hình, thí nghiệm nhiễu, hình, báo cáo
  python -m src.train --quick         # chạy nhanh (ít loại quan hệ, ít epoch) để kiểm tra
Kết quả: reports/model/*.csv, reports/model/summary.{json,md}, reports/figures/model_*.png.
"""

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics, split
from .config import CHECKPOINT_DIR, EPOCHS, MODEL_REPORTS_DIR, SEED, TOP_SIDE_EFFECTS
from .models import Autoencoder, message_graph

# Mỗi epoch lấy ngẫu nhiên SUP_FRAC cạnh train của từng loại làm cạnh giám sát (tối đa SUP_CAP mỗi loại);
# các cạnh đó bị bỏ khỏi đồ thị truyền tin của epoch đó để mô hình không "nhìn thấy" đáp án.
SUP_FRAC = 0.3
SUP_CAP = {"ppi": 100_000}
DEFAULT_CAP = 20_000

MODELS = {
    "distmult": dict(encoder="none", variational=False, label="DistMult (không GNN)"),
    "gcn": dict(encoder="gcn", variational=False, label="GCN (không phân biệt quan hệ)"),
    "gae": dict(encoder="rgcn", variational=False, label="R-GCN + DistMult (GAE)"),
    "vgae": dict(encoder="rgcn", variational=True, label="R-GCN + DistMult (VGAE)"),
}


def supervision_probability(graph, train):
    counts = np.bincount(train[:, 1], minlength=graph.n_rel).astype(float)
    caps = np.array([SUP_CAP.get(name, DEFAULT_CAP) for name in graph.relations["relation"]], dtype=float)
    return np.minimum(SUP_FRAC, caps / np.maximum(counts, 1))


def predict(model, graph, train_edges, device, pairs_list):
    """Điểm của các danh sách bộ ba, với đồ thị truyền tin là toàn bộ cạnh train (đang ở chế độ eval)."""
    model.eval()
    with torch.no_grad():
        edge_index, edge_type = message_graph(train_edges, graph.undirected, device)
        z, _ = model.encode(edge_index, edge_type)
        return [model.score(z, torch.from_numpy(p).to(device)).cpu().numpy() for p in pairs_list], z.cpu().numpy()


def evaluate_split(model, graph, train_edges, device, which):
    pos, neg = (graph.val, graph.val_neg) if which == "val" else (graph.test, graph.test_neg)
    (sp, sn), z = predict(model, graph, train_edges, device, [pos, neg])
    table, overall = metrics.evaluate(sp, pos[:, 1], sn, neg[:, 1], graph.relations)
    return table, overall, (sp, sn), z


def train_model(graph, name, train_edges, epochs, seed, device, kl_weight=0.001, log=print, eval_every=10, dim=64, lr=0.01, emb_std=0.1, clip=1.0, skip=True, conv_lr_scale=0.3, num_bases=16):
    """Huấn luyện một mô hình, giữ trạng thái có AUROC validation (trung bình theo loại quan hệ) cao nhất."""
    spec = MODELS[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Autoencoder(graph.n_nodes, graph.n_rel, spec["encoder"], spec["variational"], dim=dim, hidden=dim, num_bases=num_bases, emb_std=emb_std, skip=skip).to(device)
    conv = [p for n, p in model.named_parameters() if n.startswith("conv")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("conv")]
    optimizer = torch.optim.Adam([{"params": rest, "lr": lr}, {"params": conv, "lr": lr * conv_lr_scale}])
    # khởi động 5 epoch rồi giảm dần theo cosine về 3% (R-GCN nhiều quan hệ dễ mất ổn định ở lr lớn)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: min(1.0, (e + 1) / 5) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * e / epochs))))
    prob = supervision_probability(graph, train_edges)[train_edges[:, 1]]
    train_keys = np.sort(split.make_keys(train_edges, graph.undirected, graph.n_nodes))
    best, best_state, history = -1.0, None, []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        chosen = rng.random(len(train_edges)) < prob
        supervised = train_edges[chosen]
        negatives = split.corrupt_objects(supervised, graph, train_keys, rng)
        edge_index, edge_type = message_graph(train_edges[~chosen], graph.undirected, device)
        mu, logstd = model.encode(edge_index, edge_type)
        z = model.sample(mu, logstd)
        triples = torch.from_numpy(np.concatenate([supervised, negatives])).to(device)
        labels = torch.cat([torch.ones(len(supervised)), torch.zeros(len(negatives))]).to(device)
        recon = F.binary_cross_entropy_with_logits(model.score(z, triples), labels)
        loss = recon + kl_weight * model.kl(mu, logstd) if model.variational else recon
        optimizer.zero_grad()
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()
        row = {"epoch": epoch, "loss": loss.item(), "recon": recon.item()}
        if epoch % eval_every == 0 or epoch == epochs:
            table, overall, _, _ = evaluate_split(model, graph, train_edges, device, "val")
            row["val_auroc"] = float(table["auroc"].mean())
            if row["val_auroc"] > best:
                best, best_state = row["val_auroc"], copy.deepcopy(model.state_dict())
            log(f"  [{name}] epoch {epoch:3d}  loss {loss:.4f}  val AUROC (TB theo loại) {row['val_auroc']:.4f}"
                f"  {time.perf_counter() - started:.0f}s")
        history.append(row)
    seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    return model, {"seconds": seconds, "seconds_per_epoch": seconds / epochs, "best_val_auroc": best,
                   "history": history}


def run_one(graph, name, train_edges, epochs, seed, device, kl_weight, log):
    model, info = train_model(graph, name, train_edges, epochs, seed, device, kl_weight, log)
    table, overall, scores, z = evaluate_split(model, graph, train_edges, device, "test")
    return {"model": model, "info": info, "table": table, "overall": overall, "scores": scores, "z": z}


def summarize(graph, result):
    """Rút gọn kết quả test: chỉ số tổng, theo nhóm quan hệ (ppi, drug_target, trung bình các loại tác dụng phụ)."""
    t = result["table"].merge(graph.relations[["id", "kind"]], on="id")
    out = {"overall": result["overall"], "seconds": result["info"]["seconds"],
           "seconds_per_epoch": result["info"]["seconds_per_epoch"]}
    for key, kind in (("ppi", "protein-protein"), ("drug_target", "drug-protein"), ("side_effects", "drug-drug")):
        part = t[t["kind"] == kind]
        out[key] = {m: float(part[m].mean()) for m in ("auroc", "auprc", "ap50")}
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="chạy nhanh: ít loại quan hệ, ít epoch, bỏ nhiễu")
    parser.add_argument("--top-se", type=int, default=TOP_SIDE_EFFECTS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--kl-weight", type=float, default=0.001)
    parser.add_argument("--noise-seeds", type=int, default=2)
    parser.add_argument("--noise-epochs", type=int, default=60)
    parser.add_argument("--skip-noise", action="store_true")
    parser.add_argument("--explain-only", action="store_true",
                        help="chỉ tạo lại ví dụ diễn giải từ checkpoint đã huấn luyện (data/checkpoints)")
    parser.add_argument("--device", default="cpu", help="cpu (mặc định, nhanh hơn mps với R-GCN này) hoặc mps")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.top_se, args.epochs, args.skip_noise = min(args.top_se, 8), min(args.epochs, 20), True
    from . import report  # tránh nạp matplotlib khi không cần

    if args.explain_only:
        report.refresh_explanation(args, torch.device(args.device))
        return
    MODEL_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    started = time.perf_counter()
    print(f"== Chia dữ liệu (top {args.top_se} loại tác dụng phụ), thiết bị: {device}")
    graph = split.load_graph(args.top_se, seed=args.seed)
    print(f"{graph.n_drugs} thuốc, {graph.n_nodes - graph.n_drugs} protein, {graph.n_rel} loại quan hệ; "
          f"train {len(graph.train):,} / val {len(graph.val):,} / test {len(graph.test):,} cạnh")

    results = {}
    for name in MODELS:
        print(f"\n== Huấn luyện {MODELS[name]['label']}")
        results[name] = run_one(graph, name, graph.train, args.epochs, args.seed, device, args.kl_weight, print)
        print(f"  test: {summarize(graph, results[name])}")
        torch.save(results[name]["model"].state_dict(), CHECKPOINT_DIR / f"{name}.pt")

    noise = None
    if not args.skip_noise:
        print("\n== Thí nghiệm nhiễu (GAE so với VGAE)")
        noise = report.noise_experiment(graph, args, device, run_one)

    print("\n== Bảng, hình, báo cáo")
    summary = report.write_report(graph, results, noise, args, device)
    print(json.dumps(summary["models"], ensure_ascii=False, indent=1))
    print(f"\nXong sau {time.perf_counter() - started:.0f}s. Kết quả ở {MODEL_REPORTS_DIR}")


if __name__ == "__main__":
    main()
