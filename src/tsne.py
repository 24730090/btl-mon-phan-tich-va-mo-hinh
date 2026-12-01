"""t-SNE chính xác (O(n²)) bằng torch cho vài nghìn điểm, để khỏi thêm thư viện ngoài.
Theo van der Maaten & Hinton (2008): độ phức tạp (perplexity) chọn bằng tìm nhị phân, phóng đại sớm,
động lượng, khởi tạo bằng PCA."""

import numpy as np
import torch


def _affinities(x, perplexity, iters=60):
    d2 = torch.cdist(x, x).pow(2).double()
    n = len(x)
    target = np.log(perplexity)
    beta = torch.ones(n, dtype=torch.float64)
    lo = torch.zeros(n, dtype=torch.float64)
    hi = torch.full((n,), float("inf"), dtype=torch.float64)
    eye = torch.eye(n, dtype=torch.bool)
    for _ in range(iters):
        p = torch.exp(-d2 * beta[:, None]).masked_fill(eye, 0)
        sum_p = p.sum(1).clamp_min(1e-12)
        entropy = torch.log(sum_p) + beta * (d2 * p).sum(1) / sum_p
        too_flat = entropy > target            # phân bố quá phẳng → tăng beta
        lo = torch.where(too_flat, beta, lo)
        hi = torch.where(too_flat, hi, beta)
        beta = torch.where(torch.isinf(hi), beta * 2, (lo + hi) / 2)
    p = torch.exp(-d2 * beta[:, None]).masked_fill(eye, 0)
    p = p / p.sum(1, keepdim=True).clamp_min(1e-12)
    return ((p + p.T) / (2 * n)).clamp_min(1e-12).float()


def tsne(x, perplexity=30.0, iterations=750, seed=0, learning_rate=200.0):
    """x: mảng (n, d). Trả mảng (n, 2)."""
    torch.manual_seed(seed)
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    x = x - x.mean(0)
    p = _affinities(x, min(perplexity, (len(x) - 1) / 3))
    u, s, _ = torch.pca_lowrank(x, q=2, center=False)
    y = u[:, :2] * s[:2]
    y = y / y[:, 0].std() * 1e-2
    velocity = torch.zeros_like(y)
    for step in range(iterations):
        exaggeration = 12.0 if step < 250 else 1.0
        num = 1.0 / (1.0 + torch.cdist(y, y).pow(2))
        num.fill_diagonal_(0)
        q = (num / num.sum()).clamp_min(1e-12)
        grad = 4 * (((exaggeration * p - q) * num)[:, :, None] * (y[:, None, :] - y[None, :, :])).sum(1)
        velocity = (0.5 if step < 250 else 0.8) * velocity - learning_rate * grad
        y = y + velocity
        y = y - y.mean(0)
    return y.numpy()
