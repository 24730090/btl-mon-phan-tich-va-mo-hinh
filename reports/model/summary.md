# Kết quả mô hình (R-GCN + DistMult)

File này do `python -m src.train` sinh ra, không sửa tay.

Cấu hình: 52 loại quan hệ (ppi, drug_target, 50 loại tác dụng phụ phổ biến nhất), 645 thuốc, 19,089 protein; cạnh train / val / test = 1,367,895 / 170,962 / 170,962; 100 epoch; thiết bị cpu; seed 42; torch 2.15.0.

## So sánh mô hình trên tập test

AUROC, AUPRC, AP@50 là trung bình theo từng loại quan hệ; cột «Tổng» tính trên mọi cặp gộp lại.

| Mô hình | Tổng AUROC | ppi AUROC | thuốc–đích AUROC | Tác dụng phụ AUROC | Tác dụng phụ AUPRC | Tác dụng phụ AP@50 | Thời gian (s) |
|---|---|---|---|---|---|---|---|
| DistMult (không GNN) | 0.8417 | 0.8843 | 0.8942 | 0.7994 | 0.7526 | 0.5844 | 39 |
| GCN (không phân biệt quan hệ) | 0.8377 | 0.8880 | 0.8949 | 0.7954 | 0.7498 | 0.5912 | 97 |
| R-GCN + DistMult (GAE) | 0.8190 | 0.8775 | 0.8802 | 0.7720 | 0.7253 | 0.4508 | 151 |
| R-GCN + DistMult (VGAE) | 0.8123 | 0.8629 | 0.9061 | 0.7714 | 0.7248 | 0.4497 | 211 |

Chi tiết ppi và thuốc–đích:

| Mô hình | ppi AUPRC | ppi AP@50 | thuốc–đích AUPRC | thuốc–đích AP@50 |
|---|---|---|---|---|
| DistMult (không GNN) | 0.9045 | 1.0000 | 0.9211 | 0.9419 |
| GCN (không phân biệt quan hệ) | 0.8975 | 1.0000 | 0.9054 | 0.8923 |
| R-GCN + DistMult (GAE) | 0.8890 | 1.0000 | 0.8851 | 0.9434 |
| R-GCN + DistMult (VGAE) | 0.8683 | 0.9800 | 0.9090 | 0.9544 |

## 5 loại tác dụng phụ phổ biến nhất

| Loại | Mô hình | AUROC | AUPRC | AP@50 |
|---|---|---|---|---|
| arterial pressure NOS decreased | distmult | 0.7948 | 0.7466 | 0.4929 |
| anaemia | distmult | 0.7938 | 0.7348 | 0.2695 |
| Difficulty breathing | distmult | 0.8001 | 0.7582 | 0.5991 |
| nausea | distmult | 0.8031 | 0.7645 | 0.6009 |
| neumonia | distmult | 0.8071 | 0.7518 | 0.4047 |
| arterial pressure NOS decreased | gcn | 0.7842 | 0.7350 | 0.4697 |
| anaemia | gcn | 0.7884 | 0.7252 | 0.2661 |
| Difficulty breathing | gcn | 0.7937 | 0.7495 | 0.4782 |
| nausea | gcn | 0.7946 | 0.7572 | 0.6012 |
| neumonia | gcn | 0.8051 | 0.7519 | 0.4409 |
| arterial pressure NOS decreased | gae | 0.7668 | 0.7271 | 0.4358 |
| anaemia | gae | 0.7633 | 0.7082 | 0.2587 |
| Difficulty breathing | gae | 0.7690 | 0.7240 | 0.3804 |
| nausea | gae | 0.7740 | 0.7324 | 0.5042 |
| neumonia | gae | 0.7822 | 0.7346 | 0.3681 |
| arterial pressure NOS decreased | vgae | 0.7653 | 0.7244 | 0.4208 |
| anaemia | vgae | 0.7653 | 0.7098 | 0.2596 |
| Difficulty breathing | vgae | 0.7675 | 0.7221 | 0.3454 |
| nausea | vgae | 0.7726 | 0.7314 | 0.4656 |
| neumonia | vgae | 0.7824 | 0.7359 | 0.3949 |

## Thí nghiệm nhiễu: AUROC test (trung bình theo loại quan hệ), trung bình ± độ lệch chuẩn qua các seed

| Nhiễu | Mức | GAE | VGAE |
|---|---|---|---|
| không | 0% | 0.7628 ± 0.0004 | 0.7636 ± 0.0013 |
| thêm cạnh sai | 20% | 0.7606 ± 0.0032 | 0.7611 ± 0.0044 |
| thêm cạnh sai | 50% | 0.7465 ± 0.0156 | 0.7438 ± 0.0221 |
| xoá cạnh | 30% | 0.7601 ± 0.0009 | 0.7611 ± 0.0015 |
| xoá cạnh | 60% | 0.7575 ± 0.0009 | 0.7587 ± 0.0017 |

## t-SNE của Z

- GAE: 0.515 trong 10 láng giềng gần nhất của một protein (trong Z) cùng cộng đồng PPI với nó, mức ngẫu nhiên 0.117 (25 cộng đồng).
- VGAE: 0.490 trong 10 láng giềng gần nhất của một protein (trong Z) cùng cộng đồng PPI với nó, mức ngẫu nhiên 0.117 (25 cộng đồng).

## Ví dụ diễn giải

Mô hình GAE: cặp drug:CID000004140 – protein:221391 quan hệ drug_target, logit 1.38 (xác suất 0.799). Thuốc có 123 đích trong tập train, protein có 23 láng giềng PPI, trong đó 7 là đích khác của thuốc. 237 cạnh nối với hai nút được bỏ thử từng cái; 8 cạnh làm điểm tụt nhiều nhất:

| Gắn với | Láng giềng | Quan hệ | Logit tụt | Ghi chú |
|---|---|---|---|---|
| thuốc A | drug:CID000060147 | diarrhea | 0.386 |  |
| thuốc A | drug:CID004183806 | Difficulty breathing | 0.181 |  |
| thuốc A | drug:CID000002474 | heart rate increased | 0.137 |  |
| thuốc A | drug:CID004183806 | Pain | 0.106 |  |
| thuốc A | drug:CID004183806 | body temperature increased | 0.088 |  |
| thuốc A | drug:CID000010631 | Head ache | 0.073 |  |
| protein B | protein:54331 | protein-protein interaction | 0.070 | láng giềng PPI của protein B |
| protein B | protein:2790 | protein-protein interaction | 0.067 | láng giềng PPI của protein B |
