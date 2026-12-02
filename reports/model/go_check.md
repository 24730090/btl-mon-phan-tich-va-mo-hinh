# Đối chiếu Z với chức năng protein (Gene Ontology)

File này do `python -m src.function_check` sinh ra, không sửa tay.

Nhãn: thuật ngữ GO quá trình sinh học từ goa_human.gaf (GO Consortium, tạo ngày 2026-05-21T08:10), ghép mã gene Entrez qua Homo_sapiens.gene_info (NCBI Gene); bỏ bằng chứng IPI và ND, bỏ qualifier NOT, chỉ giữ thuật ngữ có 5 - 500 protein trong đồ thị (4,591 thuật ngữ). 15,417 trên 19,089 protein có ít nhất một thuật ngữ.

| Cặp so sánh | Tỉ lệ cặp chung ≥ 1 thuật ngữ | Jaccard trung bình |
|---|---|---|
| cặp protein ngẫu nhiên | 0.0263 | 0.0026 |
| cặp láng giềng PPI (cạnh train) | 0.2750 | 0.0419 |
| 10 láng giềng gần nhất trong Z, DistMult (không GNN) | 0.2670 | 0.0804 |
| 10 láng giềng gần nhất trong Z, GCN | 0.2357 | 0.0662 |
| 10 láng giềng gần nhất trong Z, R-GCN GAE | 0.2223 | 0.0628 |
| 10 láng giềng gần nhất trong Z, R-GCN VGAE | 0.2073 | 0.0576 |
