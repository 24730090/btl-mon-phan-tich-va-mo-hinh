# Dự đoán liên kết đa quan hệ trên mạng sinh học bằng Graph Autoencoder

Đồ án môn **Phân tích và mô hình mạng xã hội (IE233)**, lớp IE233.G11.CN1.CNTT, CITD – Trường ĐH Công nghệ Thông tin, ĐHQG-HCM. Giảng viên: thầy Hà Lê Hoài Trung.

Đề tài: Bài tập 12 «Graph Neural Networks in Predicting Protein Function and Interactions» cho «From Representation Learning to Multirelational Link Prediction in Biological Networks with Graph Autoencoders». Dữ liệu: Decagon (BioSNAP, Stanford).

## Nhóm

| Thành viên | MSSV |
|---|---|
| Nguyễn Thị Hồng Phúc | 24730132 |
| Nguyễn Thanh Phúc | 24730131 |
| Nguyễn Ngọc Danh | 24730090 |
| Mai Hoàng Hưng | 24730099 |

## Bài toán

Mạng lưới sinh học có nhiều loại thực thể và nhiều loại quan hệ: protein tương tác với protein, thuốc nhắm vào protein, hai thuốc dùng chung gây ra một tác dụng phụ nào đó. Các phương pháp truyền thống thường chỉ xử lý một loại quan hệ. Hướng của đồ án là dùng Graph Autoencoder (GAE) hoặc Variational GAE (VGAE): bộ mã hoá nén cấu trúc đồ thị vào không gian nhúng, bộ giải mã đa quan hệ dự đoán xác suất tồn tại của từng loại liên kết giữa các thực thể.

Bài toán cụ thể: **dự đoán liên kết đa quan hệ**. Với cặp thuốc (A, B) và một loại tác dụng phụ r, dự đoán (A, r, B) có tồn tại không. Dự đoán các cặp thuốc – đích và protein – protein còn thiếu cũng cùng khung này.

Giai đoạn hiện tại là phần dữ liệu và phân tích đồ thị. **Chưa huấn luyện mô hình nào, chưa có kết quả mô hình** (xem mục «Hướng mô hình»).

## Mô hình hoá mạng

| Thành phần | Trong đồ án |
|---|---|
| Nút | Hai loại: **thuốc** (mã STITCH `CID…`) và **protein** (mã gene Entrez). Dữ liệu không kèm tên thuốc, tên protein hay đặc trưng nút |
| Cạnh | Ba lớp quan hệ: **protein – protein** (`ppi`), **thuốc → protein đích** (`drug_target`), **thuốc – thuốc theo loại tác dụng phụ** (mỗi loại tác dụng phụ là một loại quan hệ riêng, `se:<mã>`) |
| Hướng | `ppi` và thuốc – thuốc: **vô hướng** (file gốc lưu mỗi cạnh một chiều, khi dựng đồ thị coi như hai chiều). `drug_target`: **có hướng** thuốc → protein, khi lan truyền thông tin dùng cả hai chiều |
| Trọng số | Mỗi quan hệ là **có / không**, không trọng số. Khi gộp các loại tác dụng phụ của một cặp thuốc thành một cạnh để tính độ đo, trọng số cạnh = số loại tác dụng phụ của cặp |
| Dạng dữ liệu cho mô hình | Bảng bộ ba (chủ thể, quan hệ, đối tượng), sinh ra ở `data/processed/triples.csv.gz` |

Đồ thị là **mạng đa quan hệ không đồng nhất (multi-relational heterogeneous network)**, tĩnh (dữ liệu không có thời gian).

Đồ thị con: 6 thuốc có nhiều protein đích nhất, 7 protein đích, cạnh thuốc – thuốc tô màu theo 5 loại tác dụng phụ phổ biến nhất.

![Đồ thị con nhiều quan hệ](reports/figures/multirelational_subgraph.png)

## Dữ liệu: Decagon (BioSNAP)

Nguồn: [Stanford BioSNAP](https://snap.stanford.edu/biodata/), bộ dữ liệu của Decagon (Zitnik, Agrawal, Leskovec, 2018). Ba file dùng, tải về `data/raw/` bằng `src/download.py`:

| File | Nội dung |
|---|---|
| [`PP-Decagon_ppi.csv.gz`](https://snap.stanford.edu/biodata/datasets/10008/10008-PP-Decagon.html) | Cặp protein có tương tác vật lý hoặc liên quan chức năng (hai mã gene Entrez) |
| [`ChG-TargetDecagon_targets.csv.gz`](https://snap.stanford.edu/biodata/datasets/10015/10015-ChG-TargetDecagon.html) | Thuốc và protein đích của thuốc (mã STITCH, mã gene) |
| [`ChChSe-Decagon_polypharmacy.csv.gz`](https://snap.stanford.edu/biodata/datasets/10017/10017-ChChSe-Decagon.html) | Cặp thuốc và tác dụng phụ khi dùng chung (mã STITCH ×2, mã và tên tác dụng phụ) |

Dữ liệu đủ nhẹ để chạy nguyên bản trên một máy, **không lấy mẫu con**. Dữ liệu thô và dữ liệu đã xử lý nằm trong `data/`, không đưa lên repo; `python -m src.pipeline` tải và sinh lại.

Tiền xử lý (`src/preprocess.py`): kiểm tra ô thiếu, vòng lặp, cạnh trùng và cạnh lưu hai chiều (đều không có trong dữ liệu gốc); bỏ 354 loại tác dụng phụ hiếm (dưới 500 cặp thuốc, cách lọc của bài báo Decagon, để mỗi loại đủ cạnh khi chia train / validation / test); chuẩn hoá cạnh vô hướng về dạng (nhỏ, lớn); đổi sang bộ ba. Sau xử lý còn **645 thuốc, 19,089 protein**, protein – protein 715,612 cạnh, thuốc – đích 18,690 cạnh (284 thuốc có đích), thuốc – thuốc **963 loại quan hệ** trên 63,472 cặp thuốc (4,576,287 cạnh theo loại). Một cặp thuốc trong 63,473 cặp ban đầu chỉ có tác dụng phụ hiếm nên bị loại cùng chúng.

Số liệu đầy đủ của lần chạy gần nhất: [`reports/summary.md`](reports/summary.md) (bản máy đọc: `reports/summary.json`).

## Phân tích đồ thị (các độ đo đã học trên lớp)

**Phân bố theo loại quan hệ.** Số cặp thuốc mỗi loại tác dụng phụ: nhỏ nhất 502, trung vị 2,970, trung bình 4,752, lớn nhất 28,568 («arterial pressure NOS decreased»). Quan hệ phổ biến nhất phủ khoảng 14% mọi cặp thuốc có thể có (mật độ 0.138). Mỗi cặp thuốc có trung vị 52 loại tác dụng phụ, 24.2% số cặp có trên 100 loại. Phân bố kích thước loại quan hệ có đuôi dài: từ 6,573 cặp trở lên (25% số loại) khớp luật lũy thừa với α = 3.00 (KS 0.099, R² log-log 0.910).

![Phân bố loại quan hệ](reports/figures/relation_distribution.png)

**Thành phần liên thông.** Mạng protein – protein có 16 thành phần, thành phần lớn nhất chiếm 99.87% (19,065 nút), 8 nút cô lập là protein đích không có trong file PPI. Mạng thuốc – thuốc liên thông hoàn toàn, mật độ 0.3056 (rất dày). Mạng tổng hợp ba lớp có 7 thành phần, thành phần lớn nhất 99.93%.

**Bậc và luật lũy thừa.** Bậc protein trong PPI: trung vị 33, trung bình 75.0, lớn nhất 2,519, tức lệch phải mạnh. Phần đuôi từ bậc 325 (4% số nút) khớp luật lũy thừa tốt: α = 3.73, KS 0.029, R² log-log 0.995; phần thân cong xuống nên là đuôi dài chứ không phải luật lũy thừa thuần. Bậc thuốc trong mạng thuốc – thuốc: trung vị 167, lớn nhất 599 trên 645 thuốc; mạng quá dày nên bậc không thể vượt 644 và đuôi bị chặn, **không** theo luật lũy thừa (α = 9.48, KS 0.122). Số protein đích mỗi thuốc: trung vị 11 nhưng lớn nhất 2,840 (thuốc `CID000000271` có 2,840 đích, thuốc đứng thứ hai chỉ có 253); số thuốc nhắm vào mỗi protein đích: trung vị 1, lớn nhất 94. Hai phân bố thuốc – đích đều có đuôi dài nhưng khớp đường thẳng kém (R² 0.694 và 0.590), không kết luận được luật lũy thừa.

![Histogram bậc](reports/figures/degree_histogram.png)

![CCDF log-log](reports/figures/degree_ccdf_loglog.png)

**Hệ số phân cụm.** Mạng PPI: trung bình 0.2334, transitivity 0.2114, trong khi mật độ chỉ 0.0039, nên các protein có xu hướng tạo cụm (hai láng giềng của một protein hay tương tác với nhau). Mạng thuốc – thuốc: trung bình 0.8115, transitivity 0.6220 (mật độ 0.3056). Mạng thuốc – đích là đồ thị hai phía nên không có tam giác (hệ số thường 0.0000); hệ số phân cụm hai phía: thuốc 0.2103, protein 0.7856, nghĩa là các protein đích hay được cùng một nhóm thuốc nhắm vào.

**Độ trung tâm.** Degree, betweenness và closeness centrality; betweenness của mạng PPI và mạng tổng hợp xấp xỉ bằng 300 đỉnh nguồn lấy mẫu, của mạng thuốc – thuốc tính chính xác. 1% nút có betweenness cao nhất chiếm 41% tổng betweenness ở mạng PPI và 14% ở mạng thuốc – thuốc. Tương quan Spearman giữa bậc và betweenness: PPI 0.866, thuốc – thuốc 0.964, nghĩa là nút bậc cao cũng là cầu nối chính. Protein bậc cao nhất trong PPI là gene 351 (bậc 2,519, degree centrality 0.132, betweenness 0.05715). Trong mạng tổng hợp ba lớp, nút có betweenness cao nhất là thuốc `CID000000271` (0.08877, 2,840 đích), nối lớp thuốc – thuốc với lớp protein.

![Bậc và betweenness](reports/figures/degree_vs_betweenness.png)

## Hướng mô hình (kế hoạch, chưa thực hiện)

Theo yêu cầu của đề, các bước sau chưa làm và **chưa có kết quả nào**:

1. **Dữ liệu:** bộ ba (chủ thể, quan hệ, đối tượng) đã có; còn chia cạnh thành train / validation / test cho từng loại quan hệ.
2. **Bộ mã hoá:** 2 lớp R-GCN (Relational GCN) gộp thông tin từ nhiều loại cạnh thành ma trận nhúng Z. Nút không có đặc trưng nên dùng one-hot hoặc nhúng học được.
3. **Bộ giải mã:** DistMult, điểm của (u, r, v) là tích ba vector nhúng của u, v và tham số quan hệ r; Decagon dùng bộ giải mã tensor theo từng loại tác dụng phụ để so sánh.
4. **Lấy mẫu âm:** với mỗi cạnh thật (u, r, v) tạo cạnh giả (u, r, v') bằng cách thay ngẫu nhiên nút đích.
5. **Huấn luyện:** hàm mất mát GAE (tái tạo cạnh), thêm KL divergence nếu dùng VGAE.
6. **So sánh và đánh giá:** GAE và VGAE, ổn định khi dữ liệu có nhiễu; AUROC, AUPRC và AP@k trên tập test, đường ROC riêng cho 5 loại quan hệ phổ biến nhất; t-SNE không gian nhúng Z; phân tích một ví dụ cụ thể (vì sao cặp có điểm cao) dựa trên các nút láng giềng được tổng hợp.

Phần này cần thêm thư viện học sâu (PyTorch hoặc PyTorch Geometric), chưa cài trong `requirements.txt`.

## Cấu trúc và cách chạy

```
src/download.py     tải 3 file từ BioSNAP vào data/raw
src/preprocess.py   làm sạch, lọc loại quan hệ hiếm, sinh bộ ba
src/graph.py        dựng các lớp đồ thị và đồ thị tổng hợp (networkx)
src/eda.py          phân tích đồ thị, vẽ hình
src/pipeline.py     chạy toàn bộ, ghi reports/summary.{md,json}
```

```
pip install -r requirements.txt
python -m src.pipeline      # từ gốc repo, khoảng 6 phút
```

Cần Python 3, pandas, numpy, scipy, networkx, matplotlib. Phần chậm nhất là betweenness của mạng PPI và mạng tổng hợp.

## Tài liệu tham khảo

- Zitnik, Agrawal, Leskovec. *Modeling polypharmacy side effects with graph convolutional networks*. Bioinformatics, 2018 (Decagon).
- Kipf, Welling. *Variational Graph Auto-Encoders*. 2016.
- Schlichtkrull và cộng sự. *Modeling Relational Data with Graph Convolutional Networks* (R-GCN). 2018.
- Marinka Zitnik, Rok Sosič, Sagar Maheshwari, Jure Leskovec. *BioSNAP Datasets: Stanford Biomedical Network Dataset Collection*. http://snap.stanford.edu/biodata
