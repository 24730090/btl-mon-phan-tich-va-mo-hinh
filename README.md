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

Đồ án gồm phần dữ liệu và phân tích đồ thị (`src/pipeline.py`) và phần mô hình dự đoán liên kết (`src/train.py`, xem mục «Mô hình và kết quả»).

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

Dữ liệu đủ nhẹ để phân tích nguyên bản trên một máy, **không lấy mẫu con** (phần mô hình giới hạn số loại quan hệ, xem mục «Mô hình và kết quả»). Dữ liệu thô và dữ liệu đã xử lý nằm trong `data/`, không đưa lên repo; `python -m src.pipeline` tải và sinh lại.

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

## Mô hình và kết quả

Mọi số trong mục này lấy từ lần chạy `python -m src.train` gần nhất: [`reports/model/summary.md`](reports/model/summary.md) (bản máy đọc `summary.json`; bảng theo loại quan hệ `results_by_relation.csv`, thí nghiệm nhiễu `noise_results.csv`).

### Thiết lập

- **Phạm vi quan hệ.** Mô hình dùng 645 thuốc, 19,089 protein và **52 loại quan hệ**: `ppi`, `drug_target` và **50 loại tác dụng phụ có nhiều cặp thuốc nhất** (không phải đủ 963 loại). Lý do là tốc độ, đo thử riêng trên CPU Mac mini (số đo thử không lưu trong `reports/`): một epoch R-GCN mất 1.4 giây với 50 loại, 4.4 giây với 200 loại và 27 giây với đủ 963 loại; đủ 963 loại thì huấn luyện nhiều mô hình cùng thí nghiệm nhiễu không khả thi. Chọn các loại phổ biến nhất vì mỗi loại có nhiều cạnh để chia train / validation / test (loại nhỏ nhất trong 50 loại vẫn có hơn 15,000 cặp thuốc).
- **Dữ liệu (bộ ba).** Bảng (chủ thể, quan hệ, đối tượng) từ bước tiền xử lý; mỗi loại quan hệ chia ngẫu nhiên 80 / 10 / 10 (seed 42): 1,367,895 cạnh train, 170,962 validation, 170,962 test.
- **Lấy mẫu âm.** Với mỗi cạnh thật (u, r, v) tạo một cạnh giả (u, r, v') bằng cách thay nút đích v bằng nút ngẫu nhiên cùng loại (thuốc cho loại tác dụng phụ, protein cho `ppi` và `drug_target`), bỏ những bộ ba trùng một cạnh thật. Khi huấn luyện, cạnh giả lấy lại mỗi epoch; validation và test dùng một tập cạnh giả cố định, mỗi cạnh thật một cạnh giả.
- **Tránh lộ đáp án.** Mỗi epoch lấy ngẫu nhiên 30% cạnh train của từng loại (tối đa 100,000 cạnh `ppi` và 20,000 cạnh mỗi loại khác) làm cạnh cần dự đoán và **bỏ chúng khỏi đồ thị truyền tin** của epoch đó. Khi đánh giá, đồ thị truyền tin gồm toàn bộ cạnh train; cạnh validation và test không bao giờ nằm trong đó.
- **Bộ mã hoá.** Nút không có đặc trưng nên đầu vào là bảng nhúng học được (64 chiều). Sau đó 2 lớp R-GCN (64 chiều, trung bình theo láng giềng của từng loại quan hệ, trọng số mỗi quan hệ phân rã theo 16 basis; `drug_target` có thêm quan hệ ngược), cộng đường tắt từ bảng nhúng vào đầu ra để được Z. **VGAE** thêm nhánh log độ lệch chuẩn ở lớp hai, lấy mẫu z = μ + σ·ε khi huấn luyện, dùng μ khi đánh giá.
- **Bộ giải mã DistMult.** Điểm của (u, r, v) = Σ z_u · R_r · z_v với R_r là vector tham số của quan hệ r.
- **Hàm mất mát.** GAE: cross-entropy nhị phân trên cạnh thật (nhãn 1) và cạnh giả (nhãn 0). VGAE: cộng thêm KL(q(z) ‖ N(0, I)) với trọng số 0.001.
- **Baseline.** (1) DistMult không GNN: Z là bảng nhúng học thẳng. (2) GCN không phân biệt quan hệ: cùng kiến trúc nhưng gộp mọi loại cạnh thành một.
- **Huấn luyện.** Adam, 100 epoch, lr 0.01 (lớp R-GCN nhân 0.3), khởi động 5 epoch rồi giảm theo cosine, cắt gradient ở 1; giữ epoch có AUROC validation (trung bình theo loại quan hệ) cao nhất. Siêu tham số (lr, tỉ lệ lr của lớp R-GCN, đường tắt, trọng số KL 0.1 / 0.01 / 0.001, số basis, số chiều) chọn trên validation của bản 50 loại, không dùng test; thử với lr 0.01 không khởi động thì AUROC validation của R-GCN sập giữa chừng huấn luyện, nên mới thêm khởi động và hạ lr lớp R-GCN (các lượt thử này không lưu trong `reports/`). Chạy trên **CPU** (4 luồng): thử MPS thì R-GCN này chậm hơn (1.9 so với 1.4 giây mỗi epoch, đo thử riêng).

### So sánh mô hình (tập test)

AUROC, AUPRC, AP@50 là trung bình theo từng loại quan hệ (AP@50 tính như Decagon: xếp mọi cặp thật và giả theo điểm, lấy 50 cặp đầu); cột «Tổng» tính trên mọi cặp gộp lại. Thời gian là 100 epoch trên CPU, máy đang chạy việc khác nên chỉ so được thứ tự.

| Mô hình | Tổng AUROC | ppi AUROC | Thuốc–đích AUROC | Tác dụng phụ AUROC | Tác dụng phụ AUPRC | Tác dụng phụ AP@50 | Thời gian |
|---|---|---|---|---|---|---|---|
| DistMult (không GNN) | 0.8417 | 0.8843 | 0.8942 | 0.7994 | 0.7526 | 0.5844 | 39 s |
| GCN (không phân biệt quan hệ) | 0.8377 | 0.8880 | 0.8949 | 0.7954 | 0.7498 | 0.5912 | 97 s |
| R-GCN + DistMult (GAE) | 0.8190 | 0.8775 | 0.8802 | 0.7720 | 0.7253 | 0.4508 | 151 s |
| R-GCN + DistMult (VGAE) | 0.8123 | 0.8629 | 0.9061 | 0.7714 | 0.7248 | 0.4497 | 211 s |

**Kết quả không như kỳ vọng: bộ mã hoá R-GCN không thắng baseline.** DistMult thuần đạt AUROC tổng 0.8417, cao hơn GAE (0.8190) và VGAE (0.8123); GCN không phân biệt quan hệ cũng nhỉnh hơn R-GCN. Giả thuyết (chưa kiểm): nút không có đặc trưng và mạng thuốc – thuốc rất dày (mật độ 0.3056, mỗi thuốc có trung vị 167 láng giềng) nên bảng nhúng riêng của từng nút đã đủ nhớ cấu trúc, còn trung bình theo láng giềng làm nhoè thông tin riêng của nút. Thử tăng số basis (16 → 53) và số chiều (64 → 128) cho GAE không cải thiện AUROC validation (lượt thử riêng, không lưu trong `reports/`), nên không phải nút thắt. Kết quả không so trực tiếp được với bài báo Decagon (đủ 963 loại, bộ giải mã tensor, cách chia dữ liệu khác).

GAE và VGAE ngang nhau: AUROC tác dụng phụ 0.7720 và 0.7714; VGAE tốt hơn ở thuốc – đích (0.9061 so với 0.8802) nhưng kém ở `ppi` (0.8629 so với 0.8775).

### ROC của 5 loại tác dụng phụ phổ biến nhất

![ROC top 5](reports/figures/model_roc_top5.png)

AUROC trên tập test (DistMult / GCN / GAE / VGAE); `ppi` và thuốc – đích ở bảng trên và hai ô cuối của hình.

| Tác dụng phụ | DistMult | GCN | GAE | VGAE |
|---|---|---|---|---|
| arterial pressure NOS decreased | 0.7948 | 0.7842 | 0.7668 | 0.7653 |
| anaemia | 0.7938 | 0.7884 | 0.7633 | 0.7653 |
| Difficulty breathing | 0.8001 | 0.7937 | 0.7690 | 0.7675 |
| nausea | 0.8031 | 0.7946 | 0.7740 | 0.7726 |
| neumonia | 0.8071 | 0.8051 | 0.7822 | 0.7824 |

Năm loại này cho AUROC gần nhau (0.76 – 0.81) và cùng thứ tự mô hình như bảng tổng.

### Thí nghiệm nhiễu: GAE so với VGAE

Làm nhiễu **tập train** (cả đồ thị truyền tin lẫn cạnh cần dự đoán), vẫn đánh giá trên test sạch: *thêm cạnh sai* (bộ ba giả, gắn nhãn là cạnh thật) bằng 20% hoặc 50% số cạnh train, hoặc *xoá ngẫu nhiên* 30% hoặc 60% cạnh train. Mỗi mức chạy 2 seed (42, 43), 60 epoch, nên AUROC không bằng bảng trên (100 epoch); bảng là AUROC test trung bình theo loại quan hệ, trung bình ± độ lệch chuẩn giữa hai seed.

| Nhiễu | Mức | GAE | VGAE |
|---|---|---|---|
| không | 0% | 0.7628 ± 0.0004 | 0.7636 ± 0.0013 |
| thêm cạnh sai | 20% | 0.7606 ± 0.0032 | 0.7611 ± 0.0044 |
| thêm cạnh sai | 50% | 0.7465 ± 0.0156 | 0.7438 ± 0.0221 |
| xoá cạnh | 30% | 0.7601 ± 0.0009 | 0.7611 ± 0.0015 |
| xoá cạnh | 60% | 0.7575 ± 0.0009 | 0.7587 ± 0.0017 |

![Thí nghiệm nhiễu](reports/figures/model_noise.png)

**Chưa chứng minh được VGAE ổn định hơn GAE.** Thêm 50% cạnh sai làm AUROC của GAE tụt 0.0163 (0.7628 → 0.7465) và của VGAE tụt 0.0198 (0.7636 → 0.7438), tức VGAE không tụt ít hơn, độ lệch chuẩn giữa hai seed còn lớn hơn (0.0221 so với 0.0156). Với xoá cạnh, VGAE cao hơn GAE 0.0010 – 0.0012 ở mọi mức, nhưng chênh lệch cùng cỡ độ lệch chuẩn nên không kết luận được. Cả hai mô hình đều bền với nhiễu mức vừa (xoá 60% cạnh chỉ làm AUROC tụt khoảng 0.005). Với chỉ 2 seed, kết luận chắc hơn cần thêm seed và mức nhiễu.

### Trực quan hoá không gian nhúng Z (t-SNE)

![t-SNE GAE](reports/figures/model_tsne_gae.png)

![t-SNE VGAE](reports/figures/model_tsne_vgae.png)

t-SNE (cài đặt riêng ở `src/tsne.py`) trên 645 thuốc và 2,000 protein lấy ngẫu nhiên. Thuốc và protein tách thành hai vùng riêng. **Dữ liệu Decagon không có nhãn chức năng của protein** (chỉ có mã gene), nên ô bên phải tô protein theo cộng đồng Louvain của mạng PPI (chỉ cạnh train), là nhóm theo cấu trúc chứ không phải chức năng sinh học. Định lượng bằng tất cả protein: trong 10 láng giềng gần nhất của một protein trong Z có 0.515 (GAE) và 0.490 (VGAE) cùng cộng đồng PPI với nó, trong khi mức ngẫu nhiên là 0.117 (25 cộng đồng). Vậy protein gần nhau trong mạng PPI cũng đứng gần nhau trong Z; đối chiếu với chức năng thật ở đoạn dưới.

**Đối chiếu với chức năng protein (Gene Ontology).** Dữ liệu Decagon không có nhãn chức năng, nên `python -m src.function_check` lấy chú thích GO quá trình sinh học cho protein người từ GO Consortium (`goa_human.gaf`, tạo ngày 2026-05-21) và ghép với mã gene Entrez qua bảng gene NCBI (`Homo_sapiens.gene_info`); hai tệp tự tải vào `data/raw/go/`. Bỏ chú thích suy từ tương tác vật lý (bằng chứng IPI), ND và qualifier NOT; chỉ giữ thuật ngữ có 5 – 500 protein trong đồ thị (4,591 thuật ngữ); 15,417 trên 19,089 protein có nhãn. Với mỗi protein có nhãn, lấy 10 láng giềng gần nhất trong Z và đo tỉ lệ cặp có chung ít nhất một thuật ngữ (kết quả ở [`reports/model/go_check.md`](reports/model/go_check.md)):

| Cặp so sánh | Chung ≥ 1 thuật ngữ GO | Jaccard trung bình |
|---|---|---|
| cặp protein ngẫu nhiên | 0.0263 | 0.0026 |
| cặp láng giềng PPI (cạnh train) | 0.2750 | 0.0419 |
| láng giềng gần nhất trong Z, DistMult | 0.2670 | 0.0804 |
| láng giềng gần nhất trong Z, GCN | 0.2357 | 0.0662 |
| láng giềng gần nhất trong Z, R-GCN GAE | 0.2223 | 0.0628 |
| láng giềng gần nhất trong Z, R-GCN VGAE | 0.2073 | 0.0576 |

![Đối chiếu GO](reports/figures/model_go_knn.png)

Protein đứng gần nhau trong Z có chung chức năng nhiều hơn ngẫu nhiên khoảng 8 lần (GAE 22.2% so với 2.6%), nhưng chưa vượt cặp láng giềng PPI trực tiếp (27.5%), và R-GCN không hơn DistMult ở phép đo này.

### Ví dụ diễn giải: vì sao cặp (thuốc A, protein B) có điểm cao

Chọn bằng quy tắc cố định, không chọn tay: trong các cặp thuốc – đích của tập test mà thuốc đã có đích trong train và có 20 – 250 cạnh nối với hai nút, lấy cặp GAE cho điểm cao nhất. Đây là một ví dụ minh hoạ, không đại diện cho mọi cặp.

![Diễn giải](reports/figures/model_explain.png)

Cặp thuốc `CID000004140` – protein gene `9283` (quan hệ `drug_target`, cạnh test không nằm trong đồ thị truyền tin): logit 1.18, xác suất 0.765. Thuốc có 123 đích trong tập train; protein có 2 láng giềng PPI, không láng giềng nào là đích khác của thuốc. Để xem mô hình dựa vào láng giềng nào, bỏ lần lượt từng cạnh trong 218 cạnh nối với thuốc A hoặc protein B khỏi đồ thị truyền tin, mã hoá lại rồi đo điểm tụt (mã hoá trên đồ thị con 2 bước cho cùng logit với chạy cả đồ thị). Bảng đầy đủ: `reports/model/explain_edges.csv`; 8 cạnh đóng góp nhiều nhất:

| Gắn với | Láng giềng | Quan hệ | Logit tụt | Ghi chú |
|---|---|---|---|---|
| protein B | gene `5547` | protein-protein interaction | 0.431 | láng giềng PPI của protein B |
| thuốc A | `CID000005771` | heart attack | 0.259 | |
| thuốc A | `CID000002474` | chest pain | 0.129 | |
| thuốc A | `CID000060147` | diarrhea | 0.115 | |
| thuốc A | `CID000002474` | thrombocytopenia | 0.082 | |
| thuốc A | `CID000003016` | nausea | 0.071 | |
| thuốc A | `CID000005234` | body temperature increased | 0.063 | |
| thuốc A | `CID000003016` | heart rate increased | 0.059 | |

Cả 8 cạnh đều làm điểm tụt, tức đều kéo điểm lên. Cạnh mạnh nhất là **PPI của protein B** với gene `5547` (tụt 0.431, khoảng 37% logit); protein B chỉ có 2 láng giềng PPI nên mỗi láng giềng có trọng lượng lớn. Bảy cạnh tiếp theo đều là **thuốc láng giềng của A** (cùng gây một tác dụng phụ khi dùng chung với A), mạnh nhất là `CID000005771` qua «heart attack» (tụt 0.259). Nói cách khác, trong thí nghiệm bỏ từng cạnh, điểm của cặp phụ thuộc nhiều nhất vào một láng giềng PPI của B, rồi tới các thuốc nối với A qua tác dụng phụ khi dùng chung; không phải láng giềng nào cũng kéo điểm lên: 109 trong 218 cạnh làm logit tăng khi bị bỏ, mạnh nhất là láng giềng PPI còn lại của B (gene `23189`, logit tăng 0.671). Dữ liệu không kèm tên thuốc và protein nên chưa gắn được với cơ chế sinh học cụ thể.

### Hạn chế

- Chỉ 50 trong 963 loại tác dụng phụ (chọn theo độ phổ biến, chưa kiểm khi dùng đủ), nên kết quả không so trực tiếp được với bài báo Decagon.
- R-GCN không thắng baseline DistMult và GCN ở cấu hình này; chưa thử đặc trưng nút (dữ liệu không có) hay bộ giải mã tensor của Decagon.
- Cạnh giả cho validation và test lấy ngẫu nhiên (một cạnh giả cho mỗi cạnh thật), dễ hơn lấy cạnh giả khó; AUROC phản ánh bài toán dễ hơn thực tế.
- Thí nghiệm nhiễu chỉ có 2 seed và 60 epoch; mọi kết quả chính một seed (42).
- Dữ liệu không có nhãn chức năng; đối chiếu chức năng dùng nhãn GO ghép từ nguồn ngoài (15,417 trên 19,089 protein) và chưa vượt mức của cặp láng giềng PPI trực tiếp; diễn giải chỉ một cặp ví dụ, là độ nhạy khi bỏ từng cạnh riêng lẻ.

## Demo

Demo dùng checkpoint đã huấn luyện ở `data/checkpoints/` (không huấn luyện lại) và chỉ cần thư viện chuẩn Python cùng torch, torch-geometric, numpy, pandas; không cần Jupyter, không tải gì từ mạng.

```
python -m demo.app --port 8000     # mở http://127.0.0.1:8000/ (chỉ nghe 127.0.0.1)
python -m demo.cli                 # cùng ba ví dụ ở dạng chữ, phương án dự phòng
python -m demo.cli --kiem-tra      # đối chiếu diễn giải nhanh với src.explain chạy cả đồ thị
```

Ba thao tác trên trang: **Tính điểm** (logit và xác suất của một bộ ba dưới 4 mô hình, kèm cho biết bộ ba đang ở train, val, test hay không có trong dữ liệu), **Gợi ý top 10** (10 đối tượng GAE chấm cao nhất cho một chủ thể và một quan hệ, đã loại cạnh train, đánh dấu cạnh val/test bị giấu mà mô hình tìm lại được), **Diễn giải (GAE)** (bỏ từng cạnh láng giềng, 8 cạnh làm logit tụt nhiều nhất). Có sẵn ba ví dụ bấm một lần: cặp diễn giải `CID000004140` – gene `9283`, một cạnh tác dụng phụ bị giấu mà GAE xếp hạng 1, một cặp thuốc – đích ngẫu nhiên không có trong dữ liệu. Dữ liệu không có tên thuốc hay tên protein nên giao diện dùng mã.

Thời gian đo trên máy phát triển (CPU), vài lần chạy: khởi động (nạp và chia đồ thị, nạp 4 checkpoint, mã hoá Z cho từng mô hình) khoảng 7 – 11 s khi máy rảnh (có lần 25 s khi máy đang bận); tính điểm dưới 1 ms; top 10 vài ms; diễn giải 218 cạnh khoảng 4 – 12 s tuỳ tải máy. Diễn giải trong demo chỉ mã hoá lại phần bị bỏ cạnh ảnh hưởng chứ không chạy lại cả đồ thị; đã kiểm logit cơ sở và độ tụt của 3 cạnh đầu khớp `src.explain.pair_logit` đến 5 chữ số thập phân.

Ví dụ diễn giải được tính lại ngày 02/12/2026 sau khi sửa `--explain-only` dựng mô hình đúng cấu hình nối tắt như lúc huấn luyện; logit GAE của cặp diễn giải trong demo (1.18) khớp mục «Ví dụ diễn giải».

### Chạy trên máy sạch

Repo không chứa `data/` (dữ liệu đã xử lý khoảng 22 MB, 4 checkpoint khoảng 21 MB). Bản đóng gói nằm ở GitHub Release:

- Trang: https://github.com/24730090/btl-mon-phan-tich-va-mo-hinh/releases/tag/demo-data-v1
- File: `demo-data-v1.zip`, 42,099,875 byte (khoảng 40 MiB)
- sha256: `fb1a6c47f76da2c13e924693f201e85e20280f92959c4384ff1a6d1159c5539d`

```
pip install -r requirements.txt
python -m demo.fetch_assets        # tải zip, kiểm sha256, giải nén vào data/ (thêm --force để ghi đè)
python -m demo.app                 # hoặc python -m demo.cli
```

Cách thay thế là tự tạo lại: `python -m src.pipeline` (khoảng 6 phút) rồi `python -m src.train` (khoảng 1 giờ trên CPU); checkpoint tự huấn luyện có thể lệch chút so với bản đóng gói.

## Cấu trúc và cách chạy

```
src/download.py     tải 3 file từ BioSNAP vào data/raw
src/preprocess.py   làm sạch, lọc loại quan hệ hiếm, sinh bộ ba
src/graph.py        dựng các lớp đồ thị và đồ thị tổng hợp (networkx)
src/eda.py          phân tích đồ thị, vẽ hình
src/pipeline.py     chạy toàn bộ phần dữ liệu, ghi reports/summary.{md,json}
src/split.py        chọn quan hệ, chia train / val / test, lấy mẫu âm, nhiễu
src/models.py       R-GCN 2 lớp, DistMult, GAE / VGAE, baseline
src/metrics.py      AUROC, AUPRC, AP@50, đường ROC
src/train.py        huấn luyện, so sánh mô hình, thí nghiệm nhiễu, ghi reports/model
src/report.py       bảng, hình (ROC, t-SNE, nhiễu, diễn giải), reports/model/summary.{md,json}
src/tsne.py         t-SNE chính xác bằng torch
src/explain.py      ví dụ diễn giải (bỏ từng cạnh láng giềng)
src/function_check.py  đối chiếu Z với chức năng protein (Gene Ontology)
demo/core.py        nạp 4 checkpoint, tính điểm, top-k, diễn giải (demo)
demo/app.py         máy chủ web nhỏ (http.server) + demo/page.html
demo/cli.py         chạy các ví dụ ở dạng chữ
demo/fetch_assets.py tải dữ liệu và checkpoint cho demo từ GitHub Release
```

```
pip install -r requirements.txt
python -m src.pipeline                 # dữ liệu và phân tích đồ thị, khoảng 6 phút
python -m src.train                    # mô hình đầy đủ, khoảng 1 giờ trên CPU
python -m src.train --quick            # chạy nhanh (8 loại tác dụng phụ, 20 epoch, bỏ nhiễu) để kiểm tra
python -m src.train --explain-only     # tạo lại ví dụ diễn giải từ checkpoint đã huấn luyện
```

Cần Python 3, pandas, numpy, scipy, networkx, matplotlib, torch (2.15), torch-geometric (2.8.1). Phần chậm của `src.pipeline` là betweenness của mạng PPI và mạng tổng hợp. `src.train` cần `src.pipeline` chạy trước (đọc `data/processed`) và lưu checkpoint vào `data/checkpoints` (không đưa lên repo). Lần chạy ghi trong README: `python -m src.train` trên CPU Mac mini, 3,237 giây cho toàn bộ (gồm thí nghiệm nhiễu, t-SNE, diễn giải); mã nguồn `src/` có seed cố định nhưng kết quả có thể lệch chút giữa các lần chạy do thứ tự cộng số thực đa luồng.

## Tài liệu tham khảo

- Zitnik, Agrawal, Leskovec. *Modeling polypharmacy side effects with graph convolutional networks*. Bioinformatics, 2018 (Decagon).
- Kipf, Welling. *Variational Graph Auto-Encoders*. 2016.
- Schlichtkrull và cộng sự. *Modeling Relational Data with Graph Convolutional Networks* (R-GCN). 2018.
- Marinka Zitnik, Rok Sosič, Sagar Maheshwari, Jure Leskovec. *BioSNAP Datasets: Stanford Biomedical Network Dataset Collection*. http://snap.stanford.edu/biodata
