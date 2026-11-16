# Graph Neural Networks trong hệ khuyến nghị: Dynamic Graph Neural Networks Learning

Đồ án môn **Phân tích và mô hình mạng xã hội (IE233)**, lớp IE233.G11.CN1.CNTT, CITD – Trường ĐH Công nghệ Thông tin, ĐHQG-HCM. Giảng viên: thầy Hà Lê Hoài Trung. Đề tài: Bài tập 01 «Graph Neural Networks in Modern Recommender Systems: Dynamic Graph Neural Networks Learning», dữ liệu MovieLens.

## Nhóm

| Thành viên | MSSV |
|---|---|
| Nguyễn Thị Hồng Phúc | 24730132 |
| Nguyễn Thanh Phúc | 24730131 |
| Nguyễn Ngọc Danh | 24730090 |
| Mai Hoàng Hưng | 24730099 |

## Bài toán

Hệ khuyến nghị dự đoán người dùng sẽ thích những phim nào tiếp theo. Tương tác người dùng – phim tự nhiên là một đồ thị, nên GNN có thể học biểu diễn của người dùng và phim bằng cách lan truyền thông tin qua các cạnh (message passing), thay vì chỉ nhìn từng cặp riêng lẻ như Matrix Factorization. Trong thực tế đồ thị này thay đổi theo thời gian: người dùng mới xuất hiện, sở thích dịch chuyển, phim mới ra. Đồ án làm trước trên đồ thị tĩnh (baseline), sau đó mở rộng sang mô hình động dùng thông tin thời gian của từng cạnh.

Mục đích dự đoán: **xếp hạng (ranking)** top-K phim cho mỗi người dùng, tương đương dự đoán liên kết người dùng → phim trong tương lai. Rating ≥ 4 được coi là phản hồi tích cực khi huấn luyện dạng implicit.

## Mô hình hoá mạng

| Thành phần | Trong đồ án |
|---|---|
| Nút | Hai loại: **người dùng** (thông tin phụ: tuổi, giới tính, nghề nghiệp) và **phim** (thông tin phụ: tên, năm, 19 thể loại) |
| Cạnh | Một lượt người dùng đánh giá một phim; chỉ nối người dùng với phim nên đồ thị **hai phía (bipartite)** |
| Hướng | **Vô hướng** khi lan truyền (thông tin đi cả hai chiều người dùng ↔ phim) |
| Trọng số | **Rating 1..5** |
| Thời gian | Mỗi cạnh mang **timestamp**; nhìn theo thời gian, dữ liệu là chuỗi sự kiện (người dùng, phim, thời điểm, rating) dùng cho mô hình động |

![Đồ thị con minh hoạ](reports/figures/bipartite_sample.png)

## Dữ liệu: MovieLens 100K

Nguồn: [GroupLens](https://grouplens.org/datasets/movielens/100k/). Các file dùng: `u.data` (User_ID, Item_ID, Rating, Timestamp), `u.user` (thông tin phụ người dùng), `u.item` (thông tin phụ phim).

Tiền xử lý (`src/preprocess.py`): kiểm tra ô thiếu, cặp trùng, rating/timestamp không hợp lệ (đều bằng 0 trong bản gốc); bỏ 1 phim nhiễu (tên «unknown», không có ngày phát hành, 9 tương tác); bỏ cột `video_release_date` trống hoàn toàn; lọc 5-core (bỏ 713 tương tác của phim có dưới 5 lượt đánh giá). Sau xử lý còn **99,278 tương tác, 943 người dùng, 1,348 phim**, mật độ 7.81%, đồ thị liên thông (1 thành phần).

Số liệu đầy đủ của lần chạy gần nhất: [`reports/summary.md`](reports/summary.md) (bản máy đọc: `reports/summary.json`).

## Phân tích đồ thị (các độ đo đã học trên lớp)

**Bậc và histogram bậc.** Bậc người dùng: nhỏ nhất 19, trung vị 64, trung bình 105.3, lớn nhất 648. Bậc phim: nhỏ nhất 5, trung vị 43, trung bình 73.6, lớn nhất 583. Trung bình lớn hơn trung vị nhiều: phân bố lệch phải, một số ít nút có rất nhiều tương tác.

![Histogram bậc](reports/figures/degree_histogram.png)

**Có tuân theo luật lũy thừa không.** Vẽ CCDF trên log-log và ước lượng số mũ α theo MLE, chọn x_min theo khoảng cách KS nhỏ nhất. Chỉ phần đuôi khớp đường thẳng: người dùng từ bậc 258 (9% số nút, α = 4.89), phim từ bậc 275 (4% số nút, α = 5.30). Phần lớn phân bố cong xuống trên log-log, nên dữ liệu **có đuôi dài nhưng không phải luật lũy thừa thuần**; α ≈ 5 cũng dốc hơn nhiều so với khoảng 2–3 thường gặp ở mạng scale-free. Hệ quả cho mô hình: phim phổ biến chiếm nhiều cạnh (popularity bias), cần chuẩn hoá theo bậc khi lan truyền như trong LightGCN.

![CCDF log-log](reports/figures/degree_ccdf_loglog.png)

**Hệ số phân cụm.** Đồ thị hai phía không có tam giác nên hệ số phân cụm thường bằng 0.0000. Dùng hệ số phân cụm hai phía (đo mức chồng lấn láng giềng giữa các nút cùng phía): người dùng 0.0892, phim 0.0668.

**Độ trung tâm.** Degree centrality (chuẩn hoá theo số nút phía bên kia), betweenness xấp xỉ bằng 300 đỉnh nguồn lấy mẫu, closeness tính cho 10 phim nhiều tương tác nhất:

| Phim | Bậc | Degree centrality | Betweenness | Closeness |
|---|---|---|---|---|
| Star Wars (1977) | 583 | 0.6182 | 0.01361 | 0.5256 |
| Contact (1997) | 509 | 0.5398 | 0.01589 | 0.5081 |
| Fargo (1996) | 508 | 0.5387 | 0.01138 | 0.507 |
| Return of the Jedi (1983) | 507 | 0.5376 | 0.00892 | 0.5079 |
| Liar Liar (1997) | 485 | 0.5143 | 0.01556 | 0.5019 |

Closeness trung bình của 10 phim ít tương tác nhất là 0.3558. Tương quan Spearman giữa bậc và betweenness của phim là 0.977, và 1% nút có betweenness cao nhất chiếm 22% tổng betweenness: phim phổ biến vừa là hub vừa là cầu nối chính giữa các nhóm người dùng.

![Bậc và betweenness](reports/figures/item_degree_vs_betweenness.png)

**Tương tác theo thời gian.** Dữ liệu trải 32 tuần (20/09/1997 – 22/04/1998), trung vị 2,515 tương tác/tuần, tuần cao nhất (bắt đầu 10/11/1997) có 9,033 tương tác.

![Tương tác theo thời gian](reports/figures/interactions_over_time.png)

Khoảng thời gian từ lượt đánh giá đầu đến lượt cuối của mỗi người dùng có trung vị 49 phút: 52.8% người dùng đánh giá xong trong dưới 1 giờ, 67.8% dưới 1 ngày, chỉ 19.1% hoạt động trên 30 ngày. Timestamp của MovieLens là lúc người dùng chấm điểm trên web, phần lớn theo một phiên, chứ không phải lúc xem phim; mô hình động chỉ học được tiến hoá sở thích từ nhóm người dùng hoạt động lâu.

![Khoảng thời gian hoạt động](reports/figures/user_activity_span.png)

**Chia tập theo thời gian** (80/10/10 theo mốc timestamp toàn cục, không rò rỉ tương lai vào train):

| Tập | Tương tác | Người dùng | Phim | Từ | Đến | Người dùng mới (chưa có trong train) |
|---|---|---|---|---|---|---|
| train | 79,422 | 750 | 1,339 | 1997-09-20 | 1998-03-06 | — |
| val | 9,928 | 198 | 1,143 | 1998-03-06 | 1998-03-31 | 116 |
| test | 9,928 | 166 | 1,229 | 1998-03-31 | 1998-04-22 | 97 |

Hơn nửa người dùng ở val và test chưa từng xuất hiện trong train (cold-start). Khi đánh giá sẽ báo riêng hai nhóm: người dùng đã có lịch sử và người dùng mới; mô hình tĩnh không có embedding cho người dùng mới, còn mô hình động dạng inductive (TGN, TGAT) xử lý được.

## Kế hoạch theo rubric

| Mục | Điểm | Nội dung | Trạng thái |
|---|---|---|---|
| 1. Giới thiệu bài toán | 1 | Vai trò GNN trong hệ khuyến nghị, tính động của đồ thị, mô hình hoá mạng | Đã có phần mô hình hoá |
| 2. Dữ liệu | 1 | Mô tả cột, tiền xử lý, phân bố tương tác theo thời gian, phân bố bậc và luật lũy thừa | Xong bước đầu (repo này) |
| 3. Cơ sở lý thuyết & model | 2 | Static GNN (GCN, GraphSAGE, LightGCN) và Dynamic GNN (TGN, TGAT); ego-network, encoder, message passing, hàm tương đồng | Đang đọc tài liệu |
| 4. Hiện thực chương trình | 4 | Baseline Matrix Factorization, LightGCN (PyTorch Geometric) so với TGN; neighbor sampling; dropout / LayerNorm chống over-smoothing; so sánh Recall@20, NDCG@20; diễn giải vai trò của thời gian | Chưa làm |
| Trình bày | 2 | Báo cáo theo khung 5 chương của môn, slide, demo chạy chương trình | Chưa làm |

## Cấu trúc thư mục

```
src/
  config.py       đường dẫn, tham số (k-core, tỉ lệ chia, seed)
  download.py     tải và giải nén MovieLens 100K
  preprocess.py   làm sạch, lọc k-core, ghi data/processed/
  graph.py        dựng đồ thị hai phía networkx
  split.py        chia train/val/test theo thời gian
  eda.py          bậc, luật lũy thừa, phân cụm, độ trung tâm, thời gian, vẽ hình
  pipeline.py     chạy toàn bộ các bước trên
reports/
  figures/        hình sinh ra từ pipeline
  summary.md      tóm tắt số liệu (sinh tự động)
  summary.json
data/             dữ liệu tải về và đã xử lý (không đưa lên git)
```

## Cách chạy

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
```

Lần đầu chạy tải khoảng 5 MB dữ liệu; cả pipeline chạy dưới 1 phút trên CPU. Hình nằm ở `reports/figures/`, số liệu ở `reports/summary.md`.

## Tiến độ

- [x] Chọn đề tài và dữ liệu (MovieLens)
- [x] Tải, tiền xử lý dữ liệu, mô hình hoá đồ thị hai phía
- [x] Phân tích đồ thị: bậc, luật lũy thừa, phân cụm, độ trung tâm, phân bố theo thời gian
- [x] Chia tập theo thời gian
- [ ] Baseline Matrix Factorization
- [ ] LightGCN (đồ thị tĩnh)
- [ ] Dynamic GNN (TGN)
- [ ] So sánh Recall@K, NDCG@K và diễn giải
- [ ] Báo cáo, slide, demo
