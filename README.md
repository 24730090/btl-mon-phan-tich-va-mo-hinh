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

## Tiến độ

- [x] Chọn đề tài và dữ liệu (MovieLens)
- [ ] Tải, tiền xử lý dữ liệu, mô hình hoá đồ thị hai phía
- [ ] Phân tích đồ thị và phân bố theo thời gian
- [ ] Mô hình: Matrix Factorization, LightGCN, Dynamic GNN (TGN)
- [ ] Báo cáo, slide, demo
