# Tóm tắt số liệu MovieLens 100K

File này do `python -m src.pipeline` sinh ra, không sửa tay.

## Dữ liệu và tiền xử lý

| Bước | Kết quả |
|---|---|
| Dữ liệu gốc | 100,000 tương tác, 943 người dùng, 1,682 phim |
| Ô thiếu trong bảng tương tác | 0 |
| Cặp (người dùng, phim) trùng đã bỏ | 0 |
| Dòng rating/timestamp không hợp lệ đã bỏ | 0 |
| Phim nhiễu (tên «unknown» hoặc thiếu ngày phát hành) | 1 phim, 9 tương tác đã bỏ |
| Phim thiếu `video_release_date` (cột bỏ) | 1,682 |
| Lọc 5-core (1 vòng) | bỏ 713 tương tác |
| Sau xử lý | 99,278 tương tác, 943 người dùng, 1,348 phim, mật độ 7.81% |

Phân bố rating: 1★ 5,899, 2★ 11,259, 3★ 26,960, 4★ 34,031, 5★ 21,129. Số cạnh tích cực (rating ≥ 4): 55,160.

## Đồ thị

- 2,291 nút, 99,278 cạnh, hai phía: True, số thành phần liên thông: 1.
- Bậc người dùng: nhỏ nhất 19, trung vị 64, trung bình 105.3, lớn nhất 648.
- Bậc phim: nhỏ nhất 5, trung vị 43, trung bình 73.6, lớn nhất 583.

## Luật lũy thừa

| Phía | x_min | α (MLE) | KS | Tỉ lệ nút ở đuôi | R² log-log (đuôi) |
|---|---|---|---|---|---|
| Người dùng | 258 | 4.89 | 0.073 | 9% | 0.982 |
| Phim | 275 | 5.30 | 0.072 | 4% | 0.951 |

## Hệ số phân cụm

- Hệ số phân cụm thường (trung bình): 0.0000.
- Hệ số phân cụm hai phía trung bình: người dùng 0.0892, phim 0.0668.

## Độ trung tâm

Betweenness xấp xỉ với 300 đỉnh nguồn lấy mẫu. Trung bình: người dùng 8.85e-04, phim 5.11e-04; 1% nút có betweenness cao nhất chiếm 22% tổng betweenness. Tương quan Spearman giữa bậc và betweenness của phim: 0.977. Closeness trung bình của 10 phim ít tương tác nhất: 0.3558.

| Phim | Bậc | Rating TB | Degree centrality | Betweenness | Closeness |
|---|---|---|---|---|---|
| Star Wars (1977) | 583 | 4.36 | 0.6182 | 0.01361 | 0.5256 |
| Contact (1997) | 509 | 3.8 | 0.5398 | 0.01589 | 0.5081 |
| Fargo (1996) | 508 | 4.16 | 0.5387 | 0.01138 | 0.507 |
| Return of the Jedi (1983) | 507 | 4.01 | 0.5376 | 0.00892 | 0.5079 |
| Liar Liar (1997) | 485 | 3.16 | 0.5143 | 0.01556 | 0.5019 |
| English Patient, The (1996) | 481 | 3.66 | 0.5101 | 0.01883 | 0.5012 |
| Scream (1996) | 478 | 3.44 | 0.5069 | 0.01712 | 0.5012 |
| Toy Story (1995) | 452 | 3.88 | 0.4793 | 0.00737 | 0.4947 |
| Air Force One (1997) | 431 | 3.63 | 0.4571 | 0.01321 | 0.4905 |
| Independence Day (ID4) (1996) | 429 | 3.44 | 0.4549 | 0.00645 | 0.4898 |

## Thời gian và chia tập

- 32 tuần có dữ liệu, trung vị 2,515 tương tác/tuần, tuần cao nhất bắt đầu 1997-11-10 với 9,033 tương tác.
- Khoảng thời gian từ lượt đánh giá đầu đến lượt cuối của mỗi người dùng: trung vị 49 phút; 52.8% dưới 1 giờ, 67.8% dưới 1 ngày, 19.1% trên 30 ngày.

| Tập | Tương tác | Người dùng | Phim | Từ | Đến | Người dùng mới | Phim mới |
|---|---|---|---|---|---|---|---|
| train | 79,422 | 750 | 1,339 | 1997-09-20 | 1998-03-06 | — | — |
| val | 9,928 | 198 | 1,143 | 1998-03-06 | 1998-03-31 | 116 | 2 |
| test | 9,928 | 166 | 1,229 | 1998-03-31 | 1998-04-22 | 97 | 9 |
