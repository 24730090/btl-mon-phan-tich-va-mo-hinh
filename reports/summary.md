# Tóm tắt số liệu Decagon (BioSNAP)

File này do `python -m src.pipeline` sinh ra, không sửa tay.

## Dữ liệu và tiền xử lý

| Bước | Kết quả |
|---|---|
| Dữ liệu gốc | PPI 715,612 cạnh; thuốc – đích 18,690 cạnh; thuốc – thuốc 4,649,441 dòng (cặp thuốc, tác dụng phụ) trên 63,473 cặp, 645 thuốc, 1,317 loại tác dụng phụ |
| Ô thiếu | 0 |
| Vòng lặp (nút nối với chính nó) đã bỏ | PPI 0, thuốc – thuốc 0 |
| Cạnh trùng (kể cả cạnh lưu hai chiều) đã bỏ | PPI 0, thuốc – đích 0, thuốc – thuốc 0 |
| Loại tác dụng phụ hiếm (dưới 500 cặp thuốc) đã bỏ | 354 loại, 73,154 dòng |
| Sau xử lý | 645 thuốc, 19,089 protein; PPI 715,612 cạnh; thuốc – đích 18,690 cạnh (284 thuốc có đích); thuốc – thuốc 4,576,287 cạnh theo loại trên 63,472 cặp, 963 loại quan hệ |
| Protein đích không có trong mạng PPI | 8 |

## Đồ thị và thành phần liên thông

| Đồ thị | Nút | Cạnh | Mật độ | Thành phần liên thông | Thành phần lớn nhất | Nút cô lập |
|---|---|---|---|---|---|---|
| Protein – protein | 19,089 | 715,612 | 0.0039 | 16 | 19,065 (99.87%) | 8 |
| Thuốc – protein đích (hai phía) | 3,932 | 18,690 | 0.0024 | 12 | 3,891 (98.96%) | 0 |
| Thuốc – thuốc (gộp các loại tác dụng phụ) | 645 | 63,472 | 0.3056 | 1 | 645 (100.00%) | 0 |
| Tổng hợp ba lớp | 19,734 | 797,774 | 0.0041 | 7 | 19,720 (99.93%) | 0 |

## Thống kê theo loại quan hệ

- 963 loại tác dụng phụ; số cặp thuốc mỗi loại: nhỏ nhất 502, trung vị 2,970, trung bình 4,752, lớn nhất 28,568.
- Mỗi cặp thuốc có trung vị 52 loại tác dụng phụ (trung bình 72.1, lớn nhất 505); 24.2% số cặp có trên 100 loại.

10 loại quan hệ lớn nhất (mật độ = số cặp / số cặp thuốc có thể có):

| Mã | Tác dụng phụ | Số cặp thuốc | Số thuốc liên quan | Mật độ |
|---|---|---|---|---|
| se:C0020649 | arterial pressure NOS decreased | 28,568 | 628 | 0.138 |
| se:C0002871 | anaemia | 27,006 | 626 | 0.130 |
| se:C0013404 | Difficulty breathing | 26,037 | 617 | 0.125 |
| se:C0027497 | nausea | 25,190 | 622 | 0.121 |
| se:C0032285 | neumonia | 24,430 | 611 | 0.118 |
| se:C0015672 | Fatigue | 24,260 | 608 | 0.117 |
| se:C0030193 | Pain | 23,894 | 606 | 0.115 |
| se:C0011991 | diarrhea | 23,848 | 608 | 0.115 |
| se:C0004093 | asthenia | 23,515 | 611 | 0.113 |
| se:C0042963 | emesis | 23,043 | 621 | 0.111 |

## Bậc

| Phân bố bậc | Nhỏ nhất | Trung vị | Trung bình | Lớn nhất |
|---|---|---|---|---|
| Protein trong mạng PPI | 0 | 33 | 75.0 | 2519 |
| Thuốc trong mạng thuốc – thuốc | 1 | 167 | 196.8 | 599 |
| Số đích của mỗi thuốc | 1 | 11 | 65.8 | 2840 |
| Số thuốc nhắm vào mỗi protein đích | 1 | 1 | 5.1 | 94 |

## Luật lũy thừa

| Phân bố | x_min | α (MLE) | KS | Tỉ lệ nút ở đuôi | R² log-log (đuôi) |
|---|---|---|---|---|---|
| Protein trong mạng PPI | 325 | 3.73 | 0.029 | 4% | 0.995 |
| Thuốc trong mạng thuốc – thuốc | 430 | 9.48 | 0.122 | 11% | 0.922 |
| Số đích của mỗi thuốc | 3 | 1.40 | 0.166 | 76% | 0.694 |
| Số thuốc nhắm vào mỗi protein đích | 2 | 1.59 | 0.104 | 20% | 0.590 |
| Kích thước loại quan hệ (số cặp) | 6573 | 3.00 | 0.099 | 25% | 0.910 |

## Hệ số phân cụm

- Mạng PPI: trung bình 0.2334, transitivity 0.2114 (mật độ 0.0039).
- Mạng thuốc – thuốc: trung bình 0.8115, transitivity 0.6220 (mật độ 0.3056).
- Mạng thuốc – đích (hai phía, không có tam giác nên hệ số thường 0.0000); hệ số phân cụm hai phía: thuốc 0.2103, protein 0.7856.

## Độ trung tâm

Betweenness mạng PPI và mạng tổng hợp xấp xỉ với 300 đỉnh nguồn lấy mẫu; mạng thuốc – thuốc tính chính xác. 1% nút có betweenness cao nhất chiếm 41% tổng betweenness ở mạng PPI và 14% ở mạng thuốc – thuốc. Tương quan Spearman giữa bậc và betweenness: PPI 0.866, thuốc – thuốc 0.964.

10 protein bậc cao nhất trong mạng PPI (mã Entrez):

| Protein | Bậc | Degree centrality | Betweenness | Closeness | Số thuốc nhắm vào |
|---|---|---|---|---|---|
| 351 | 2519 | 0.132 | 0.05715 | 0.4982 | 1 |
| 1994 | 1986 | 0.104 | 0.03085 | 0.4857 | 0 |
| 4914 | 1911 | 0.1001 | 0.01638 | 0.4877 | 0 |
| 7157 | 1771 | 0.0928 | 0.016 | 0.4922 | 1 |
| 728378 | 1556 | 0.0815 | 0.01148 | 0.4583 | 2 |
| 3320 | 1494 | 0.0783 | 0.01115 | 0.4836 | 0 |
| 653269 | 1479 | 0.0775 | 0.0086 | 0.4507 | 2 |
| 445582 | 1474 | 0.0772 | 0.00873 | 0.4514 | 2 |
| 8452 | 1471 | 0.0771 | 0.01274 | 0.4769 | 0 |
| 653781 | 1453 | 0.0761 | 0.00817 | 0.4494 | 2 |

10 thuốc bậc cao nhất trong mạng thuốc – thuốc (mã STITCH):

| Thuốc | Số thuốc tương tác | Tổng số loại tác dụng phụ | Degree centrality | Betweenness | Closeness | Số đích |
|---|---|---|---|---|---|---|
| CID000004594 | 599 | 76,432 | 0.9301 | 0.02266 | 0.9347 | 1 |
| CID000001983 | 578 | 65,225 | 0.8975 | 0.01895 | 0.907 | 16 |
| CID000000853 | 576 | 67,442 | 0.8944 | 0.02285 | 0.9045 | 0 |
| CID000003883 | 552 | 67,530 | 0.8571 | 0.0112 | 0.875 | 3 |
| CID000005039 | 549 | 63,639 | 0.8525 | 0.01274 | 0.8714 | 1 |
| CID000003958 | 544 | 69,349 | 0.8447 | 0.01 | 0.8656 | 0 |
| CID000004679 | 537 | 62,773 | 0.8339 | 0.00879 | 0.8575 | 2 |
| CID000005732 | 537 | 68,478 | 0.8339 | 0.01007 | 0.8575 | 19 |
| CID000054454 | 537 | 52,898 | 0.8339 | 0.00953 | 0.8575 | 4 |
| CID000002771 | 536 | 65,444 | 0.8323 | 0.01223 | 0.8564 | 184 |

10 nút có betweenness cao nhất trong mạng tổng hợp ba lớp (nút nối các lớp):

| Nút | Loại | Bậc | Betweenness | Bậc PPI | Bậc thuốc – thuốc | Bậc thuốc – đích |
|---|---|---|---|---|---|---|
| drug:CID000000271 | drug | 3068 | 0.08877 | 0 | 228 | 2840 |
| protein:351 | protein | 2520 | 0.05188 | 2519 | 0 | 1 |
| protein:1994 | protein | 1986 | 0.02545 | 1986 | 0 | 0 |
| protein:7157 | protein | 1772 | 0.02361 | 1771 | 0 | 1 |
| protein:2885 | protein | 1220 | 0.01341 | 1220 | 0 | 0 |
| protein:7316 | protein | 1294 | 0.01327 | 1294 | 0 | 0 |
| protein:1956 | protein | 1270 | 0.01327 | 1270 | 0 | 0 |
| protein:4914 | protein | 1911 | 0.01175 | 1911 | 0 | 0 |
| protein:5566 | protein | 1227 | 0.01151 | 1226 | 0 | 1 |
| protein:7514 | protein | 1369 | 0.01001 | 1369 | 0 | 0 |

## Đồ thị con minh hoạ

6 thuốc có nhiều protein đích nhất, 7 protein đích (mỗi thuốc lấy tối đa 2 đích có bậc PPI cao nhất); 11 cạnh thuốc – thuốc thuộc 5 loại tác dụng phụ phổ biến nhất và 9 cạnh PPI giữa các protein này.
