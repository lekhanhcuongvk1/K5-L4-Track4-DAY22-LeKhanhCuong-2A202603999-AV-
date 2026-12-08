# Báo cáo Day 22 · Nhánh AV · Lê Khánh Cường · 2A202603999

Môi trường: Python 3.11.4, NumPy 2.1.3, SciPy 1.13.1, pytest 8.4.2; Windows x64, CPU AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD. Chạy trên CPU, dữ liệu ONCE tổng hợp đi kèm lab, không sử dụng dữ liệu thật. Các phép đo thời gian phụ thuộc máy và tải hệ thống.

Các lệnh thực nghiệm được chạy trong `src/av/`: `python -m pytest -q`, `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability` và `python verify.py --rerun`. Các bảng dưới đây sử dụng số liệu từ `results.json` và các CSV của lượt chạy, trình bày đến 6 chữ số thập phân.

## 1. Giai đoạn gây nhiều lỗi nhất

Nguồn: `results.json["failures"]`, tổng trên seed 0–4, cấu hình mặc định, mỗi seed 6 khung.

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
| --- | --- | --- | --- | --- | --- | --- |
| easy | 0 | 2 | 0 | 40 | 105 | 2710 |
| hard | 0 | 4 | 20 | 125 | 215 | 4351 |

Ở cả hai mức, FN tập trung nhiều nhất ở `box_or_merge`, còn FP chủ yếu đến từ `clutter`. Số FN do hộp sai hoặc gộp cụm tăng từ 40 ở easy lên 125 ở hard, cho thấy việc tạo hộp gặp khó hơn khi cảnh phức tạp.

Recall chỉ đo phần nhãn được tìm thấy, còn precision bị giảm bởi nhiều hộp trên cột, tường và cây không thuộc nhãn mục tiêu. Gom cụm hình học và lọc kích thước chưa nhận biết ngữ nghĩa ô tô. Một vật bị tách thành nhiều hộp tạo FP near_object; vật gộp hoặc tâm hộp lệch tạo FN box_or_merge. Vì vậy recall cao không đồng nghĩa pipeline ít báo nhầm.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Nguồn: `sweep.mean_over_seeds`, trung bình seed 0–4; bảng phục vụ phân tích độ nhạy, không dùng để chọn cấu hình Q6. Sweep đủ 180 dòng = 2 mức × 5 seed × 3 ngưỡng mặt đường × (3 grid + 3 DBSCAN).

| Mức | Cụm | Khoảng cách m | Ground m | P | R | mean IoU |
| --- | --- | --- | --- | --- | --- | --- |
| easy | grid | 0.200000 | 0.150000 | 0.046224 | 0.874750 | 0.413000 |
| easy | grid | 0.300000 | 0.080000 | 0.069275 | 0.830319 | 0.628443 |
| easy | grid | 0.300000 | 0.150000 | 0.069116 | 0.830319 | 0.628134 |
| easy | grid | 0.300000 | 0.300000 | 0.069329 | 0.830319 | 0.626957 |
| easy | grid | 0.500000 | 0.150000 | 0.085031 | 0.760448 | 0.825332 |

Trong lát cắt easy/grid này, khoảng cách gom cụm quan trọng hơn: recall thay đổi 0,114302 và precision thay đổi 0,038807, trong khi thay ground_dist giữ recall không đổi và chỉ làm precision thay đổi 0,000213. Kết luận chỉ áp dụng trong phạm vi lưới đang xét. Khoảng cách cụm nhỏ làm tách vật thành mảnh, có thể rơi dưới min_cluster hoặc bị lọc kích thước; khoảng cách lớn nối vật với nhau hoặc với clutter. Ngưỡng mặt đường tác động đến tập inlier và mặt phẳng khớp lại; lọc điểm vật thể còn dùng h_min = 0,25 m, nên không nên coi ground_dist chính là ngưỡng lọc độ cao. Với w = 0,22 và p = 0,99, N = log(1−p)/log(1−w³) ≈ 430,18, cần làm tròn lên 431 vòng theo mô hình xác suất; bài giữ mặc định 300 vòng theo quy định lab.

## 3. Grid và DBSCAN

Tôi so sánh hai thuật toán ở mức easy, ground_dist = 0,15 m, seed 0–4. Grid cell = 0,3 m và DBSCAN eps = 0,5 m là hai cấu hình mặc định. Thời gian trong bảng lấy từ sweep, khi mặt phẳng đã được tính trước; độ trễ toàn pipeline được trình bày riêng ở Q8.

| Thuật toán | Khoảng cách m | P | R | mean IoU | ms/frame |
| --- | --- | --- | --- | --- | --- |
| dbscan | 0.500000 | 0.075121 | 0.822871 | 0.673657 | 297.810000 |
| grid | 0.300000 | 0.069116 | 0.830319 | 0.628134 | 245.350000 |

Ở hai cấu hình này, DBSCAN tăng precision 0,006005 và mean IoU 0,045523, nhưng recall giảm 0,007448; thời gian sweep tăng khoảng 52,46 ms/frame. Grid phù hợp hơn nếu ưu tiên tốc độ, còn DBSCAN cho hộp khớp nhãn tốt hơn trong phép so này.

Grid nối các ô kề nhau, nhạy vị trí biên ô và có thể nối chuỗi clutter. DBSCAN đòi mật độ core, nhận border và loại noise nên có cơ chế khác grid; eps không tương đương kích thước ô. Chi phí tìm láng giềng và mở rộng cụm phụ thuộc mật độ. Chọn thuật toán phải xét đồng thời P/R, IoU và thời gian đo thực tế, không mặc định DBSCAN luôn tốt hơn.

## 4. L-shape và hộp thẳng trục (AABB)

Nguồn `results.json["boxes"]`, seed 0–4, cùng nguồn cụm; mean IoU trên các cặp ghép thành công. Hai phương pháp có thể qua lọc kích thước khác nhau, vì vậy tập TP không nhất thiết giống hệt nhau.

| Mức | mean IoU L-shape | mean IoU AABB | TP L-shape | TP AABB |
| --- | --- | --- | --- | --- |
| easy | 0.629511 | 0.607528 | 210 | 210 |
| hard | 0.483848 | 0.483875 | 361 | 362 |

Easy có lợi từ L-shape (mean IoU tăng 0,021983). Hard gần như không cải thiện: L-shape thấp hơn AABB 0,000027, nên không thể kết luận hộp xoay luôn tốt hơn.

L-shape quét góc và tối đa tổng nghịch đảo khoảng cách đến cạnh gần nhất; chiều dài lấy theo cạnh dài hơn, yaw chuẩn hóa. Hộp xoay giúp với xe nghiêng so với trục, nơi AABB chứa nhiều diện tích rỗng. L-shape không khôi phục được xe bị mất phần lớn điểm, che khuất chỉ còn một cạnh, hoặc cụm gộp nhiều vật; góc fit có thể không ổn định. Vật gần thẳng trục thường ít hưởng lợi.

## 5. Lỗi cảm biến

Nguồn `results.json["faults"]`, easy, seed 0–4. Mọi điều kiện giữ cùng tập nhãn nhìn thấy trên đám mây sạch để không loại nhãn khó khi mất điểm.

| Lỗi | Mức | P | Recall | Giảm recall |
| --- | --- | --- | --- | --- |
| none | 0.000000 | 0.069421 | 0.833333 | 0.000000 |
| noise | 0.050000 | 0.066029 | 0.821429 | 0.011904 |
| noise | 0.100000 | 0.065133 | 0.797619 | 0.035714 |
| noise | 0.200000 | 0.054666 | 0.623016 | 0.210317 |
| dropout | 0.250000 | 0.064546 | 0.829365 | 0.003968 |
| dropout | 0.500000 | 0.057496 | 0.738095 | 0.095238 |
| dropout | 0.750000 | 0.061743 | 0.424603 | 0.408730 |
| sector | 90.000000 | 0.068641 | 0.607143 | 0.226190 |

Recall giảm mạnh nhất ở dropout mức 0.75: giảm 0.408730. Mất nhiều điểm làm cụm không còn đủ mật độ, không qua min_cluster, hộp thiếu cạnh hoặc sai kích thước. Nhiễu làm biến dạng mặt đường/cụm/hộp; mất cung làm biến mất vật ở một vùng có hướng, khác với dropout ngẫu nhiên toàn cảnh.

Q5b — Bonus C. Chọn ngưỡng chỉ trên seed 0–2; báo tỷ lệ trên seed 3–4. Tín hiệu thiếu/None được bỏ qua; bất kỳ tín hiệu dưới ngưỡng unreliable trả UNRELIABLE, nếu không thì xét DEGRADED, còn lại NORMAL. So sánh dùng dấu <, bằng ngưỡng không kích hoạt mức đó.

| Tín hiệu | Ngưỡng degraded | Ngưỡng unreliable |
| --- | --- | --- |
| point_retention | 0.751466 | 0.600000 |
| ground_inlier_ratio | 0.282477 | 0.231091 |
| fusion_match_rate | 0.558000 | 0.558000 |

Điểm danh định = 19480.0; tuning k = 0.6, score = 0.587963. degraded lấy 0,9 × phân vị 2% tín hiệu sạch dev; unreliable = min(k × trung vị sạch dev, degraded). k tối ưu tỷ lệ UNRELIABLE trung bình trên lỗi nặng trừ 2 lần tỷ lệ trên nhóm sạch/lỗi nhẹ.

| Điều kiện | Mức | Tỷ lệ gắn cờ held-out | Tỷ lệ UNRELIABLE | Số khung |
| --- | --- | --- | --- | --- |
| none | 0.000000 | 0.166667 | 0.166667 | 12 |
| noise | 0.050000 | 0.166667 | 0.166667 | 12 |
| noise | 0.100000 | 0.416667 | 0.166667 | 12 |
| noise | 0.200000 | 1.000000 | 1.000000 | 12 |
| dropout | 0.250000 | 0.500000 | 0.166667 | 12 |
| dropout | 0.500000 | 1.000000 | 1.000000 | 12 |
| dropout | 0.750000 | 1.000000 | 1.000000 | 12 |
| sector | 90.000000 | 0.583333 | 0.333333 | 12 |
| extrinsic 0.1 m / 2 deg | 0.100000 | 0.583333 | 0.583333 | 12 |
| extrinsic 0.2 m / 5 deg | 0.200000 | 0.916667 | 0.916667 | 12 |

Báo động giả trên sạch easy held-out = 0.166667; sạch hard held-out = 0.250000. Gắn cờ gồm DEGRADED hoặc UNRELIABLE; tỷ lệ này không phải recall phát hiện ô tô. Hard sạch khác phân bố mật độ có thể báo động giả. Lệch ngoại tham số không thay đổi điểm LiDAR, nên chỉ tín hiệu khớp camera có thể phản ứng. Đây là giám sát heuristic, không chứng nhận an toàn.

## 6. Đề xuất cấu hình và rủi ro còn lại

Tiêu chí: dùng `run_all.py select`, tối đa F1 tính từ P và R trung bình trên seed 0–2; hòa F1 ưu tiên recall dev. Seed 3–4 chỉ đánh giá sau khi chọn. Không dùng best_recall tổng seed 0–4 để chọn. Với mỗi cấu hình, P/R/mean IoU cuối là trung bình hai dòng held-out, F1 = 2PR/(P+R).

| Mức | Cụm | Khoảng cách m | Ground m | F1 dev | P held | R held | F1 held | mean IoU held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| easy | dbscan | 0.800000 | 0.150000 | 0.149878 | 0.094060 | 0.815422 | 0.168664 | 0.821965 |
| hard | grid | 0.500000 | 0.300000 | 0.146863 | 0.071250 | 0.500000 | 0.124726 | 0.681258 |

Đề xuất các cấu hình trong bảng cho đúng từng mức mô phỏng, vì chúng tối ưu tiêu chí đã định trên dev. F1 cân bằng P/R nhưng không thể hiện đầy đủ chi phí bỏ sót của xe thật. Pipeline chưa có nhận dạng ngữ nghĩa, tracking và mô hình mặt đường phi phẳng; mật độ xa/che khuất, dốc và sai calibration có thể làm mất vật hoặc tăng báo nhầm. Chưa kiểm chứng trên dữ liệu thật nên chưa có cơ sở triển khai lên xe.

## 7. Lệch ngoại tham số camera

- Kết quả tính tay (m): 1.047623; độ lệch ngang = 30 × tan(2 × π/180) ≈ 1,047623 m. Đây là độ lệch hình học ngang tại 30 m, không phải pixel hay recall.

- Số đo thực nghiệm: (0.1 m, 2°): pixel trung vị 39.865080 px, mean IoU 2D 0.439167, recall fusion FOV 0.528455, precision fusion FOV 0.783133; (0.2 m, 5°): pixel trung vị 97.084782 px, mean IoU 2D 0.165041, recall fusion FOV 0.268293, precision fusion FOV 0.417722.

Nguồn `results/extrinsic.csv`, easy, seed 0–4. Tính tay cho thấy yaw 2° gây lệch ngang khoảng 1,05 m ở 30 m, lớn hơn tịnh tiến 0,1–0,2 m. Gần trục quang học, lệch pixel do quay xấp xỉ fx·tan(yaw): fx = 1000 cho khoảng 34,92 px ở 2°, trong khi tịnh tiến cho fx·dt/Z (khoảng 3,33–6,67 px tại Z = 30 m). CSV còn chịu méo thấu kính, vị trí và độ sâu các góc hộp, nên không phải phép đo trực tiếp 1,047623 m; đối chiếu ở xu hướng pixel/IoU và chất lượng fusion. Quay làm hộp chiếu trượt khỏi hộp camera và không đạt ngưỡng IoU 0,3. Lệch pixel do yaw gần độc lập khoảng cách trên trục quang, nhưng lệch ngang tính bằng mét tăng theo khoảng cách.

## 8. Hợp nhất camera và LiDAR

Nguồn `results/fusion.csv`, scope = fov, seed 0–4, cấu hình mặc định; không nhầm với số held-out Q6 hoặc scope all.

| Mức | P trước | P sau | R trước | R sau |
| --- | --- | --- | --- | --- |
| easy | 0.087175 | 0.923077 | 0.845528 | 0.780488 |
| hard | 0.096311 | 0.916667 | 0.743083 | 0.608696 |

Fusion ghép tham lam một-một hộp camera với hộp LiDAR chiếu lên ảnh khi IoU ≥ 0,3. Hộp LiDAR trong FOV không được xác nhận bị bỏ; hộp ngoài FOV được giữ. Loại clutter tăng precision, nhưng camera bỏ sót hoặc chiếu lệch gây mất TP và giảm recall. Camera mô phỏng lấy hộp từ nhãn thật, thêm nhiễu pixel và bỏ sót 10%, không tạo FP camera: mức cải thiện precision lạc quan hơn camera thật. Hai cảm biến có thể cùng sai và không bảo đảm an toàn.

Độ trễ toàn pipeline từ `results.json["latency"]`, mỗi hàng 30 khung, seed 0–4, cấu hình mặc định; gồm tách mặt đường, gom cụm và fit hộp, chưa cộng bước fusion. Các phép đo cùng máy; p95 phản ánh đuôi chậm, không phải giới hạn thời gian xấu nhất.

| Mức | Thuật toán | p50 ms | p95 ms | Trung bình ms |
| --- | --- | --- | --- | --- |
| easy | grid | 337.430000 | 447.770000 | 346.160000 |
| easy | dbscan | 387.390000 | 466.000000 | 381.950000 |
| hard | grid | 502.690000 | 586.640000 | 502.840000 |
| hard | dbscan | 578.110000 | 629.790000 | 565.360000 |

Grid nhanh hơn DBSCAN ở cả easy và hard trong lượt chạy này. Ngay p50 tốt nhất 337,43 ms cũng vượt ngân sách 100 ms cho 10 Hz; bản triển khai hiện tại chưa đạt thời gian thực 10 Hz trên máy đo. Cần tối ưu và đo lại trước khi đặt yêu cầu vận hành.

Riêng bước tạo hộp camera và fusion: trung bình 13.948 ms, p95 21.836 ms. Các thời gian không dùng để kiểm tra tất định giữa các máy.

## Bonus C

Chọn Bonus C. Mã tại `lidarlab/reliability.py`; kết quả tại `results/reliability.csv` và `results.json["reliability"]`; phương pháp chọn ngưỡng, tỷ lệ theo lỗi và báo động giả được trình bày ở Q5b. Không sử dụng dữ liệu VinFast/ONCE thật.

## Ghi nhận hỗ trợ

Trong bài lab này, tôi sử dụng Codex hỗ trợ đọc yêu cầu, lập kế hoạch, viết mã cho TODO 1–8 và Bonus C, chạy kiểm thử và thí nghiệm, tổng hợp số liệu, cũng như biên tập báo cáo.
