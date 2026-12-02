# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603295
Link fork GitHub: https://github.com/hungnv0903/K5-L2L3-Lab-Day18-NguyenVanHung-2A202603295-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Khi chạy `python scripts/lab.py labels` trên hai tập ảnh thật đã rà, kết quả thống kê như sau:
- Tập `test_real` (24 ảnh): 106 `car`, 31 `person`; so với nhãn gán sẵn giữ nguyên 135, chỉnh 0, thêm 2, xóa 8.
- Tập `real_train` (30 ảnh): 144 `car`, 13 `person`; so với nhãn gán sẵn giữ nguyên 146, chỉnh 0, thêm 11, xóa 31.

Lỗi phổ biến của nhãn YOLO26x gán sẵn gồm: gán nhầm nắp ca-pô của xe gắn camera ở cạnh dưới ảnh thành `car` (như ở `r019.jpg` và `r030.jpg`), gán nhầm người đang đi xe đạp thành `person` (`r031.jpg`), và bỏ sót một số xe ở xa hoặc trong vùng tối (`r034.jpg`, `r079.jpg`). Trường hợp khó quyết định là cụm xe đỗ nối đuôi hoặc bị che khuất phần lớn ở phía xa gần ngưỡng kích thước tối thiểu 12×12 pixel (như hàng xe xa trong `r032.jpg` và `r079.jpg`), rất khó phân tách ranh giới từng xe để quyết định giữ hay bỏ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 56.2 | 64.4 | 48.1 | 81.5 |
| synth_only | 33.0 | 40.0 | 26.0 | 95.5 |

`synth_only` đạt 95.5 AP50 trên ảnh mô phỏng nhưng chỉ đạt 33.0 AP50 trên ảnh thật, tạo ra domain gap tới 62.5 điểm (95.5 − 33.0). Dù Precision của `synth_only` vẫn cao (81.0%), Recall tụt mạnh xuống 24.8% (so với 56.9% của `real_only`), đặc biệt `person` chỉ đạt 26.0. Quan sát `results/synth_only_misses.jpg` cho thấy ở `r028.jpg` và `r015.jpg`, mô hình bỏ sót hàng loạt xe đỗ ven đường và người đi bộ (khung đỏ). Nguyên nhân do khác biệt lớn giữa hai miền: tập `synth` từ CARLA chứa 50% ảnh đêm và 50% ảnh mưa với phản chiếu mặt đường và kết cấu người/xe đồ họa, khác hẳn ánh sáng ban ngày, bóng cây và góc camera hành trình ngoài đời thật trong `test_real`.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Quá trình thử nghiệm gồm 9 lượt theo nguyên tắc thay đổi từng yếu tố và kiểm tra trực quan qua `*_batch.jpg`, `*_augmented.jpg` và `*_misses.jpg`:

1. **Thử nghiệm lượng và cách lọc synthetic (`thu2`, `thu1`, `thu3`):**
   - `thu2` (`30` thật + `100` synth ngẫu nhiên): Giả thuyết thêm 100 ảnh synth giúp tăng AP50 thật. Kết quả `car` tăng lên 68.9 nhưng `person` giảm từ 48.1 xuống 41.2, AP50 thật còn 55.1 do 100 ảnh synth (lẫn đêm/mưa) chiếm 77% làm loãng đặc trưng `person` thật.
   - `thu1` (`30` thật + `200` synth ngẫu nhiên): Giả thuyết tăng lên 200 ảnh synth sẽ bổ sung thêm nhiều mẫu `person` đa dạng (tập `real_train` chỉ có 13 box `person`). Kết quả AP50 thật tăng lên 61.1 (`car` 71.5, `person` 50.7, Precision 85.1%).
   - `thu3` (`real=3` [90 lượt ảnh thật] + `100` ảnh synth lọc điều kiện ban ngày trời quang `night=0, rain=0, fog=0`): Giả thuyết loại bỏ ảnh đêm/mưa và cân bằng tỉ lệ ảnh thật giúp giảm lệch miền. Kết quả đạt 57.9 (cao hơn `thu2` 2.8 điểm nhưng thấp hơn `thu1`), cho thấy 200 ảnh synth đa dạng điều kiện ánh sáng vẫn hữu ích hơn cho độ tổng quát. Tôi chọn `thu1` làm nền tiếp theo.

2. **Augmentation đơn giản và nâng cao (`thu4`, `thu5`, `thu6`):**
   - `thu4` (từ `thu1`, chỉ bật augmentation đơn giản: `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`): Giả thuyết biến đổi màu sắc, lật ngang và thu phóng giúp mô hình chống chịu bóng râm và cỡ vật thể. AP50 thật tăng lên 63.7 (`person` lên 57.0, Recall lên 59.1%).
   - `thu5` (từ `thu4`, bật thêm augmentation nâng cao online `mosaic=1.0`, `mixup=0.15`): Giả thuyết ghép trộn ảnh tăng mật độ vật thể. Kết quả đạt 63.1 (giảm 0.6 điểm so với `thu4`) vì thu nhỏ 4 ảnh và hòa trộn mờ ở mức 400 bước khiến vật thể nhỏ khó nhận diện hơn.
   - `thu6` (từ `thu4`, dùng augmentation nâng cao offline với `copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=2`, `paste_person=2`, `iterations=800`): Kết quả giảm xuống 58.8. Soi `results/thu6_augmented.jpg` thấy rõ hai vấn đề: FDA ghép phổ sáng ban ngày của `real_train` lên ảnh đêm ướt trong `synth` gây lóa trắng mặt đường, còn `paste_car` dán xe chồng lên thân xe buýt (xe buýt không có box nhãn nên không bị tránh khi dán); đồng thời 200 bản sao khiến tỉ lệ ảnh thật bị pha loãng còn khoảng 7%. Tôi loại bỏ nhánh offline này và quay lại nền `thu4`.

3. **Độ phân giải, freeze backbone và cân bằng số bước (`thu7`, `thu8`, `thu9`):**
   - `thu7` (từ `thu4`, tăng `imgsz=640`, `iterations=800`): Giả thuyết độ phân giải 640 giữ chi tiết vật ở xa tốt hơn. Kết quả AP50 nhảy vọt lên 69.6 (`car` 76.4, `person` 62.8), Recall tăng từ 59.1% lên 70.1%.
   - `thu8` (từ `thu7`, đặt `freeze=0` để train toàn bộ backbone): Kết quả tụt về 61.0 (`person` rớt xuống 46.2), chứng tỏ khi chỉ có 30 ảnh thật, mở khóa backbone làm mô hình quên đặc trưng pretrain và quá khớp sang ảnh synth (`AP50 synth` đạt 100.0). Tôi giữ lại `freeze=10`.
   - `thu9` (từ `thu7`, tăng lặp ảnh thật lên `real=2` [60 thật + 200 synth] và `iterations=1200`): Giả thuyết tăng tỉ lệ ảnh thật và số bước giúp mô hình hội tụ sâu hơn cho miền thật. Kết quả đạt 72.5 AP50 thật (`car` 75.0, `person` 70.0, Precision 82.5%). Kiểm tra `results/thu9_batch.jpg` cho thấy các box vẫn bám sát xe và người sau khi lật/thu phóng; đối chiếu `results/thu9_misses.jpg` trên `r015.jpg` và `r020.jpg` thấy các xe gần và trung bình đã được phát hiện đầy đủ (khung xanh), chỉ còn sót một số xe quá nhỏ ở xa hoặc bị che khuất nặng trong `r028.jpg`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 56.2 | 64.4 | 48.1 | 56.9 | 78.8 | 81.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.0 | 40.0 | 26.0 | 24.8 | 81.0 | 95.5 |
| thu9 | 60+200+0 | 1200 | 640 | 10 | 72.5 | 75.0 | 70.0 | 68.6 | 82.5 | 100.0 |
| thu7 | 30+200+0 | 800 | 640 | 10 | 69.6 | 76.4 | 62.8 | 70.1 | 78.0 | 97.8 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 63.7 | 70.4 | 57.0 | 59.1 | 75.0 | 100.0 |
| thu5 | 30+200+0 | 400 | 480 | 10 | 63.1 | 69.6 | 56.7 | 56.2 | 76.2 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 61.1 | 71.5 | 50.7 | 54.0 | 85.1 | 99.8 |
| thu8 | 30+200+0 | 800 | 640 | 0 | 61.0 | 75.8 | 46.2 | 62.0 | 79.4 | 100.0 |
| thu6 | 30+200+200 | 800 | 480 | 10 | 58.8 | 68.1 | 49.6 | 59.9 | 75.9 | 100.0 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 57.9 | 67.1 | 48.8 | 55.5 | 76.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.1 | 68.9 | 41.2 | 54.0 | 81.3 | 100.0 |

Cấu hình được chọn cuối cùng là **`thu9`** (`real: 2`, `synth.count: 200`, augmentation đơn giản `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`, `iterations: 1200`, `imgsz: 640`, `freeze: 10`). Cấu hình này đạt **72.5 AP50 thật**, tăng **+16.3 điểm AP50** so với baseline `real_only` (56.2), trong đó `car` tăng 10.6 điểm (75.0 vs 64.4) và `person` tăng 21.9 điểm (70.0 vs 48.1).

**Giới hạn của bằng chứng:** Toàn bộ 9 lượt thử nghiệm đều được so sánh và chọn lọc lặp đi lặp lại trên cùng một tập **24 ảnh `test_real`** (chỉ gồm 106 nhãn `car` và 31 nhãn `person`). Việc chọn siêu tham số dựa trên một tập nhỏ cố định dễ dẫn đến quá khớp (overfitting) ngầm vào chính 24 ảnh này và còn chịu dao động ngẫu nhiên theo `seed` chọn ảnh synthetic; do đó mức tăng +16.3 AP50 trên `test_real` chưa đảm bảo giữ nguyên biên độ khi đánh giá trên tập chấm riêng của Coach.
