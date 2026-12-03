# Báo cáo Day 18

Mã số: 03262
Link fork GitHub: https://github.com/o1676733391/K5-L2L3-Lab-Day18-PhamVanNgocVinh-03262-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

Kết quả từ lệnh `python scripts/lab.py labels` sau khi rà lại hai tệp nhãn:
- Tập `test_real` (24 ảnh, `results/test_labels.xml`): 93 `car`, 22 `person` — so với nhãn gán sẵn: **giữ nguyên 115, chỉnh 0, thêm 0, xóa 28**.
- Tập `real_train` (30 ảnh, `results/train_labels.xml`): 122 `car`, 3 `person` — so với nhãn gán sẵn: **giữ nguyên 125, chỉnh 0, thêm 0, xóa 52**.

Hai lỗi phổ biến nhất của nhãn gán sẵn YOLO26x là: (1) nhận nhầm phần nắp capo và bóng phản chiếu trên kính lái của chính xe gắn camera ở sát mép dưới khung hình thành `car` (xuất hiện dày đặc ở `r045.jpg`, `r047.jpg`, `r054.jpg`, `r061.jpg`, `r019.jpg`, `r030.jpg` — đã xóa 28 box ở tập train và 2 box ở tập test); (2) gán nhiều vật thể quá xa, kích thước nhỏ hơn ngưỡng 12×12 pixel (như ở `r011.jpg`, `r019.jpg`, `r057.jpg`, `r059.jpg`). Một trường hợp khó quyết định là các xe đỗ rất xa hoặc người đứng trong bóng râm sát mép ảnh ở `r014.jpg` và `r028.jpg`, nơi chiều rộng box chỉ khoảng 10–11 px; áp dụng nhất quán quy tắc loại bỏ vật nhỏ dưới 12×12 px để tránh nhiễu khi huấn luyện và đánh giá.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 39.4 | 65.4 | 13.3 | 78.4 |
| synth_only | 40.8 | 51.1 | 30.5 | 99.8 |

`synth_only` đạt gần như tuyệt đối trên ảnh mô phỏng (99.8 AP50) nhưng tụt mạnh xuống 40.8 AP50 trên ảnh thật, tạo ra domain gap lên tới **59.0 điểm AP50**. Khi kiểm tra `results/synth_only_misses.jpg`, mô hình bỏ sót hàng loạt ô tô đỗ san sát bị che khuất một phần và người đi bộ ở xa trong `r028.jpg` và `r020.jpg`, đồng thời chỉ bắt được một phần thân người đang sang đường ở `r024.jpg`. Nguyên nhân chính là sự khác biệt rõ rệt về phân bố hình ảnh: ảnh thật có dải tương phản mạnh (ngược sáng, bóng cây đổ đậm, xe thật nhiều kiểu dáng/bị che khuất nối tiếp nhau), trong khi ảnh CARLA có bề mặt sạch, ánh sáng đồng đều và ít chi tiết nền phức tạp hơn. Ngược lại, `real_only` chỉ đạt 13.3 AP50 cho lớp `person` vì tập `real_train` chỉ có 3 nhãn `person`.

## 3. Quá trình thử nghiệm

1. **`thu1` (`30+200+0`, không augmentation):**
   - *Giả thuyết:* Trộn 30 ảnh thật với 200 ảnh mô phỏng ngẫu nhiên sẽ bổ sung mạnh số lượng mẫu `person` và kéo AP50 ảnh thật tăng so với `real_only`.
   - *Kết quả:* AP50 thật tăng vọt từ 39.4 lên **56.8** (`car`: 73.0, `person`: 40.6).
   - *Quyết định:* Giữ chiến lược trộn hai nguồn ảnh, thử giảm lượng synthetic và lọc theo miền ảnh thật ban ngày.
2. **`thu2` (`60+100+0`, `real=2`, `synth`: 100 ảnh lọc `night=0, min_person=1`):**
   - *Giả thuyết:* Giảm synthetic từ 200 xuống 100 ảnh ban ngày có ít nhất 1 người và lặp ảnh thật 2 lần sẽ khớp phân bố ban ngày của `test_real` hơn.
   - *Kết quả:* AP50 thật đạt **52.8** (`car`: 72.2, `person`: 33.4) — vẫn hơn `real_only` +13.4 điểm nhưng thấp hơn `thu1` 4.0 điểm do giảm đa dạng tổng số ảnh synthetic.
   - *Quyết định:* Giữ tỷ lệ `60+100` làm nền sạch để đo riêng tác động của augmentation đơn giản ở lượt tiếp theo.
3. **`thu3` (`60+100+0` + augmentation đơn giản `fliplr=0.5, hsv_v=0.3, scale=0.3`):**
   - *Giả thuyết:* Bật lật ngang, biến thiên độ sáng và tỉ lệ sẽ giúp mô hình khái quát hóa tốt hơn với bóng râm và khoảng cách vật thể trên ảnh thật.
   - *Kết quả:* AP50 thật tăng mạnh từ 52.8 lên **61.6** (+8.8 điểm so với `thu2`), riêng `person` tăng từ 33.4 lên **53.2**. Kiểm tra `results/thu3_batch.jpg` cho thấy ảnh sau lật ngang và đổi sáng vẫn giữ rõ vật thể và box sát khung.
   - *Quyết định:* Giữ bộ augmentation đơn giản này và bổ sung augmentation nâng cao ở `thu4`.
4. **`thu4` (`60+100+30` + augmentation nâng cao `mosaic=0.5` và offline `copies=1, apply_to="real", paste_person=2, paste_car=1`):**
   - *Giả thuyết:* Dán thêm người và xe cắt từ simulator lên bản sao ảnh thật kết hợp `mosaic=0.5` sẽ trực tiếp giải quyết tình trạng thiếu `person` trên nền ảnh thật và thu hẹp domain gap.
   - *Kết quả:* AP50 thật đạt cao nhất **68.8** (`car`: 73.4, `person`: **64.1**, Recall 65.2, Precision 80.6). Kiểm tra `results/thu4_augmented.jpg` (cặp ảnh `r045.jpg`, `r065.jpg`) và `results/thu4_batch.jpg` cho thấy các `person` và `car` dán thêm có kích thước hợp lý trên mặt đường/vỉa hè và box bao sát phần nhìn thấy, không che lấp các vật thể gốc quan trọng.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.8 | 51.1 | 30.5 | 35.7 | 91.1 | 99.8 |
| real_only | 30+0+0 | 400 | 480 | 10 | 39.4 | 65.4 | 13.3 | 52.2 | 71.4 | 78.4 |
| thu4 | 60+100+30 | 400 | 480 | 10 | 68.8 | 73.4 | 64.1 | 65.2 | 80.6 | 99.8 |
| thu3 | 60+100+0 | 400 | 480 | 10 | 61.6 | 70.1 | 53.2 | 59.1 | 80.0 | 99.3 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 56.8 | 73.0 | 40.6 | 60.9 | 79.5 | 99.4 |
| thu2 | 60+100+0 | 400 | 480 | 10 | 52.8 | 72.2 | 33.4 | 59.1 | 77.3 | 95.5 |

Cấu hình đã chọn là **`thu4`**, đạt **68.8 AP50** trên 24 ảnh thật, tăng **+29.4 điểm AP50** so với baseline `real_only` (39.4) và vượt xa `synth_only` (40.8). Mức cải thiện lớn nhất đến từ lớp `person` (tăng từ 13.3 lên 64.1 AP50) nhờ kết hợp lọc ảnh synthetic ban ngày có người, augmentation đơn giản (`fliplr`, `hsv_v`, `scale`), `mosaic` và dán vật thể offline lên nền ảnh thật. Tuy nhiên, bằng chứng này có giới hạn quan trọng: toàn bộ 6 lượt đều được so sánh và chọn lọc trên cùng một tập `test_real` chỉ gồm 24 ảnh (93 `car`, 22 `person`) ở điều kiện ban ngày, nên kết quả có nguy cơ bị overfit nhẹ vào tập đánh giá nhỏ này và chưa phản ánh đầy đủ hiệu năng ở điều kiện ban đêm hoặc mưa lớn ngoài thực tế.
