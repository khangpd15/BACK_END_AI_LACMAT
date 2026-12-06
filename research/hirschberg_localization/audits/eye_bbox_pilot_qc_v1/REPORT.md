# QC bbox pilot Hirschberg

Đã review 16 mắt trên 13 ảnh: 14 half-crop OK, 2 cần chỉnh, 0 chưa chắc. Đây là đánh giá crop hiện tại; khung đề xuất lưu riêng.

BBox đề xuất ngoài ảnh/sai mắt: 0. Mắt có GT visible ngoài bbox: 0. Cờ mép crop/iris cần kiểm tra: 0 mắt.

## Tín hiệu trên đầu vào 192 — diagnostic hình học

| Metric | Count | Mean | Median |
|---|---|---|---|
| proposed_area_over_old | 16 | 0.2124 | 0.2205 |
| linear_scale_gain | 16 | 2.2186 | 2.1545 |
| old_separation_heat_px | 16 | 11.2767 | 10.7451 |
| new_separation_heat_px | 16 | 25.6790 | 22.7248 |
| new_min_gt_margin_heat_px | 16 | 33.9303 | 32.7314 |
| old_iris_diameter_heat_px | 8 | 28.2850 | 24.7810 |
| new_iris_diameter_heat_px | 8 | 65.6385 | 61.0237 |

Tăng scale không phải tăng accuracy. Không chạy CNN trên crop mới rồi chọn policy theo validation; không train, đổi loss/architecture, hoặc thay half-crop mặc định.

## Crop hiện tại cần chỉnh

- `harschberg_data_detect/esotropia_harschberg/esotropia_159.jpg` od: proposed bbox [15, 88, 79, 170].
- `harschberg_data_detect/exotropia_harschberg/exotropia_038.jpg` od: proposed bbox [10, 44, 72, 157].

## Cờ cần review

[]

## Ảnh đối chiếu

GT chỉ được vẽ sau khi bbox độc lập đã lưu. Hai panel đều dùng letterbox hiện có, phóng x2 nearest-neighbor để xem lưới; ảnh nguồn không thay đổi.

- [Overlay 1](overlays/01_val_os.png)
- [Overlay 2](overlays/02_val_od.png)
- [Overlay 3](overlays/03_val_os.png)
- [Overlay 4](overlays/04_val_os.png)
- [Overlay 5](overlays/05_val_od.png)
- [Overlay 6](overlays/06_val_os.png)
- [Overlay 7](overlays/07_val_od.png)
- [Overlay 8](overlays/08_val_os.png)
- [Overlay 9](overlays/09_val_od.png)
- [Overlay 10](overlays/10_val_od.png)
- [Overlay 11](overlays/11_val_os.png)
- [Overlay 12](overlays/12_val_od.png)
- [Overlay 13](overlays/13_train_os.png)
- [Overlay 14](overlays/14_train_od.png)
- [Overlay 15](overlays/15_train_os.png)
- [Overlay 16](overlays/16_train_os.png)

## Điều kiện trước thí nghiệm crop

Chưa training-ready: chỉ 4/268 mắt train và 12/46 mắt validation có bbox. Không dùng bbox riêng cho vài ca lỗi rồi để các ca khác half-crop và gọi là đối chứng crop sạch.

Hướng tiếp theo là benchmark một detector/crop proposal độc lập với GT trên bbox pilot, báo cả failure và coverage, rồi review policy trên toàn bộ train/validation. Nếu dùng bbox người chấm, cần coverage nhất quán trước train. Model hiện tại và classifier giữ nguyên.

997 file bảo vệ không đổi; bbox log/snapshot mới không sửa center annotation. Không dùng test. Pilot chọn từ lỗi validation nên không đánh giá clinical accuracy hoặc external generalization.
