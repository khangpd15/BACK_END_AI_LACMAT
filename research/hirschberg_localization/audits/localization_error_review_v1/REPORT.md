# Phân tích crop / pupil / reflex sau đối chứng sampling

Phân tích read-only 672 dòng dự đoán: 7 model × (46 mắt validation + 50 mắt train nguồn mới). Chỉ dùng checkpoint cuối; baseline giữ nguyên. Không train, sửa GT hay dùng test.

## Validation: lỗi tâm và vector

| Model | Pupil px (44) | Reflex px (44) | Vector px (42) | / iris (29) | Pupil larger / paired | Zero vector sai |
|---|---|---|---|---|---|---|
| baseline | 5.080014 | 2.214118 | 4.027541 | 0.153111 | 20 | 1 |
| cap10_seed2026 | 5.462881 | 2.463619 | 5.259893 | 0.204484 | 17 | 0 |
| cap10_seed42 | 5.204290 | 2.283454 | 4.978745 | 0.191915 | 19 | 4 |
| cap10_seed7 | 5.425799 | 1.950399 | 5.024700 | 0.206308 | 20 | 2 |
| uniform_seed2026 | 4.440328 | 2.278585 | 5.268327 | 0.213351 | 16 | 7 |
| uniform_seed42 | 5.527294 | 2.353579 | 5.159334 | 0.208739 | 17 | 1 |
| uniform_seed7 | 4.663582 | 1.930281 | 5.164660 | 0.187716 | 18 | 5 |

Pupil larger là quy ước mô tả: lỗi pupil > 2 × lỗi reflex, không phải cutoff clinical. MSE_vector = MSE_pupil + MSE_reflex − 2 × error dot; phân rã đầy đủ trong analysis.json.

## Crop và kích thước tín hiệu

Crop hiện tại chia đôi ảnh, không phải detector mắt. GT còn trong crop không chứng minh framing tốt; letterbox có thể dành phần lớn 192×192 cho nền hoặc padding.

| Nhóm | Mắt | Content fraction mean | Source px / heat px mean | Separation heat px median | Separation < 2.5 px | Iris diameter heat px median |
|---|---|---|---|---|---|---|
| train/added25_train | 50 | 0.652 | 2.099 | 1.981 | 27 | unknown |
| train/dataset_by_pedseye_manifest | 86 | 0.549 | 2.227 | 2.720 | 41 | 50.329 |
| train/harschberg_data_detect | 132 | 0.500 | 1.167 | 6.181 | 21 | 22.085 |
| val/dataset_by_pedseye_manifest | 24 | 0.549 | 2.227 | 1.459 | 15 | 50.121 |
| val/harschberg_data_detect | 22 | 0.500 | 1.167 | 5.481 | 4 | 24.965 |

Sigma GT hiện tại = 2.5 heatmap px. Gaussian overlap reference chỉ là chỉ báo độ gần hai target, không chứng minh model phải nhầm. Nearest-grid reference dùng làm diagnostic, không gọi là lower bound geometry.

## 25 ảnh mới: train-only

| Model | Pupil px | Reflex px | Vector px |
|---|---|---|---|
| baseline | 16.124165 | 13.915192 | 14.697367 |
| cap10_seed2026 | 4.560546 | 2.640390 | 5.775585 |
| cap10_seed42 | 5.116280 | 2.399591 | 4.804500 |
| cap10_seed7 | 4.899028 | 2.948520 | 6.438979 |
| uniform_seed2026 | 4.217782 | 2.260291 | 4.545142 |
| uniform_seed42 | 4.034346 | 2.079291 | 4.567330 |
| uniform_seed7 | 4.096909 | 2.192943 | 4.525590 |

25 ảnh mới đều dùng train và không có iris scale xác nhận. Không so normalized error cho nguồn mới hoặc tuyên bố generalization. Không suy nhãn bệnh.

## Queue review có thứ tự

16 mắt ưu tiên: 8 validation theo normalized error, 4 validation không scale theo heatmap error, 4 train nguồn mới theo heatmap error. Rank dùng mean của bốn nhánh seed 7/2026, không trộn pixel ảnh có resolution khác nhau. Seed 42 chỉ tham chiếu.

1. `harschberg_data_detect/normal_harschberg/normal_062.jpg` os — development validation, normalized_vector_error mean=0.9871.
   [Overlay](overlays/01_val_os.png)
2. `harschberg_data_detect/normal_harschberg/normal_062.jpg` od — development validation, normalized_vector_error mean=0.5592.
   [Overlay](overlays/02_val_od.png)
3. `harschberg_data_detect/esotropia_harschberg/esotropia_159.jpg` os — development validation, normalized_vector_error mean=0.4938.
   [Overlay](overlays/03_val_os.png)
4. `harschberg_data_detect/esotropia_harschberg/esotropia_153.jpg` os — development validation, normalized_vector_error mean=0.4286.
   [Overlay](overlays/04_val_os.png)
5. `harschberg_data_detect/exotropia_harschberg/exotropia_132.jpg` od — development validation, normalized_vector_error mean=0.4003.
   [Overlay](overlays/05_val_od.png)
6. `harschberg_data_detect/exotropia_harschberg/exotropia_132.jpg` os — development validation, normalized_vector_error mean=0.3352.
   [Overlay](overlays/06_val_os.png)
7. `harschberg_data_detect/exotropia_harschberg/exotropia_060.jpg` od — development validation, normalized_vector_error mean=0.3347.
   [Overlay](overlays/07_val_od.png)
8. `dataset_by_pedseye_manifest/esotropia_patient_before/infantile-estropia-11-before.jpg` os — development validation, normalized_vector_error mean=0.2882.
   [Overlay](overlays/08_val_os.png)
9. `harschberg_data_detect/esotropia_harschberg/esotropia_159.jpg` od — development validation, vector_error_heat_px mean=10.2783.
   [Overlay](overlays/09_val_od.png)
10. `harschberg_data_detect/exotropia_harschberg/exotropia_038.jpg` od — development validation, vector_error_heat_px mean=9.5980.
   [Overlay](overlays/10_val_od.png)
11. `dataset_by_pedseye_manifest/esotropia_patient_before/infantile-estropia-09-before.jpg` os — development validation, vector_error_heat_px mean=6.3737.
   [Overlay](overlays/11_val_os.png)
12. `harschberg_data_detect/esotropia_harschberg/esotropia_169.jpg` od — development validation, vector_error_heat_px mean=4.5139.
   [Overlay](overlays/12_val_od.png)
13. `processed/cropped_img_localization_train_v1/unknow_jan.png` os — train-only, vector_error_heat_px mean=8.9066.
   [Overlay](overlays/13_train_os.png)
14. `processed/cropped_img_localization_train_v1/unknow_jaj.png` od — train-only, vector_error_heat_px mean=6.9798.
   [Overlay](overlays/14_train_od.png)
15. `processed/cropped_img_localization_train_v1/unknow_jai.png` os — train-only, vector_error_heat_px mean=4.4273.
   [Overlay](overlays/15_train_os.png)
16. `processed/cropped_img_localization_train_v1/unknow_jaa.png` os — train-only, vector_error_heat_px mean=4.0690.
   [Overlay](overlays/16_train_os.png)

## Hướng cải tiến có thể kiểm tra tiếp

- Review các mắt lỗi lớn: crop thiếu ngữ cảnh, tâm pupil khó thấy, reflex phụ, hoặc dự đoán trùng tâm. Không tự sửa annotation; giữ ca chưa chắc.
- Nếu cần crop sát hơn, dùng bbox do người review hoặc detector độc lập với bốn tâm GT. Ghi transform đầy đủ và đánh giá crop success trước khi train; không dùng tâm GT để tạo crop inference.
- Kiểm tra iris scale trên một tập con của nguồn mới trước khi so geometry chuẩn hóa; giữ unknown khi chưa chấm.
- Chưa thay model, architecture, loss, sigma hay thuật toán Hirschberg. Không tiếp tục tìm seed thuận lợi.

962 file bảo vệ không đổi. Crop conflicts=0 trong snapshot dùng train/val; roundtrip max=8.04e-14px. Cached GT, transform và metric baseline khớp. Các flag/rank chỉ hỗ trợ error analysis, không là chẩn đoán.

## Kết luận sau kiểm tra ảnh và metric paired

Phân tích lỗi từng tâm trên đúng 42 mắt có đủ GT pupil/reflex (khác bảng 44 tâm visible ở trên, vốn bao gồm các tâm không có cặp):

| Model | Pupil px, paired | Reflex px, paired | Vector px |
|---|---|---|---|
| baseline | 3.676274 | 2.205184 | 4.027541 |
| cap10_seed2026 | 4.839853 | 2.466565 | 5.259893 |
| cap10_seed42 | 4.374766 | 2.322318 | 4.978745 |
| cap10_seed7 | 4.645096 | 1.960306 | 5.024700 |
| uniform_seed2026 | 4.529275 | 2.252124 | 5.268327 |
| uniform_seed42 | 4.702752 | 2.345846 | 5.159334 |
| uniform_seed7 | 4.801647 | 1.910762 | 5.164660 |

- Lỗi pupil lớn hơn reflex ở baseline và cả sáu nhánh mới. Đây là ưu tiên để review localization; không quy nguyên nhân chỉ từ một mean hoặc chỉ một head.
- 27/50 mắt nguồn mới có GT separation < 2.5 heatmap px, median 1.981 px. Hai target Gaussian gần nhau; đây là giả thuyết khó tách tâm cần kiểm tra, chưa là bằng chứng phải thay sigma/loss.
- Nguồn mới chưa có iris radius được human-review: giữ unknown. Chưa kết luận iris nhỏ là nguyên nhân vì thiếu thước tỷ lệ ở nguồn này.
- Kiểm tra trực quan overlays 01/03 cho thấy hình mắt nguồn 224x224 kéo dài theo chiều dọc. filter_harschberg.py dùng shutil.copy2 cho ảnh được giữ; prepare() hiện tại giữ aspect ratio bằng letterbox. Không tìm thấy metadata ảnh trước khi chuẩn hóa cho các ca này. UNCERTAIN: aspect ratio gốc và phép biến đổi upstream; không tự resize ngược, sửa tọa độ hay loại ảnh.
- Overlays 13/14 của nguồn mới cho thấy GT reflex gần điểm sáng, trong khi pupil dự đoán lệch nhiều hơn. Đây là nhận xét trên các ca đã xem, không phải xác nhận GT đúng hoặc kết luận trên toàn bộ dataset.
- Native crop ở panel trái và 192 input ở panel phải cho phép kiểm tra framing/độ phân giải. Panel phải phóng nearest-neighbor x2 để xem lưới, không làm tăng độ phân giải dữ liệu train.
- Giữ eye_crop_192_v1 và classifier binding. Ưu tiên review bbox độc lập với GT centers và bổ sung scale nguồn mới trước khi chốt thí nghiệm crop. Không dùng tọa độ GT để tạo crop inference.

Kiểm tra: 38 tests PASS; audit --help PASS; CLI audit exit 0. Không train, sửa annotation, overwrite model hoặc dùng test.
