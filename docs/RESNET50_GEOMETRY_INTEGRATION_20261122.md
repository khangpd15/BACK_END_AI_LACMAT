# Đánh giá tích hợp ResNet-50 + geometry, 22/11/2026

**Triển khai theo yêu cầu trực tiếp của chủ dự án: thay bằng `resnet50_joint48_20261122_v1`
và push `main`. Đánh giá khoa học vẫn chưa chứng minh model mới tốt hơn toàn pipeline cũ.**

Backend tại commit `32e54b3` đã sử dụng ResNet-50, geometry Hirschberg,
nhánh eyelid và pupil boundary/ellipse. Model trong workspace train có hợp đồng
feature khác, vì vậy không thể thay một file classifier rồi giữ nguyên preprocessing.
Commit này tích hợp checkpoint ResNet-50 đã chọn cùng localizer joint48 tương ứng,
công cụ đối chứng và kết quả tổng hợp. Pupil boundary, ROI, các localizer đo đạc,
và các guard hiện tại giữ nguyên. Nhánh eyelid cũ không tham gia classifier mới.
Hai checkpoint mới đã loại metadata danh tính/ảnh; không đưa dataset hay ảnh bệnh nhân vào Git.

## Hai hợp đồng model

| Thành phần | Backend hiện tại | Model workspace train |
|---|---|---|
| Model ID | `matched_bundle_20261101_v1` | `resnet50_regularization_20261122_v1` |
| Ảnh vào classifier | Panel hai ROI mắt, 224 × 224 | Ảnh RGB đầy đủ, letterbox 192 × 192 |
| Chuẩn hóa ảnh | ImageNet | ImageNet |
| Geometry | 9 số chuẩn hóa + 2 cờ hợp lệ | 12 landmark dự đoán × [x, y, confidence, valid] = 48 |
| Nhánh bổ sung | Eyelid/opening | Không có eyelid |
| Pupil | Tâm ellipse từ segmentation trên ROI dự đoán | Joint heatmap localizer |
| Chuẩn hóa geometry | Thống kê riêng của checkpoint backend | Thống kê chỉ từ 94 TRAIN của từng nhánh |

Adapter `research/resnet50_geometry_adapter.py` tải đúng kiến trúc ResNet-50,
localizer và normalizer tương ứng. `joint48_circle_pupil_v1` thay đúng 8 số
thuộc hai pupil bằng tâm ellipse, xác suất visible và cờ hợp lệ. Không có pupil
thì ghi zero + invalid; không tự lấy GT hoặc giả lập tâm mắt. 40 số còn lại giữ
joint localizer. Confidence của ellipse khác entropy heatmap nên đã train lại
classifier và normalizer cho nhánh này. Adapter kiểm tra feature contract,
hash localizer, hash pupil/ROI của nhánh lai và thứ tự lớp/landmark.

Gọi adapter trực tiếp trả trạng thái `RESEARCH_ONLY_UNGUARDED` vì chưa qua guard.
Engine chỉ gọi adapter sau khi qua input/reflex/capture guards; API vẫn trả
`HUMAN_REVIEW` hoặc `INCONCLUSIVE`, `clinicalDiagnosis=null` và điểm chưa hiệu chuẩn.
Geometry của classifier mới đến từ joint localizer; pupil vòng tròn vẫn phục vụ
đo đạc và QC, không được diễn giải thành geometry48 của classifier.

## Thí nghiệm thực tế

- Giữ frozen TRAIN 94 / Validation 31 / TEST 31. Chỉ suy luận và train trên TRAIN/Validation.
- Thu thập 125 ảnh bằng Engine thực tế, `frozen_rois` rỗng; ROI dự đoán online.
- Hai nhánh joint48 và joint48 + circle pupil, mỗi nhánh seed 42, 123, 2026: 6 fit mới.
- ImageNet initialization, không nạp classifier cũ. Localizer và pupil/ROI không train lại.
- Layer 3–4; BatchNorm frozen; AdamW; backbone LR 1e-4, head LR 0.000316;
  weight decay 0.01; batch 4; dropout 0; smoothing 0.1; ReduceLROnPlateau;
  tối đa 60 epoch, early stopping patience 12, tối thiểu 15 epoch như đối chứng gốc.
- Best checkpoint bằng NLL trên toàn bộ Validation; xem mean và sample SD giữa seed.
- Không sử dụng GT landmark hoặc GT ROI làm feature. GT chỉ dùng sau suy luận để tính sai số định vị.
- Đối chứng này dùng metadata orientation đã có và giả định fixation `confirmed`;
  không phải phép đo fixation độc lập. Các guard ROI/input/reflex/visibility/capture giữ nguyên.

| Nhánh train mới | TRAIN accuracy, mean ± SD | VAL accuracy, mean ± SD | VAL Macro-F1, mean | VAL NLL, mean ± SD |
|---|---:|---:|---:|---:|
| Joint48 | 95.74% ± 7.37% | 77.42% ± 5.59% | 0.7749 | 0.5435 ± 0.0396 |
| Joint48 + circle pupil | 96.45% ± 6.14% | 82.80% ± 1.86% | 0.8263 | 0.5133 ± 0.0703 |

Số TRAIN chính xác, Balanced Accuracy, Precision/Recall/F1, confusion matrix,
epoch, GPU memory và thời gian từng fit nằm trong
`reports/resnet50_geometry_20261122/aggregate_metrics.json`; JSON là nguồn số liệu gốc.
Model gốc đã tuning trước đây có VAL mean accuracy 86.02%, NLL 0.4831 qua ba seed.
Đó là tham chiếu lịch sử, không phải đối chứng mới hoàn toàn tái lập: feature
cache trước đây tính bằng GPU; đối chứng hiện tại dùng CPU. Sai khác feature
rất nhỏ nhưng quá trình train trên 94 ảnh có thể nhạy với sai số và seed.

### So sánh trên cùng ảnh được Engine chấp nhận

**Chỉ 8/31 ảnh (25.81%) qua guard hiện tại; 23/31 là INCONCLUSIVE.**
Không thể so accuracy trên toàn bộ 31 ảnh offline với accuracy chỉ trên 8 ảnh này.

| Model | Đúng trên cùng 8 ảnh | NLL trên cùng 8 ảnh |
|---|---:|---:|
| Backend hiện tại | 8/8 | 0.1173 |
| Checkpoint gốc từ workspace train, seed 42 | 8/8 | 0.4086 |
| Joint48 train mới, trung bình 3 seed | 70.83% | 0.6435 |
| Joint48 + circle pupil train mới, trung bình 3 seed | 91.67% | 0.5066 |

Nhánh lai cải thiện so với đối chứng train mới nhưng chưa vượt backend hiện tại
trên cùng ca đủ điều kiện. Các tỷ lệ trung bình không gộp thành số bệnh nhân mới.
Backend cũ từng train trên ảnh lịch sử chồng lấp cohort này; 8/8 không chứng minh
khả năng tổng quát hóa hay độ chính xác lâm sàng và không đủ để kết luận ưu thế thống kê.

### Pupil boundary giúp ở đâu?

58 pupil có GT visible hợp lệ trên Validation. Boundary định vị được **25/58**, thiếu **33/58**.
Trên đúng 25 pupil đó, sai số trung bình boundary **3.78 px**, joint **9.69 px**.
Joint có kết quả cả 58, sai số trung bình toàn bộ **8.47 px**.
Đây là pixel trên ảnh nguồn của cohort, không quy đổi thành độ lệch lâm sàng.
Boundary chính xác hơn khi có kết quả nhưng tỷ lệ thiếu lớn; cần cải thiện ROI,
visibility và độ bao phủ trước khi kỳ vọng tăng chất lượng toàn pipeline.
Chênh lệch TRAIN/VAL, đặc biệt nhánh lai, vẫn cho thấy nguy cơ overfitting.

## Kiểm tra đã thực hiện

- 6 checkpoint load strict bằng implementation backend trên CPU; tất cả 31 dự đoán lớp
  mỗi checkpoint khớp bản CUDA lưu trước đó. Feature khớp tuyệt đối; chênh lệch
  xác suất CPU/CUDA tối đa 0.000699, dưới ngưỡng kiểm tra 0.001.
- ResNet-50: 2048 image features, geometry branch 48 → 32, fusion 2080 → 64 → 3;
  23,642,979 total parameters, 22,198,051 trainable trong mỗi fit.
- Frozen weights và 159 BatchNorm buffers được kiểm tra; LR backbone/head được ghi từng epoch.
- 167 hash được kiểm tra trước/sau, gồm ảnh, localizer, ImageNet weights, và bundle hiện tại.
- Sau tích hợp: `python scripts/verify_runtime_bundle.py`: 59 file, 527,624,140 bytes hợp lệ.
- `pytest tests/model`: **66 passed**. Điều chỉnh assertion thông báo INCONCLUSIVE
  đã cũ để phù hợp cách phân biệt lỗi chụp và lỗi định vị hiện tại; không sửa thông báo API.
- Readiness test chạy thành công ngoài sandbox Windows; trong sandbox bị treo vòng lặp async.
- Chạy lại toàn bộ Engine trên 31 VAL: quyết định guard và toàn bộ pupil/reflex/ROI/iris/QC
  khớp trước thay thế; vẫn 8 ảnh được phân loại, đúng 8/8. Điểm classifier khớp
  checkpoint ResNet-50 nguồn tuyệt đối trên 8 ảnh đó. Không chạy TEST.
- Docker build được bổ sung smoke test nạp model CPU thật. Docker daemon local không chạy;
  build Linux và deploy được kiểm chứng qua CI sau push.

## Chạy lại phần thu thập

Tạo manifest JSON riêng, mỗi dòng gồm `source`, `relative_path`, `subject_id`,
`image_sha256`, `split` (`train` hoặc `val`), `orientation` và `class_label`.
Không đưa manifest chứa danh tính hoặc ảnh vào Git. Chỉ dùng checkpoint tin cậy.

```powershell
python scripts/compare_resnet50_geometry.py --manifest PRIVATE_MANIFEST.json --output NEW_PRIVATE_RECORDS.json --classifier MATCHED_CLASSIFIER.pt --localizer MATCHED_LOCALIZER.pt --fixation confirmed
```

Chỉ chọn `--fixation confirmed` khi có metadata xác nhận nhìn vào nguồn sáng;
mặc định là `unknown`. Script từ chối TEST, orientation chưa xác nhận, ảnh đổi hash,
checkpoint/localizer không khớp và output đã tồn tại. Bản lai cần checkpoint
đã train đúng feature contract; không diễn giải lại checkpoint joint cũ thành nhánh lai.

Huấn luyện và kiểm tra portable chạy trong workspace train bằng
`scripts/train_runtime_geometry_comparison.py` và
`scripts/finalize_runtime_geometry_comparison.py`. Toàn bộ checkpoint, histories,
predictions và biểu đồ riêng tư ở
`research/hirschberg_training/runs/runtime_upgrade_20261122_v1/` của workspace train.

## Git và deploy

Ban đầu đánh giá đề xuất giữ bundle cũ. Sau khi xem kết quả, chủ dự án yêu cầu
push `main` và thay thế model. Bản được triển khai là checkpoint đã chọn từ
`resnet50_regularization_20261122_v1`, seed 42, cùng joint localizer đã dùng khi train;
không chọn lại seed theo 8 ảnh qua guard và không triển khai classifier lai train mới.

Source classifier SHA-256: `a5f6b295b1704b800812002a987e2224929d2bd13b0c95b4e4da9d10c5eef1bc`.
Source localizer SHA-256: `95c0b91cdfc4f963285c851a18d7608ab27e959f87605ecc1652dda185d1a558`.
SHA file export thay đổi do loại metadata, state dict và normalizer giữ nguyên.
Hash export nằm trong `model_bundle.json`, `manifest.json` và
`reports/resnet50_geometry_20261122/replacement_verification.json`.

Installer mới: `python scripts/install_resnet50_geometry_bundle.py --source TRAIN_WORKSPACE`.
Installer cũ bị chặn ghi đè bundle mới. Checkpoint cũ được giữ nguyên để rollback
bằng revert commit tích hợp rồi push lại `main`; không reset hoặc force-push lịch sử.
Workflow tự build/deploy khi push `main`. Cần cohort độc lập có nhãn để đánh giá
khả năng tổng quát hóa; kết quả ở đây không phải chứng nhận hiệu quả lâm sàng.
