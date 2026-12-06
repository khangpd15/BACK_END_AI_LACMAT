# Hirschberg: audit nhãn và pipeline CNN hai nhánh

## Phạm vi và các điều chỉnh cần thiết

Mã nguồn là nhánh nghiên cứu riêng trong project hiện tại. Không thay server 8774, checkpoint, ảnh hay annotation gốc. Không có model lâm sàng mới được train/promote.

- MediaPipe 468/473 là mốc tâm **iris**, không phải ground truth tâm pupil. Pipeline giữ pupil dự đoán từ CNN độc lập, lấy iris center/radius và đường bao mí từ FaceMesh. Không kéo pupil về iris center. Tài liệu: https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/iris.md
- 0,45R, 0,6R, chênh radius 15%, pose 15° và ROI 0,4R là **ngưỡng QC nghiên cứu chưa được xác nhận**, không phải giới hạn sinh lý phổ quát. Reflex có thể dịch xa tới rìa pupil/limbus trong lác; ngưỡng hẹp có thể loại ca bệnh thật và gây selection bias. Cờ audit không chứng minh sai nhãn. Tài liệu: https://eyewiki.aao.org/Sensory_and_Motor_Testing
- Không thực hiện 3D frontalization từ một ảnh: làm thẳng khuôn mặt bằng warp không tái tạo được vị trí phản xạ quang học nếu chụp trực diện. Pipeline dùng solvePnP với mặt/intrinsics xấp xỉ để **ước lượng và chặn pose**, không rotate/unwarp ảnh nguồn. Đây không phải pose đo bằng camera đã hiệu chuẩn. Ảnh crop chỉ có hai mắt thường không đủ cho bước này và bị đưa vào danh sách loại có lý do.
- Iris disc ∩ đường bao mắt ∩ disc 0,4R quanh pupil là mask **ước lượng hình học**, không phải phân đoạn iris học sâu. Pupil sai sẽ làm ROI sai; cơ chế này không tự chữa localization pupil.
- Ba lớp normal/eso/exo không chứng minh khả năng phân biệt giả lác. Chưa có lớp/nhãn lâm sàng giả lác; không báo tính năng đó.

## Mã nguồn

1. `scripts/audit_hirschberg_labels.py`: adapter cho manifest/reviews hiện tại, kiểm hash/ảnh/toạ độ/visibility/iris/mi mắt, đối xứng bán kính với mẫu số **max**, xuất candidate và hàng đợi review. Cả 236 bản nhãn legacy nhúng trong manifest được kiểm riêng, không nhập đè lên nhãn mới.
2. `research/hirschberg_localization/data_quality.py`: kiểm tra nhãn, `restricted_reflex`, chuẩn hóa vector OD/OS và mirror.
3. `scripts/hirschberg_dual_branch_pipeline.py`: `prepare`, `train`, `infer`; CNN dùng chung trọng số cho hai crop mắt + MLP cho 5 features, concatenate và logits 3 lớp. Weighted CE; chuẩn hóa feature bằng TRAIN; checkpoint cuối epoch cố định; không chọn best trên validation.
4. `tests/research/test_data_quality_pipeline.py`: kiểm ROI/corner/multi-glint/NaN/circle, ánh xạ mirror, leakage, pose convention, gradients, train/serialize với dữ liệu **synthetic**.

Định nghĩa feature thứ năm: `(chiều rộng aperture OD / đường kính iris OD) / (chiều rộng aperture OS / đường kính iris OS)`. Đây là proxy chiều rộng hai mắt, không phải thước đo epicanthal fold hay chẩn đoán giả lác.

## Kết quả audit hiện tại

`audits/label_geometry_20261009_v1/`:

| Trạng thái ảnh | Số lượng |
|---|---:|
| QC_PASS_CANDIDATE | 35 |
| FLAGGED_REVIEW | 59 |
| INSUFFICIENT_QC | 524 |
| Tổng | 618 |

163 ảnh có review hiện tại; 455 chưa review. Trong 163: 35 pass, 59 flagged và 69 thiếu QC nhưng không có cờ vi phạm. Thiếu thông tin không phải lỗi nhãn đã xác nhận. 1.189 file ảnh/manifest/review được kiểm SHA256 trước/sau, không đổi. Không xóa file; tất cả ca khó vẫn nằm trong báo cáo.

Các số sau tính theo **mắt**, có thể trùng cùng một ảnh: 35 mắt vượt 0,45R; 21 mắt vượt 0,6R; 24 mắt reflex ngoài vòng iris ước lượng. 35 ảnh chênh radius hơn 15%. Không được cộng các lý do để ra số ảnh lỗi.

`legacy_labels_audit.json`: 236 bản nhãn lịch sử, riêng biệt với thống kê nhãn review hiện tại. Khi chỉ có iris endpoints, tâm circle được tính từ midpoint endpoints và ghi nguồn; thiếu contour/bbox được báo thiếu, không suy đoán.

## Preprocessing thực tế

Kết quả hợp lệ cuối trong `prepared_pose_coordinates_fixed/prepared.json`:

- Giữ 6 ảnh: **5 normal, 1 eso, 0 exo**.
- 22 ảnh không có đủ một khuôn mặt cho FaceMesh/pose.
- 3 ảnh không ước lượng được pose hợp lệ.
- 2 ảnh ngoài khoảng pose QC 15°.
- 2 ảnh nhiều glint, chưa xác định nguồn sáng chính.

Thư mục `prepared/` là lần kiểm tra triển khai đầu tiên với quy ước chiều sâu face template sai. Đã sửa dấu trục z về hệ camera OpenCV, kiểm bằng mặt frontal được project tổng hợp, rồi xuất kết quả mới riêng; không chỉnh ngưỡng để tăng số mẫu. Không dùng thư mục cũ để train.

Train preflight đã dừng đúng với `All three classes required in training`. **Không train classifier thật trên 6 ảnh này**, không có checkpoint mới trên dữ liệu thật. Cần thêm/chốt dữ liệu cả ba lớp phù hợp protocol; không nới cờ hoặc đổi nhãn để đủ lớp.

## Cách chạy (PowerShell, từ root project)

Thư mục output phải chưa tồn tại. Các lệnh sau sử dụng thư mục mới `v2` để không overwrite báo cáo v1:

```powershell
.venv312\Scripts\python.exe scripts/audit_hirschberg_labels.py --out audits/label_geometry_v2

.venv312\Scripts\python.exe scripts/hirschberg_dual_branch_pipeline.py prepare --labels audits/label_geometry_v2/candidate_labels.json --predictions data_after_review163_all618_v1/results.json --localizer-id f2580444807de84eafa6e2f410549c167f65286ea110c9a31a88375bc37452a0 --out audits/label_geometry_v2/prepared

# Chỉ chạy sau khi có đủ các lớp và chốt split theo người.
.venv312\Scripts\python.exe scripts/hirschberg_dual_branch_pipeline.py train --prepared audits/label_geometry_v2/prepared/prepared.json --split-plan audits/label_geometry_v2/split_plan_template.json --out research/hirschberg_localization/runs/dual_branch_v1
```

`split_plan_template.json` mặc định `UNASSIGNED`, `identity_verified=false`, `upstream_holdout_verified=false`. Phải xác minh người thật và việc localizer từng thấy holdout trước khi đặt true; tên file khác nhau không đủ. Các ảnh đã dùng train CNN không thể trở thành test độc lập chỉ nhờ chia classifier lại. Chỉ hỗ trợ train/val trong lệnh này, không tự đọc test.

Nếu chỉ cần development fit, thay `--split-plan ...` bằng `--development-fit`: dùng toàn bộ prepared train, chỉ báo TRAIN fit, không giả lập accuracy độc lập. Vẫn chặn thiếu bất kỳ lớp nào, như dữ liệu hiện tại.

```powershell
# proposal.json phải là prediction của CNN pupil trên chính source image,
# có source_sha256, eyes.image_left/right.pupil và raw_predictions.pupil.visibility.
.venv312\Scripts\python.exe scripts/hirschberg_dual_branch_pipeline.py infer --model research/hirschberg_localization/runs/dual_branch_v1/candidate_final.pt --image data_test_real/example.jpg --pupil-proposal proposal.json --localizer-id f2580444807de84eafa6e2f410549c167f65286ea110c9a31a88375bc37452a0 --orientation unmirrored --primary-light-confirmed
```

Lệnh infer là mẫu sử dụng **sau khi đã có checkpoint mới**; file `example.jpg`/`proposal.json` cần thay bằng file thực. `--primary-light-confirmed` chỉ dùng khi người chụp/review đã xác nhận nguồn sáng; không xác nhận thì trả INCONCLUSIVE. prepare kiểm localizer ID với `completion.json` nằm cạnh file predictions. Không dùng nhãn pupil/reflex GT để thay proposal trong nhánh features.

Pipeline chặn missing/invalid pupil, ngoài aperture, pose không đạt, không có glint, nhiều glint, chênh radius >15%, vector >0,6R. ROI 0,4R khiến các glint được tìm vốn đã thỏa gate vector 0,6R: **đạt gate không phải bằng chứng đo đúng**. Không ép/clamp điểm sai về tâm. Không có reflex hợp lệ thì không tính softmax.

Reflex tìm trên intensity gốc với threshold >230, components và intensity-weighted centroid, không tìm sau CLAHE. Không dùng opening 3×3 bắt buộc vì nó có thể xóa glint nhỏ ở ảnh độ phân giải thấp. Nhiều glint thì abstain, không tự chọn cái gần pupil nhất (có thể tạo thiên lệch giảm vector).

CLAHE chỉ áp dụng crop ở nhánh appearance. Crop letterbox 128×128 giữ tỷ lệ; metadata lưu bbox, scale, padding, mirror. Model output là score chưa calibrated để human review, không phải % mắc bệnh.

## Kiểm tra

12 tests PASS, gồm một epoch **synthetic-only** để kiểm optimizer, train-only scaler, checkpoint load an toàn. Train/infer `--help` PASS. Không cài package. Dùng môi trường `.venv312` sẵn có (Torch, NumPy, OpenCV, MediaPipe, Pillow, pytest). Không thay model đang phục vụ 8774.
