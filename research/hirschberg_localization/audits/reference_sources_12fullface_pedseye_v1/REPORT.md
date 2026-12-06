# Audit 12 ảnh full-face và Pedseye

## 12 ảnh mới: dùng được làm nguồn tham khảo detector/crop

- 12 ảnh / 12 người mới, chủ dữ liệu xác nhận không trùng 156 người cũ hoặc 25 người cropped_img. Không tìm thấy trùng SHA-256 với ảnh nguồn/crop cũ đã quét. Kiểm tra hash chỉ phát hiện trùng file, không chứng minh độc lập người.
- FaceMesh chạy được trên 12/12 ảnh và sinh hai bbox contour mắt cho 12/12. Dùng confidence 0.5, static image, refine landmarks; giảm cạnh dài tối đa 1280 khi chạy detector, giữ tỷ lệ và map proposal về tọa độ ảnh nguồn. Ảnh gốc không sửa.
- Đây là coverage detector, chưa phải độ chính xác bbox. Bbox cần người review trước khi dùng làm tham chiếu/train. Không dùng landmark iris của MediaPipe thay tâm đồng tử GT.
- 11 ảnh kích thước 1536x2048 hoặc 1920x2560; `unknow_jacn.jpg` là 599x409. Không upscale rồi coi là ảnh gốc.
- Contact sheet cho thấy một số ảnh nghiêng đầu hoặc có bàn tay che phần dưới mặt. Chưa tự loại ảnh hay kết luận bệnh, reflex hoặc điều kiện chiếu sáng từ thumbnail.
- 9 filename bắt đầu normal, 3 unknow; tất cả class_label để trống vì tên file không phải xác nhận lâm sàng. Orientation, view, tâm pupil/reflex, primary reflex và iris scale cần review; split chưa phân bổ, training_eligible=false.
- Trùng tên `duy` được giữ riêng bằng subject_id `fullface12_duy`; xác nhận người dùng cho biết đây là người khác cohort cũ.

Đã chuẩn bị `new_fullface_manifest.jsonl`, `new_fullface_review_manifest.csv` và `new_fullface_contact_sheet.jpg`. Manifest CSV được kiểm tra bằng tool review hiện có: 12 ảnh, 0 review, 0 nhãn bệnh đã xác nhận. Chưa mở UI hoặc ghi annotation.

## Pedseye: đã là một phần dataset localization hiện tại

- 67 ảnh đã chấm tâm; 67/67 qua kiểm tra record, tọa độ, visibility và hash ảnh. Điều này kiểm tra schema/toạ độ, không chứng minh sai số annotation bằng không.
- Dùng `processed/hirschberg_localization_split_verified_v1.jsonl`: 43 train, 12 val, 12 test. Cả 67 có subject_identity_status=owner_confirmed; xác nhận này ưu tiên hơn participant cluster suy đoán trong manifest lịch sử và split trong log review thô.
- 55 ảnh train/val đã có trong frozen development snapshot của thí nghiệm trước. Không nhập thành dữ liệu mới, không gọi là external/unseen dataset.
- 46 ảnh đã review iris, 77 mắt có scale_valid=true và endpoints/hash hợp lệ. Đánh dấu scale_valid=false được giữ nguyên, không tự điền hoặc ép chấm lại.
- 21 ảnh chưa có review iris: 9 train, 12 test; toàn bộ 12 val đã review iris. File `pedseye_missing_iris_train_only.jsonl` chỉ gồm 9 train. Queue toàn bộ 21 dùng để inventory, không phải cho phép mở test để điều chỉnh pipeline.
- Có thể dùng tâm đã chấm cho localization không cần radius. Cần scale valid để tính sai số chuẩn hóa theo bán kính mống mắt/geometry có tỷ lệ; không dùng ước lượng MediaPipe như thể annotation thật. Bbox mắt và iris radius là hai loại annotation khác nhau.

## Hướng dùng đề xuất

1. Review 24 bbox mắt của 12 ảnh full-face, chấm tâm pupil/reflex và visibility; kiểm tra reflex nguồn sáng chính ở độ phân giải gốc. Bbox detector chỉ là proposal.
2. Xác định mục đích cohort mới và khóa split theo người trước khi train. Nếu muốn kiểm tra khả năng tổng quát trên ảnh full-face, giữ riêng người chưa từng train; không train tất cả rồi gọi họ là unseen.
3. Bổ sung iris cho 9 ảnh train Pedseye chưa review khi cần scale; giữ 12 test khỏi development. Không phải chấm lại 46 ảnh đã review.
4. Benchmark crop theo cùng protocol trên ảnh full-face và ảnh crop cũ. FaceMesh phù hợp hơn với 12 ảnh full-face ở bước coverage, nhưng kết quả không khắc phục thất bại trên pilot crop cũ. Chưa thay crop mặc định hay train lại.

1.023 file được bảo vệ không đổi. Không sửa ảnh, center annotations, iris annotations, checkpoint, classifier hoặc split cũ. Không chạy detector/CNN trên test Pedseye. Kết quả audit là manifest và tham chiếu mới, không phải training dataset đã hoàn tất QC.
