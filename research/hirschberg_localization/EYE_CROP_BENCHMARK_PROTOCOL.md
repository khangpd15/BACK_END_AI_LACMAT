# Benchmark crop độc lập v1

Chốt trước khi chạy: dùng nguyên ảnh nguồn của 13 ảnh/16 mắt pilot đã review, không rotate, upscale, sửa aspect ratio hoặc dùng tâm GT để sinh/chọn bbox. Không train, chạy CNN, sửa dataset hay crop mặc định.

Ba policy: half-crop hiện có (control); OpenCV haarcascade_eye với scaleFactor=1.1, minNeighbors=5, minSize=(16,16) trên ảnh grayscale đầy đủ, chỉ chấp nhận đúng một detection có tâm nằm trong nửa ảnh của mắt, padding 10% mỗi chiều; MediaPipe FaceMesh static_image_mode=True, max_num_faces=1, refine_landmarks=True, confidence=0.5, bbox từ tất cả đỉnh contour FACEMESH_LEFT_EYE/RIGHT_EYE, padding 20% mỗi chiều. FaceMesh gán mắt theo vị trí tâm contour trái/phải trên ảnh và orientation đã xác nhận. Không đổi tham số theo kết quả pilot.

Các bbox được sinh trước khi đọc center GT hoặc bbox người chấm. Sai phía, không có detection, nhiều detection hoặc lỗi runtime được ghi riêng; không fallback rồi gọi là detector thành công. Half-crop được báo riêng.

Đánh giá sau khi sinh proposal: detection coverage / tất cả 16 mắt, IoU, phần diện tích bbox người chấm được chứa, tỷ lệ diện tích proposal/reference và tỷ lệ chứa các tâm visible. Báo theo nguồn/split; metrics chỉ trên proposal có kết quả phải kèm mẫu số. Bbox người chấm là tham chiếu pilot, không phải GT giải phẫu đã xác minh hoàn toàn; unknow_jan OS đã có lưu ý mép mắt. Không dùng pilot chọn theo lỗi validation để công bố generalization hoặc tối ưu threshold. Không promote policy dựa riêng vào pilot.
