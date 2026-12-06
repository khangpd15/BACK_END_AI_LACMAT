# Audit train pupil / crop / labels

{
  "train_images": 134,
  "train_eyes": 268,
  "queue_eyes": 30,
  "queue_subjects": 30,
  "selection": {
    "high_pupil_error": 20,
    "random_control": 10
  },
  "flags": {
    "GT_centers_closer_than_gaussian_sigma_not_label_error": 89
  },
  "GT_outside_crop": 0,
  "max_roundtrip_error": 8.038873388460929e-14,
  "pupil_crop_margin_input_px": {
    "count": 266,
    "mean": 44.82958572089363,
    "median": 43.74411306990881,
    "p90": 62.48
  },
  "iris_diameter_input_px": {
    "count": 113,
    "mean": 48.26403110090285,
    "median": 49.719476635514006,
    "p90": 57.211469260883426
  },
  "human_review_pending": 30,
  "label_errors_confirmed": 0,
  "test_used": false,
  "validation_used": false,
  "trained": false
}

Flags là dấu hiệu cần xem, không là kết luận nhãn sai. Laplacian variance chỉ mô tả whole-crop texture, không xác định pupil blur. Iris scale chỉ có trên một phần train; không suy ra pupil diameter từ iris. GT separation dưới Gaussian sigma và zero vector có thể hợp lệ.

Queue:20 mắt có pupil error cao nhất tính theo input192, tối đa1 mắt/người;10 random control từ người còn lại, shuffled cố định seed31415. Đây là queue chọn theo lỗi, không dùng để ước lượng tỷ lệ lỗi toàn dataset. Chỉ train, không val/test/fullface12.

Review blind/*.png trước để đánh giá crop/độ rõ pupil; overlays/*.png sau để xem GT pupil xanh và reflex cam. CNN predictions không hiển thị. Ghi uncertain khi không thấy rõ pupil; không ép đoán hoặc sửa nhãn tự động. Review queue immutable; QC được ghi vào log riêng.

1169 protected files unchanged. Không train, không thay crop/algorithm/annotations/checkpoints.
