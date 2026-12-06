# Human train pupil QC — completed

{
  "completed_eyes": 30,
  "subjects": 30,
  "counts": {
    "crop_qc": {
      "ok": 16,
      "suspect": 14
    },
    "pupil_clarity": {
      "clear": 21,
      "partly_hidden_or_blurred": 9
    },
    "image_orientation": {
      "usual": 29,
      "rotated_or_unusual": 1
    },
    "pupil_label_qc": {
      "plausible": 15,
      "suspect": 15
    }
  },
  "by_selection": {
    "high_pupil_error": {
      "eyes": 20,
      "crop_suspect": 8,
      "pupil_label_suspect": 7,
      "pupil_error_input_px": {
        "count": 20,
        "mean": 12.052097640611978,
        "median": 7.643091483569305,
        "p90": 11.356259934724346
      }
    },
    "random_control": {
      "eyes": 10,
      "crop_suspect": 6,
      "pupil_label_suspect": 8,
      "pupil_error_input_px": {
        "count": 9,
        "mean": 2.051685038414055,
        "median": 1.6633381729374856,
        "p90": 4.8529393575608655
      }
    }
  },
  "by_source": {
    "dataset_by_pedseye_manifest": {
      "eyes": 4,
      "crop_suspect": 0,
      "pupil_label_suspect": 1
    },
    "harschberg_data_detect": {
      "eyes": 17,
      "crop_suspect": 14,
      "pupil_label_suspect": 11
    },
    "processed": {
      "eyes": 9,
      "crop_suspect": 0,
      "pupil_label_suspect": 3
    }
  },
  "adjudication_eyes": 19,
  "adjudication_subjects": 19,
  "confirmed_label_corrections": 0,
  "annotations_modified": false,
  "trained": false,
  "validation_used": false,
  "test_used": false,
  "protected_count": 1240,
  "protected_changes": []
}

Suspect là yêu cầu xác nhận, không là tọa độ thay thế hoặc chứng cứ nhãn sai. Plausible không phải đo độ chính xác annotation. Không xóa train samples, đổi visibility hoặc loại outlier dựa trên QC này.

Lượt tiếp theo chỉ gồm union crop/label suspect. Source và eye ID giữ nguyên; người review tự vẽ bbox và/hoặc chấm tâm đồng tử với GT/CNN cũ ẩn. Cho phép unable/occluded/not_visible; không ép đoán. Proposals lưu riêng và chưa áp dụng vào train.

Những ghi chú “ok”, “s”, “not ok”, hoặc crop suspect nhưng label plausible chưa đủ để suy ra cách sửa. Orientation usual không đồng nghĩa ảnh không bị méo tỷ lệ. Không auto-rotate/unwarp ảnh.

20 high-error +10 random controls, tối đa1 mắt/người: mẫu chọn lọc, không suy rộng tỷ lệ nghi ngờ ra268 mắt hoặc clinical performance. Ghi nhận reviewer có thể đã thấy annotation trước đây.

Giữ fixed23 validation và reserved12 fullface; chưa train lại. Sau xác nhận mới kiểm tra proposal bounds, crop inclusion, label displacement và iris consistency để quyết định snapshot mới.
