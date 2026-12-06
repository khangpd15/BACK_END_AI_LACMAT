# Adjudication proposals QC

{
  "reviewed_eyes": 19,
  "new_bbox_count": 8,
  "bbox_GT_conflicts": [],
  "candidate_pupil_changes": 14,
  "candidate_visibility_changes": 2,
  "holds": [
    {
      "image": "processed/cropped_img_localization_train_v1/unknow_jak.png",
      "eye": "od",
      "reason": "Visible proposal contradicts note: cannot locate without guessing",
      "applied_to_candidate": false
    }
  ],
  "training_images": 134,
  "validation_images": 23,
  "validation_changed": false,
  "reflex_changed": false,
  "old_data_modified": false,
  "model_trained": false,
  "candidate_applied_to_runtime": false,
  "protected_count": 1248,
  "protected_changes": []
}

Candidate snapshot là bản riêng, chưa dùng train hoặc runtime. Chỉ đổi pupil của train theo proposal không mâu thuẫn; reflex, subject IDs và23 validation giữ nguyên. Không regenerate images hoặc sửa original annotations.

Bbox candidates cũng tách riêng: chưa đưa vào training vì thay crop và labels đồng thời làm khó quy kết kết quả. Kiểm tra GT inclusion chỉ làm sau human bbox selection; không tự kéo bbox theo GT.

Ca visible nhưng ghi chú không locate được tâm được HOLD, giữ old label trong candidate. Không tự suy ra occluded/not_visible. Sau người dùng xác nhận mới tạo snapshot version tiếp theo, không overwrite snapshot này.

Bước thử nghiệm tiếp theo nếu đủ QC: label-only matched pilot, crop/decoder/loss/model architecture giữ nguyên; bbox pilot là thí nghiệm riêng. Kết quả train trên GT được sửa không được gọi là generalization gain.
