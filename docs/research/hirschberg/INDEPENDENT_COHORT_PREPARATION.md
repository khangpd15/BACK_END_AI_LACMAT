# Chuẩn bị cohort calibration và locked test độc lập

Mỗi cohort là một JSON array theo `independent_cohort_schema.json`. Một subject chỉ được thuộc một cohort và không được xuất hiện trong bất kỳ nguồn train/model-selection nào. ID phải do người quản lý dữ liệu xác nhận; không suy từ tên file hoặc ngoại hình.

Trước khi đưa model chạy, người phụ trách phải ghi `exposure_audit`: người kiểm tra, thời gian, danh sách snapshot/manifest đã đối chiếu, kết quả trùng SHA256, subject và ảnh gần trùng. Script kiểm tra lại SHA, subject và dHash. pHash/dHash chỉ phát hiện ứng viên gần trùng; ca bị cờ cần người xem và không được tự bỏ cờ.

```powershell
.\.venv312\Scripts\python.exe -B scripts/validate_independent_cohort.py `
  --calibration path/to/calibration.json `
  --test path/to/locked_test.json `
  --output reports/cohort_audit_new
```

`calibration` dùng để fit temperature và threshold đã khai báo. `locked_test` chỉ chạy một lần sau khi khóa model, preprocessing và policy. Không dùng test để chọn model hoặc sửa threshold.

## Quy ước output và mẫu số

- Gate fail: `status=INCONCLUSIVE`, `classifier_called=false`, `scores=null`. Ca này vẫn nằm trong mẫu số coverage.
- Model abstain sau khi classifier chạy: `status=INCONCLUSIVE`, giữ reason; vẫn nằm trong mẫu số coverage.
- Có proposal: `status=HUMAN_REVIEW`, `classifier_called=true`, có đủ ba score; không phải chẩn đoán.
- `clinical_diagnosis` luôn null và `requires_human_review` luôn true ở runtime nghiên cứu.

Nếu chỉ có xác suất, temperature scaling dùng `log(max(p, 1e-12))`, sau đó có thể trừ trung bình để ổn định số. Đây là log-probability tương đối, không khôi phục được pre-softmax logits gốc; mọi báo cáo phải ghi rõ phép biến đổi và epsilon. Score bằng 0 bị clip, không lấy `log(0)`.

Người thực hiện còn phải xác nhận nguồn nhãn bác sĩ/orthoptist, reviewer, ngày review, clinical reference, capture orientation, fixation, thiết bị và thời gian chụp. Thiếu trường nào thì cohort chưa sẵn sàng.
