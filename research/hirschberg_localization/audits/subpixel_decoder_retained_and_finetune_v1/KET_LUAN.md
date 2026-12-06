# Kết luận decoder và nguyên nhân regression sau fine-tune

Giữ nguyên model eye_crop_192_v1/best.pt, argmax decoder và classifier. Thí nghiệm mới không train hoặc đổi runtime.

## Decoder dưới pixel

| Retained192 | Argmax gốc | Quadratic subpixel |
|---|---:|---:|
| Center mean px | 3,6471 | 3,5656 |
| Vector mean px | 4,0275 | 3,8963 |
| Vector / iris radius | 0,153111 | 0,153432 |

Raw vector giảm nhưng normalized vector không cải thiện. Chênh lệch normalized +0,000321, bootstrap95 theo23 người [-0,008574; 0,009217], chứa0. Chỉ23/42 mắt cải thiện raw vector. Chưa có căn cứ thay decoder mặc định.

Theo nguồn: harschberg normalized0,298523 →0,300977; Pedseye0,064249 →0,063266. Không gọi việc mean pixel giảm trên ảnh kích thước khác nhau là cải thiện geometry đồng đều.

## Tại sao center192 tốt hơn nhưng vector xấu hơn?

| Cùng42 mắt paired | Retained192 | Fine-tune192 | Fine-tune256 |
|---|---:|---:|---:|
| Pupil error px | 3,6763 | 3,9937 | 4,3389 |
| Reflex error px | 2,2052 | 1,8812 | 2,2512 |
| Vector MSE px² | 24,7717 | 31,4526 | 39,3195 |

Fine-tune192 làm reflex tốt hơn nhưng pupil kém hơn. Fine-tune256 làm pupil kém hơn rõ, reflex cũng nhích xấu. Đây là phân rã sai số, không phải chứng minh nguyên nhân vật lý của model regression.

Center mean tổng dùng88 điểm visible, còn vector dùng42 mắt paired (84 điểm). Bốn điểm visible còn lại thuộc mắt không có đủ cặp GT, nên không thể tính vector. Trong pilot fine-tune192:

- Mean center trên84 điểm paired: 2,94073 →2,93744 px, gần như không đổi.
- Mean center trên4 điểm unpaired: 18,48015 →11,72511 px.
- Khoảng99% mức giảm center error tổng đến từ4 điểm unpaired này. Vì vậy center_mean3,647 →3,337 không chứng minh geometry trên42 mắt paired tốt lên.

Chi tiết từng điểm: paired_unpaired_center_attribution.json. MSE identity đã kiểm tra: vector_mse=pupil_mse+reflex_mse-2*error_dot. Fine-tune192 có pupil_mse18,8819 →30,2171, vượt lợi ích reflex/cancellation. Fine-tune256 pupil_mse32,1276 và cancellation thấp hơn baseline.

## Trạng thái và hướng tiếp theo

7 tests PASS; argmax tái tính khớp cả3 checkpoint với reports trước đến1e-8. 1.142 file được bảo vệ không đổi. Không dùng12 người fullface hoặc historical test, không chỉnh GT, không train classifier.

Ưu tiên thí nghiệm tiếp theo là cải thiện pupil trên mắt paired và theo từng nguồn. Khi thiết kế đối chứng, báo pupil/reflex riêng trên cùng tập paired và tách4 unpaired points; không chỉ dùng center_mean để chọn model. Kết quả validation đã xem nhiều lần, cần protocol mới trước thí nghiệm và giữ nguồn đánh giá riêng; không tự đổi nhãn hoặc lấy GT tạo crop inference.
