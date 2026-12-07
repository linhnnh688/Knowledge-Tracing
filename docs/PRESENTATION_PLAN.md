# Kế hoạch thuyết trình — Knowledge Tracing trên đồ thị

**Thời lượng:** 20 phút, 4 thành viên, 17 slide (`slide.tex` → `slide.pdf`).
**Biên dịch:** `xelatex slide.tex` (chạy 2 lần). Cần font Segoe UI (có sẵn trên Windows).

Số liệu lấy từ `results/level1_out/report_summary.md` và `results/level2_moderate/report_summary.md` (bản `order-dedup-v1`, đã sửa rò rỉ).

---

## Phân công

| Thành viên | Phần | Slide | Thời gian |
|---|---|---|---|
| 1 — Nguyễn Tất Hưng (25C11006) | Giới thiệu bài toán | Bìa, 1–5 | ~5 phút |
| 2 — Nguyễn Ngọc Hồng Lĩnh (25C11011) | Cách thực hiện | 6–9 | ~5 phút |
| 3 — Võ Nguyễn Lê Hoàng (25C15009) | Kết quả | 10–13 | ~6 phút |
| 4 — Nguyễn Hoàng Việt (25C11028) | Kết luận + hỏi đáp | 14–16 | ~4 phút |

---

## Nội dung từng slide (ý chính để nói)

### Thành viên 1 (Nguyễn Tất Hưng) — Giới thiệu bài toán (~5 phút)

| # | Slide | Ý chính | ~ |
|---|---|---|---|
| 0 | Bìa | Tên đề tài, nhóm. | 15s |
| 1 | Thành viên | Giới thiệu thành viên và giảng viên hướng dẫn. | 20s |
| 2 | Nội dung | 4 phần trình bày. | 30s |
| 3 | Bài toán KT | Nhìn lịch sử đúng/sai → đoán xác suất đúng câu tiếp. 3 nhiệm vụ: dự đoán, mô tả năng lực, giải thích. | 1m15 |
| 4 | Vì sao đồ thị | Khái niệm liên quan nhau (tiên quyết, hay đi cùng). DKT nén chung một vector; GKT/GRKT cập nhật theo đồ thị. | 1m15 |
| 5 | Dữ liệu & phạm vi | ASSIST09 (3.852 HS, 282.619 lượt, 112 KN), Junyi tập con (3.000 HS, 200 KN). Cấp 1: DKT vs GKT; Cấp 2: GRKT. | 1m15 |

### Thành viên 2 (Nguyễn Ngọc Hồng Lĩnh) — Cách thực hiện (~5 phút)

| # | Slide | Ý chính | ~ |
|---|---|---|---|
| 6 | Làm sạch dữ liệu | File gốc sai thứ tự + dòng trùng → mô hình nhìn trộm đáp án. Sắp theo `order_id`, bỏ 176.103 dòng, chia theo học sinh 60/20/20, đồ thị chỉ từ train. | 1m15 |
| 7 | Cấp 1 | DKT = 1 vector LSTM; GKT = 1 vector/khái niệm + lan truyền qua A. Ablation: Transition / Zero / Shuffled. Identity ≡ Zero do code ghi đè nút hiện tại. | 1m30 |
| 8 | Cấp 2 – GRKT | 4 pha: truy xuất → dự đoán → củng cố → học & quên theo Δt. 2 đồ thị (liên quan, tiên quyết). Sửa code gốc (K-fold rò rỉ, đồ thị từ train, chặn Δt 240 phút). | 1m30 |
| 9 | Đánh giá | AUC chính, 3 seed, paired t-test, tắt đồ thị khi test, calibration, quỹ đạo năng lực + 10 ca giải thích. | 45s |

### Thành viên 3 (Võ Nguyễn Lê Hoàng) — Kết quả (~6 phút)

| # | Slide | Ý chính | ~ |
|---|---|---|---|
| 10 | Kết quả Cấp 1 | DKT 0.7608 > GKT-Transition 0.7358 > Shuffled 0.7290 > Zero 0.7183. DKT hơn +0.025 (p=0.001). Transition > Zero (p=0.009) nhưng ≈ Shuffled (p=0.19). | 1m30 |
| 11 | Vai trò đồ thị | Tắt đồ thị: Transition −0.029, Shuffled −0.022, Zero 0. → Mô hình có dùng cạnh, nhưng cạnh ngẫu nhiên cũng gần bằng. Lý do DKT thắng. | 1m30 |
| 12 | Kết quả Cấp 2 | GRKT thắng cả 2 tập: ASSIST 0.7691 (DKT 0.7608), Junyi 0.7896 (DKT 0.7501). GRKT − GRKT-zero = +0.014, 3 seed, p<0.001. | 1m30 |
| 13 | Năng lực & giải thích | Quên: thấy ở ASSIST, không ở Junyi (88% Δt=0). Tiên quyết: chưa rõ. ECE < 0.04. 5 đúng + 5 sai có bằng chứng, dashboard. Các chỉ số = 1.0 chỉ là kiểm tra code. | 1m30 |

### Thành viên 4 (Nguyễn Hoàng Việt) — Kết luận (~4 phút)

| # | Slide | Ý chính | ~ |
|---|---|---|---|
| 14 | Kết luận | Cấp 1: thêm đồ thị chưa đủ. Cấp 2: cách dùng đồ thị quyết định. Dữ liệu sạch + kiểm định quan trọng. Thông điệp chính trên dải navy. | 1m30 |
| 15 | Hạn chế & hướng phát triển | Junyi tập con 1 seed; chưa chứng minh cấu trúc cạnh; tiên quyết chưa nhất quán; mất 11 kỹ năng phụ. | 1m30 |
| 16 | Cảm ơn & hỏi đáp | Tài liệu tham khảo, link repo. | 1m |

---

## Câu hỏi có thể gặp (ai trả lời)

| Câu hỏi | Trả lời ngắn | Người |
|---|---|---|
| Sao AUC thấp hơn bài báo / bản cũ? | Đã sửa rò rỉ thứ tự + dòng trùng; bản cũ AUC cao ảo. | 2 |
| Identity khác Zero thế nào? | Không khác: code GKT ghi đè nút hiện tại nên cạnh tự nối bị bỏ. | 2 |
| Đồ thị thật ≈ xáo trộn nghĩa là gì? | Lợi ích đến từ việc có hàng xóm để lan truyền, chưa từ đúng quan hệ. | 3 |
| Junyi có đại diện không? | Chỉ tập con 4% học sinh, 1 seed; không suy rộng. | 3/4 |
| Vì sao chỉ số consistency = 1.0 không phải bằng chứng? | Do relu + cộng/trừ: đúng thì luôn tăng, sai luôn giảm theo cấu trúc. | 3 |
