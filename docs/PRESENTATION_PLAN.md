# Kế hoạch thuyết trình — Knowledge Tracing trên đồ thị

**Thời lượng:** 20 phút, 4 thành viên, 19 trang (`slide.tex` → `slide.pdf`, gồm trang bìa + 18 slide nội dung).
**Biên dịch:** `xelatex slide.tex` (chạy 2 lần). Ảnh minh họa nằm trong `slides/slide_latex/figures/` (tiện upload lên Prism).

Số liệu lấy từ [`results/level1_out/report_summary.md`](../results/level1_out/report_summary.md) và [`results/level2_moderate/report_summary.md`](../results/level2_moderate/report_summary.md) (bản `order-dedup-v1`, đã sửa rò rỉ).

---

## Phân công (chia đều ~5 phút / thành viên)

| Thành viên | Phần phụ trách | Slide | Thời gian | Tài liệu MD đọc chính |
| :--- | :--- | :--- | :---: | :--- |
| **1 — Nguyễn Tất Hưng (25C11006)** | Giới thiệu bài toán, dữ liệu & luồng xử lý | Bìa, 1–6 | **~5 phút** | `YEU_CAU.md`, `docs/GIAI_THICH_GKT_GRKT.md` |
| **2 — Nguyễn Ngọc Hồng Lĩnh (25C11011)** | Làm sạch, mô hình & đánh giá | 7–10 | **~5 phút** | `docs/GIAI_THICH_GKT_GRKT.md`, `docs/GIAI_THICH_LEVEL1_LEVEL2.md` |
| **3 — Võ Nguyễn Lê Hoàng (25C15009)** | Kết quả định lượng & giải thích | 11–14 | **~5 phút** | `results/level1_out/report_summary.md`, `results/level2_moderate/report_summary.md` |
| **4 — Nguyễn Hoàng Việt (25C11028)** | Minh họa trực quan, kết luận & demo | 15–18 | **~5 phút** | `results/level1_out/cases.md`, `results/level2_moderate/report_summary.md`, `README.md` |

---

## Nội dung từng slide & Tham chiếu tài liệu hỗ trợ

### Thành viên 1 (Nguyễn Tất Hưng) — Giới thiệu bài toán, dữ liệu & luồng xử lý (~5 phút)

| # | Slide | Ý chính | ~ | Tham chiếu MD hỗ trợ nói |
| :---: | :--- | :--- | :---: | :--- |
| 0 | Bìa | Tên đề tài, nhóm. | 15s | [`README.md#L1-L18`](../README.md#L1-L18) |
| 1 | Thành viên | Giới thiệu 4 thành viên và 2 giảng viên hướng dẫn. | 15s | [`slides/slide_latex/slide.tex`](../slides/slide_latex/slide.tex) |
| 2 | Nội dung | 4 phần trình bày (Bài toán → Cách làm → Kết quả → Kết luận). | 20s | [`YEU_CAU.md#L18-L25`](../YEU_CAU.md#L18-L25) |
| 3 | Bài toán KT | Nhìn lịch sử đúng/sai → đoán xác suất đúng câu tiếp theo. 3 nhiệm vụ: dự đoán, mô tả năng lực, giải thích. | 1m05 | [`YEU_CAU.md#L8-L25`](../YEU_CAU.md#L8-L25), [`docs/GIAI_THICH_GKT_GRKT.md#L46-L74`](GIAI_THICH_GKT_GRKT.md#L46-L74) |
| 4 | Vì sao đồ thị | Khái niệm liên quan nhau (tiên quyết, hay đi cùng). DKT nén chung một vector; GKT/GRKT cập nhật theo đồ thị. | 1m05 | [`YEU_CAU.md#L28-L51`](../YEU_CAU.md#L28-L51), [`docs/GIAI_THICH_GKT_GRKT.md#L77-L85`](GIAI_THICH_GKT_GRKT.md#L77-L85) |
| 5 | Dữ liệu & phạm vi | ASSIST09 (3.852 HS, 282.619 lượt, 112 KN), Junyi tập con (3.000 HS, 200 KN). Cấp 1: DKT vs GKT; Cấp 2: GRKT. | 1m05 | [`YEU_CAU.md#L88-L96`](../YEU_CAU.md#L88-L96), [`results/level2_moderate/report_summary.md#L55-L63`](../results/level2_moderate/report_summary.md#L55-L63) |
| 6 | Luồng xử lý (Cấp 1 & Cấp 2) | Sơ lược trực quan đường đi từ dữ liệu → chia tập/đồ thị → huấn luyện → đầu ra của cả 2 cấp độ (dẫn sang phần kỹ thuật của TV2). | 55s | [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L127-L163`](GIAI_THICH_LEVEL1_LEVEL2.md#L127-L163), [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L348-L373`](GIAI_THICH_LEVEL1_LEVEL2.md#L348-L373) |

### Thành viên 2 (Nguyễn Ngọc Hồng Lĩnh) — Làm sạch, mô hình & đánh giá (~5 phút)

| # | Slide | Ý chính | ~ | Tham chiếu MD hỗ trợ nói |
| :---: | :--- | :--- | :---: | :--- |
| 7 | Làm sạch dữ liệu | File gốc sai thứ tự + dòng trùng → mô hình nhìn trộm đáp án. Sắp theo `order_id`, bỏ 176.103 dòng, chia theo học sinh 60/20/20, đồ thị chỉ từ train. | 1m20 | [`YEU_CAU.md#L99-L107`](../YEU_CAU.md#L99-L107), [`docs/GIAI_THICH_GKT_GRKT.md#L86-L113`](GIAI_THICH_GKT_GRKT.md#L86-L113), [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L164-L209`](GIAI_THICH_LEVEL1_LEVEL2.md#L164-L209) |
| 8 | Cấp 1 — DKT & GKT | DKT = 1 vector LSTM; GKT = 1 vector/khái niệm + lan truyền qua A. Ablation: Transition / Zero / Shuffled (`Identity ≡ Zero` do ghi đè nút hiện tại). | 1m25 | [`docs/GIAI_THICH_GKT_GRKT.md#L114-L234`](GIAI_THICH_GKT_GRKT.md#L114-L234), [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L210-L283`](GIAI_THICH_LEVEL1_LEVEL2.md#L210-L283) |
| 9 | Cấp 2 — GRKT | 4 pha: truy xuất → dự đoán → củng cố → học & quên theo $\Delta t$. 2 đồ thị (liên quan, tiên quyết). Sửa K-fold rò rỉ, đồ thị từ train, chặn $\Delta t \le 240$ phút. | 1m25 | [`docs/GIAI_THICH_GKT_GRKT.md#L284-L542`](GIAI_THICH_GKT_GRKT.md#L284-L542), [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L499-L641`](GIAI_THICH_LEVEL1_LEVEL2.md#L499-L641) |
| 10 | Đánh giá | AUC chính, Accuracy, NLL; 3 seed; paired t-test; tắt đồ thị khi test; calibration; quỹ đạo năng lực + 10 ca giải thích. | 50s | [`YEU_CAU.md#L110-L136`](../YEU_CAU.md#L110-L136), [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L284-L334`](GIAI_THICH_LEVEL1_LEVEL2.md#L284-L334) |

### Thành viên 3 (Võ Nguyễn Lê Hoàng) — Kết quả định lượng & giải thích (~5 phút)

| # | Slide | Ý chính | ~ | Tham chiếu MD hỗ trợ nói |
| :---: | :--- | :--- | :---: | :--- |
| 11 | Kết quả Cấp 1 | DKT `0.7608` > GKT-Transition `0.7358` > Shuffled `0.7290` > Zero `0.7183`. Transition > Zero ($p=0.009$) nhưng $\approx$ Shuffled ($p=0.19$). | 1m15 | [`results/level1_out/report_summary.md#L41-L87`](../results/level1_out/report_summary.md#L41-L87), [`README.md#L44-L60`](../README.md#L44-L60) |
| 12 | Tắt đồ thị khi suy luận | Đặt $A := 0$ khi test: Transition giảm `0.029`, Shuffled giảm `0.022`, Zero không đổi → mô hình có dùng cạnh, nhưng cạnh ngẫu nhiên cũng cho hiệu ứng gần bằng. | 1m15 | [`results/level1_out/report_summary.md#L97-L106`](../results/level1_out/report_summary.md#L97-L106), [`docs/GIAI_THICH_GKT_GRKT.md#L264-L281`](GIAI_THICH_GKT_GRKT.md#L264-L281) |
| 13 | Kết quả Cấp 2 | GRKT thắng cả 2 tập: ASSIST `0.7691` (DKT `0.7608`), Junyi `0.7896` (DKT `0.7501`). GRKT − GRKT-zero = `+0.014` (3 seed, $p<0.001$). | 1m15 | [`results/level2_moderate/report_summary.md#L64-L89`](../results/level2_moderate/report_summary.md#L64-L89), [`results/level2_moderate/report_summary.md#L153-L168`](../results/level2_moderate/report_summary.md#L153-L168) |
| 14 | Năng lực & giải thích | Hiện tượng quên thấy rõ ở ASSIST ($-0.31$), Junyi không thấy (88% $\Delta t=0$). Tiên quyết chưa rõ. Calibration `ECE < 0.04`. Tóm tắt 10 ca + dashboard. | 1m15 | [`results/level2_moderate/report_summary.md#L90-L152`](../results/level2_moderate/report_summary.md#L90-L152), [`results/level1_out/report_summary.md#L88-L96`](../results/level1_out/report_summary.md#L88-L96) |

### Thành viên 4 (Nguyễn Hoàng Việt) — Minh họa trực quan, kết luận & demo (~5 phút)

| # | Slide | Ý chính | ~ | Tham chiếu MD hỗ trợ nói |
| :---: | :--- | :--- | :---: | :--- |
| 15 | Minh họa Cấp 1 | Giải thích biểu đồ 10 ca (độ nhạy khi lật 1 bước, bỏ 1 bước, tắt đồ thị) và quỹ đạo 199 bước của một học sinh cụ thể. | 1m20 | [`results/level1_out/cases.md#L1-L155`](../results/level1_out/cases.md#L1-L155), [`results/level1_out/report_summary.md#L107-L123`](../results/level1_out/report_summary.md#L107-L123) |
| 16 | Minh họa Cấp 2 | So sánh trực quan quỹ đạo xác suất và mức nắm vững theo từng bước của GRKT trên ASSISTments 2009 và Junyi Academy. | 1m20 | [`results/level2_moderate/report_summary.md#L169-L185`](../results/level2_moderate/report_summary.md#L169-L185), [`docs/GIAI_THICH_LEVEL1_LEVEL2.md#L686-L747`](GIAI_THICH_LEVEL1_LEVEL2.md#L686-L747) |
| 17 | Kết luận | Cấp 1: thêm đồ thị chưa đủ; Cấp 2: phân biệt loại quan hệ + thời gian mới vượt DKT; dữ liệu sạch là nền tảng. Chốt thông điệp chính. | 1m10 | [`results/level2_moderate/report_summary.md#L207-L221`](../results/level2_moderate/report_summary.md#L207-L221), [`README.md#L61-L77`](../README.md#L61-L77) |
| 18 | Cảm ơn & Demo/Hỏi đáp | Tổng kết repo, mở demo nhanh (nếu cần) và mời thầy/cô đặt câu hỏi vấn đáp. | 1m10 | [`README.md#L78-L112`](../README.md#L78-L112), [`results/level1_out/report_summary.md#L137-L162`](../results/level1_out/report_summary.md#L137-L162) |

---

## Câu hỏi có thể gặp (phân công trả lời & tài liệu tra nhanh)

| Câu hỏi | Trả lời ngắn | Người | Tham chiếu MD |
| :--- | :--- | :---: | :--- |
| Vì sao cần làm sạch `order_id` và bỏ dòng trùng? | File gốc xếp theo kỹ năng và lặp dòng câu nhiều kỹ năng → lộ đáp án tương lai. | 1 / 2 | [`docs/GIAI_THICH_GKT_GRKT.md#L86-L113`](GIAI_THICH_GKT_GRKT.md#L86-L113) |
| Sao AUC thấp hơn bài báo / bản cũ? | Đã sửa rò rỉ thứ tự + dòng trùng; bản cũ AUC cao ảo. | 2 | [`results/level1_out/report_summary.md#L163-L175`](../results/level1_out/report_summary.md#L163-L175) |
| Identity khác Zero thế nào? | Không khác: code GKT ghi đè nút hiện tại nên cạnh tự nối bị bỏ. | 2 | [`docs/GIAI_THICH_GKT_GRKT.md#L114-L145`](GIAI_THICH_GKT_GRKT.md#L114-L145) |
| Đồ thị thật $\approx$ xáo trộn nghĩa là gì? | Ở GKT đơn giản, lợi ích đến từ việc có hàng xóm để lan truyền, chưa từ đúng quan hệ. | 3 | [`results/level1_out/report_summary.md#L76-L87`](../results/level1_out/report_summary.md#L76-L87) |
| Tại sao GRKT thắng được DKT? | Tách riêng đồ thị liên quan & tiên quyết, cộng thêm cơ chế quên theo $\Delta t$. | 3 / 4 | [`docs/GIAI_THICH_GKT_GRKT.md#L609-L629`](GIAI_THICH_GKT_GRKT.md#L609-L629) |
| Junyi có đại diện toàn bộ không? | Chỉ tập con 4% học sinh, 1 seed; dùng để đối chứng trên tập thứ 2 chứ không suy rộng quá mức. | 4 | [`results/level2_moderate/report_summary.md#L214-L221`](../results/level2_moderate/report_summary.md#L214-L221) |
