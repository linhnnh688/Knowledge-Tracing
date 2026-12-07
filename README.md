# Knowledge Tracing bằng học máy trên đồ thị — tái lập GKT và GRKT

Đồ án *Project 02 — Theo dõi tri thức người học bằng học máy trên đồ thị*.

Repo chạy lại và kiểm tra hai mô hình đồ thị:

- **GKT** — *Graph-based Knowledge Tracing* (Nakagawa và cộng sự, 2019).
- **GRKT** — *Graph-based Reasonable Knowledge Tracing* (Cui và cộng sự, KDD 2024).

Mô hình so sánh không dùng đồ thị: **DKT** (LSTM).

Mọi mô hình dùng chung cách chống rò rỉ dữ liệu:

- Chia train / val / test theo người học.
- Đồ thị chỉ dựng từ tập train.
- Chuỗi làm bài được sắp theo `order_id`.
- Gộp các dòng trùng của câu nhiều khái niệm trên ASSISTments 2009 (bản tiền xử lý `order-dedup-v1`).

## Cấu trúc thư mục

```
.
├── GKT/                 Mã GKT (upstream, đã sửa) + dữ liệu ASSISTments 2009 (GKT/data/)
├── GRKT/                Mã GRKT của tác giả (upstream)
├── level1/              Cấp độ 1: dữ liệu, huấn luyện DKT/GKT, giải thích, dashboard
├── level2/              Cấp độ 2: dữ liệu Junyi, đồ thị từ train, GRKT, quỹ đạo năng lực, calibration
├── kaggle_level1_full.ipynb   Notebook Cấp độ 1 cho Kaggle (chưa chạy, không có output)
├── kaggle_level2_full.ipynb   Notebook Cấp độ 2 cho Kaggle (chưa chạy, không có output)
├── results/
│   ├── level1_out/      Kết quả Cấp độ 1 + kaggle_level1_executed.ipynb (bản đã chạy)
│   └── level2_moderate/ Kết quả Cấp độ 2 + kaggle_level2_executed.ipynb (bản đã chạy)
├── docs/                Tài liệu giải thích lý thuyết, mã nguồn, notebook và kế hoạch thuyết trình
├── YEU_CAU.md           Yêu cầu đồ án (diễn giải từ đề gốc)
├── Project02_Knowledge_Tracing.pdf   Đề gốc
└── requirements.txt
```

Mỗi thư mục kết quả có:

- bảng chỉ số (`tables/` hoặc `*_metrics.csv`) và checkpoint của mọi lần chạy;
- `split.json` (cách chia dữ liệu) và `leak_report.txt` (kiểm tra rò rỉ);
- `run_config.json` (cấu hình đã khoá) và `report_summary.md` (báo cáo sinh tự động).

## Kết quả chính

Số liệu trên tập test, lấy từ `results/`. Kiểm định thống kê đầy đủ ở
`results/level1_out/tables/paired_tests.csv` và `results/level2_moderate/assist2009/multiseed_paired.csv`.

**Cấp độ 1 — ASSISTments 2009, 3 seed (mean ± std)**

| Mô hình | AUC | ACC | NLL |
|---|---|---|---|
| **DKT** | **0,7608 ± 0,0005** | **0,7228 ± 0,0007** | **0,5500 ± 0,0004** |
| GKT-Transition | 0,7358 ± 0,0010 | 0,7081 ± 0,0009 | 0,5720 ± 0,0002 |
| GKT-Shuffled | 0,7290 ± 0,0045 | 0,7069 ± 0,0025 | 0,5764 ± 0,0030 |
| GKT-Zero | 0,7183 ± 0,0027 | 0,6952 ± 0,0037 | 0,5833 ± 0,0027 |

- DKT tốt hơn mọi bản GKT: hơn GKT-Transition +0,0250 AUC (p = 0,001).
- Có đồ thị tốt hơn bỏ hết cạnh: Transition − Zero = +0,0175 (p = 0,009).
- Đồ thị thật chưa hơn đồ thị xáo cạnh: Transition − Shuffled = +0,0068 (p = 0,19, chưa có ý nghĩa).
- Tắt đồ thị lúc test ($A := 0$): GKT-Transition giảm 0,029 AUC, GKT-Shuffled giảm 0,022. Mô hình có dùng
  cạnh, nhưng cạnh ngẫu nhiên cũng giúp gần bằng.

**Cấp độ 2 — GRKT (seed 42; riêng GRKT trên ASSISTments là 3 seed)**

| Mô hình | ASSISTments 2009 AUC | Junyi (tập con 3.000 người) AUC |
|---|---|---|
| **GRKT-train** | **0,7694 ± 0,0006** | **0,7896** |
| DKT | 0,7608 | 0,7501 |
| GRKT-zero (bỏ đồ thị) | 0,7551 ± 0,0011 | — |
| GKT-Transition | 0,7325 | 0,7202 |
| GKT-Zero | 0,7233 | 0,7225 |

- GRKT tốt nhất trên cả hai tập.
- Đồ thị giúp GRKT thêm +0,0143 AUC, đúng ở cả 3 seed (p < 0,001). Bỏ đồ thị thì GRKT thua DKT.
- Junyi chỉ là tập con (4% người học) và chạy 1 seed, nên không suy rộng cho toàn bộ Junyi.

## Chạy lại

```bash
pip install -r requirements.txt
```

Thực nghiệm đầy đủ chạy trên Kaggle (GPU T4). Notebook tự clone repo và tải dữ liệu Git LFS.

**Cấp độ 1:** mở `kaggle_level1_full.ipynb`, đặt `QUICK_RUN = False`. Để ra đúng số trong báo cáo, dùng
cấu hình của bản đã chạy (`results/level1_out/kaggle_level1_executed.ipynb`):

- `SEEDS = [42, 123, 456]`
- `ABLATION_MODELS = ["GKT-Transition", "GKT-Zero", "GKT-Shuffled"]`
- `TRAIN_MODELS = ["DKT", *ABLATION_MODELS]`

Cấu hình mặc định của notebook chạy thêm GKT-MHA, GKT-Identity, GKT-ShuffledRow với 5 seed.

**Cấp độ 2:** thêm dataset Junyi Academy
(`junyiacademy/learning-activity-public-dataset-by-junyi-academy`) vào Input, mở
`kaggle_level2_full.ipynb` và chạy với cấu hình mặc định (`JUNYI_MAX_USERS = 3000`,
`SEEDS = [42, 123, 456]`). Kết quả được nén định kỳ thành `level2_moderate_output.zip`. Nếu phiên
Kaggle bị ngắt, gắn file zip này làm Input của phiên mới để chạy tiếp.

**Chạy thử nhanh:** đặt `QUICK_RUN = True` để chạy trên 15 người học (`GKT/data/assistment_test15.csv`).
Số liệu ở chế độ này không dùng cho báo cáo.

Lưu ý: các tệp `.csv` và `.json` lưu bằng Git LFS, cần chạy `git lfs install` trước khi clone.

## Tài liệu

- [`docs/README.md`](docs/README.md): lộ trình đọc về lý thuyết GKT/GRKT, mã `level1/`, `level2/` và từng cell
  của hai notebook.
- [`docs/PRESENTATION_PLAN.md`](docs/PRESENTATION_PLAN.md): phân công và nội dung thuyết trình.
