# End-to-End Multimodal Visual Search & Real-Time Personalized Fashion Recommendation System on Lakehouse Architecture

> **Đồ án Liên môn:** Computer Vision $\times$ Big Data $\times$ Recommendation Systems  
> **Dataset cốt lõi:** H&M Personalized Fashion Recommendations (`105.542` sản phẩm, `1,37` triệu khách hàng, `31,79` triệu giao dịch) + Fashionpedia (`46.781` ảnh thời trang đường phố) + Tập ảnh thực tế Việt Nam (VN Streetwear Evaluation Set).  
> **Triết lý thiết kế:** *Baseline-first $\rightarrow$ Đo lường nghiêm ngặt (Zero Temporal Leakage) $\rightarrow$ Nâng cấp qua các cổng quyết định (Decision Gates).*

---

## 1. Tiến Độ & Kết Quả Thực Nghiệm Hiện Tại (Verified Metrics)

Toàn bộ phần nền tảng dữ liệu (`WP-0` $\rightarrow$ `WP-1`), nhánh nghiên cứu **Computer Vision (`WP-1` & `WP-2` — 100% DONE)** và nhánh **Offline RecSys (`WP-3` & `WP-4` — 100% DONE)** đã hoàn tất và qua nghiệm thu độc lập (**`82/82` unit tests PASS**).

| Phân hệ / Work Package | Trạng thái | Chỉ số thực nghiệm đã kiểm chứng (`reports/tables/`) |
| :--- | :---: | :--- |
| **Lakehouse Bronze/Silver (`WP-1`)** | ✅ **DONE** | Ingest `31,79M` giao dịch CSV (`3,48 GB`) $\rightarrow$ Delta Silver (`444,50 MB`, **nén `8,01×`**; bảng `transactions` nén **`12,57×`**). |
| **CV Detector `YOLO11m` (`WP-2`)** | ✅ **DONE** | `GATE-CV-2` PASSED: ONNX FP16 **`mAP@50 = 0.8481`** (**`+36.30 pp`** vs Zero-shot `YOLO-World` `0.4852`), `p50 = 21.91 ms`, `44.04 FPS` (RTX 4060). |
| **CV Embedding + Stage 3.5 (`WP-2`)** | ✅ **DONE** | `GATE-CV-1` chốt `Marqo/marqo-fashionSigLIP` (`T2I R@10 = 0.8752`); `GATE-CV-3` Stage 3.5 tăng `I2I P@10(type+colour)` **`+22.57 pp`** (`0.2285 -> 0.4542` Val), ONNX CPU `p95 = 0.75 ms`. |
| **CV Đánh giá 3 Tầng (`TASK-CV-06`)** | ✅ **DONE** *(A+B)* | Full `1.158` ảnh Fashionpedia Val: `YOLO11m ONNX` giảm Miss Rate `57.88% -> 9.38%`, nâng Production **E2E `CatConsistency@10` = `0.8682`** (**`+54.22 pp`** vs `YOLO-World` `0.3259`). Tầng C VN Streetwear sẵn sàng CLI. |
| **Qdrant Vector DB (`TASK-CV-03/REC-06`)** | ✅ **DONE** | `105.099` sản phẩm (`visual_emb 768d` + `two_tower_emb 64d`), HNSW INT8 Rescore 2× đạt **`Recall@10 = 1.0000`**, **`p95 = 2.89 ms`** (RAM `~401 MiB`). |
| **Hybrid RecSys `L0 -> L4` (`WP-3/WP-4`)** | ✅ **DONE** | `L0_age_pop` (`0.008968`) $\rightarrow$ `L1_hybrid` (`0.026948`) $\rightarrow$ `L2_ALS` (`0.017633`) $\rightarrow$ `L3_LightGBM` (`0.032746`) $\rightarrow$ **`L4_expanded_120` Final Test 104 `MAP@12 = 0.033052`** (`+22.65%` vs L1). Two-Tower `id_meta_visual` tăng Unseen Cold-Item `Recall@100` lên **`0.2209`** (`5.69×` Random); $\beta^* = 0.01$. |
| **Big Data Spark Opts & Streaming (`WP-5`)** | 🚧 **IN PROGRESS** | `Batch 5A` (`TASK-BD-04`: 4 thí nghiệm tối ưu Spark) & `Batch 5B` (`TASK-BD-03`: Kafka + Spark Structured Streaming + Redis + Spark JDBC). |
| **Serving FastAPI & Streamlit UI (`WP-6`)** | 🚧 **IN PROGRESS** | `Batch 6A` (`TASK-SRV-01`: FastAPI Full Serving & OLTP PostgreSQL) & `Batch 6B` (`TASK-SRV-02`: Streamlit 4 Tabs & Live Demo). |

---

## 2. Bản Đồ Tài Liệu Dự Án (Documentation Map)

> **Lưu ý quan trọng cho cộng sự khi clone từ GitHub:**  
> Các thư mục `docs/`, `data/`, `models/` và `volumes/` nằm trong [`.gitignore`](.gitignore) để giữ repository nhẹ và tách biệt tài liệu nội bộ / trọng số lớn. Sau khi `git clone`, hãy **tải gói tài liệu (`docs/`) và gói dữ liệu/mô hình cần cho phần việc của bạn từ Google Drive** do nhóm trưởng chia sẻ rồi đặt vào đúng thư mục gốc repo. Khi đã đặt `docs/` vào repo, mọi liên kết tương đối dưới đây sẽ hoạt động trực tiếp trên máy cục bộ.

Nếu bạn là **Thành viên mới** hoặc **AI Agent** tham gia dự án, hãy đọc theo thứ tự bắt buộc:

| Tài liệu | Mục đích | Đối tượng đọc |
| :--- | :--- | :--- |
| **[`AGENTS.md`](AGENTS.md)** | Quy tắc điều phối Multi-Agent, phân quyền thư mục và 8 quy tắc kỹ thuật bất khả xâm phạm. | **Bắt buộc cho mọi người & AI Agent** |
| **[`docs/STATE.md`](docs/STATE.md)** | Trạng thái tiến độ thời gian thực, trạng thái 5 Decision Gates và bảng số liệu đã kiểm chứng. | Tất cả |
| **[`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md)** | Kế hoạch thực thi 6 Work Packages (`WP-0` $\rightarrow$ `WP-6`), tiêu chí nghiệm thu & Decision Gates. | Tất cả |
| **[`docs/DATA_CONTRACTS.md`](docs/DATA_CONTRACTS.md)** | Đặc tả Schema các bảng Delta/Parquet, Qdrant Payload, Redis Keys, Kafka Event, PostgreSQL và REST API. | **Bắt buộc trước khi viết code** |
| **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** | Kiến trúc chi tiết 4 phân hệ: Lakehouse, Computer Vision 3 tầng, Hybrid RecSys, và Real-time Serving. | Tất cả |
| **[`docs/INFRA_AND_COLAB_GUIDE.md`](docs/INFRA_AND_COLAB_GUIDE.md)** | Chiến lược tài nguyên phần cứng (GPU/RAM/Colab) và chính sách bật/tắt Docker On-Demand. | Backend & Big Data |
| **[`docs/HANDOFF.md`](docs/HANDOFF.md)** | Nhật ký bàn giao công việc giữa các phiên làm việc. | Tất cả |

---

## 3. Cấu Trúc Thư Mục Codebase (Repository Structure)

```text
fashion-lakehouse-recsys/
├── AGENTS.md                        # Quy chuẩn điều phối Multi-Agent & 8 quy tắc vàng (Đọc đầu tiên)
├── README.md                        # Tổng quan dự án, kết quả kiểm chứng & hướng dẫn thiết lập
├── docker-compose.yml               # Hạ tầng Docker (PostgreSQL 16, Qdrant, Redis, Kafka KRaft, Kafka-UI, MinIO opt)
├── pyproject.toml                   # Quản lý package, dependencies & cấu hình pytest/ruff
├── requirements.txt                 # Thư viện Python cho máy local (Windows / Linux / macOS)
├── requirements-colab.txt           # Thư viện tinh gọn cho job huấn luyện trên Colab Pro+
├── .env.example                     # Biến môi trường mẫu (copy thành .env khi chạy local)
│
├── configs/                         # CẤU HÌNH HỆ THỐNG TẬP TRUNG
│   ├── paths.yaml                   # Đường dẫn dữ liệu, lakehouse, models, reports
│   ├── class_mapping.yaml           # Ánh xạ 46 lớp Fashionpedia -> 12 lớp YOLO -> H&M + luật phối đồ
│   ├── spark_config.yaml            # Cấu hình PySpark + Delta Lake + Kafka Streaming
│   └── model_config.yaml            # Siêu tham số CV, ALS, LightGBM L4, Two-Tower & beta=0.01
│
├── sql/                             # SCHEMA CƠ SỞ DỮ LIỆU OLTP
│   └── init_postgres.sql            # Khởi tạo 4 bảng ACID PostgreSQL (app_users, app_cart_items, app_orders, app_order_items)
│
├── src/                             # MÃ NGUỒN PYTHON CỐT LÕI
│   ├── utils/                       # Config loader, normalize article_id (10-char), week_num, seed
│   ├── contracts/                   # Dataclass/Pydantic schemas cho Kafka, Qdrant, FastAPI
│   ├── metrics/                     # Hàm đo lường chuẩn (MAP@12, Recall@K, nDCG@10, CatConsistency, Kappa)
│   ├── cv/                          # Detector YOLO11m, FashionSigLIP Embedder, Stage 2.5/3.5 Head, Qdrant, Eval 3 tầng
│   ├── recsys/                      # Baselines L0/L1, Candidate Features GPU, LightGBM L3/L4, Two-Tower ONNX
│   ├── streaming/                   # Kafka Event Simulator & Producer (WP-5)
│   ├── backend/                     # FastAPI Serving Engine & E-Commerce OLTP API (WP-6)
│   └── frontend/                    # Giao diện Streamlit 4 Tabs + Sidebar Auth/Cart/Orders (WP-6)
│
├── spark_jobs/                      # PIPELINE BIG DATA (PYSPARK 3.5.3 + DELTA LAKE 3.2.1)
│   ├── spark_session.py             # Khởi tạo SparkSession chuẩn với Delta Lake, AQE & Kafka/JDBC
│   ├── batch/                       # Batch Jobs (b0_ingest -> b5_als_model)
│   ├── streaming/                   # Spark Structured Streaming (s1_stream_processor)
│   └── experiments/                 # 4 thí nghiệm tối ưu hóa Apache Spark (WP-5)
│
├── scripts/                         # SCRIPTS TIỆN ÍCH, BENCHMARK & KIỂM ĐỊNH HẠ TẦNG
├── colab/                           # NOTEBOOK HUẤN LUYỆN COLAB PRO+ (YOLO11m 60 epochs)
├── tests/                           # 82+ UNIT TESTS, REGRESSION TESTS & MARKDOWN LINK CHECKS
├── reports/                         # BẢNG SỐ LIỆU JSON & BIỂU ĐỒ CÔNG BỐ (Đã commit lên GitHub)
│   ├── figures/
│   └── tables/
│
├── docs/                            # [Gitignored] Tài liệu nội bộ & kế hoạch bàn giao (tải từ Google Drive)
├── data/                            # [Gitignored] Raw CSV/Images & Delta Lakehouse (tải phần cần thiết từ Drive)
├── models/                          # [Gitignored] Trọng số .onnx/.pt/.txt (2 file .meta.json đã commit sẵn)
└── volumes/                         # [Gitignored] Dữ liệu persistent của PostgreSQL, Redis, Kafka
```

---

## 4. Hướng Dẫn Cài Đặt & Khởi Động Nhanh (Cho Thành Viên Nhóm)

> **Mẹo chống lỗi trên Windows:** Khi clone repository, hãy đặt trong đường dẫn **KHÔNG có khoảng trắng và KHÔNG có dấu phẩy** (ví dụ `C:\dev\fashion-lakehouse\`) để tránh lỗi script shell của PySpark trên Windows.

### Bước 1: Clone repo, tạo môi trường ảo & cài thư viện
```bash
# 1. Clone dự án và tạo biến môi trường cục bộ
git clone <URL_REPO_GITHUB>
cd fashion-lakehouse-recsys
cp .env.example .env      # Trên Windows PowerShell: Copy-Item .env.example .env

# 2. Tạo môi trường ảo Python (khuyến nghị Python 3.11 hoặc 3.12)
python -m venv .venv
# Kích hoạt trên Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Kích hoạt trên Linux / macOS / WSL2: source .venv/bin/activate

# (Tùy chọn nếu máy đã cài sẵn PyTorch CUDA global và muốn kế thừa: dùng cờ --system-site-packages)

# 3. Cài đặt dependencies
pip install -r requirements.txt
# Lưu ý: Nếu máy có GPU NVIDIA CUDA 12.1 (cho phần Backend AI / CV), cài PyTorch CUDA & onnxruntime-gpu trước khi cài requirements.
```

### Bước 2: Giải nén tài liệu & dữ liệu từ Google Drive
Đặt các gói tải từ Google Drive do nhóm trưởng gửi vào đúng vị trí tương đối từ thư mục gốc repo:
* `docs/` (tài liệu đặc tả và kế hoạch giao việc chi tiết của từng thành viên).
* `data/lakehouse/...` và/hoặc `models/...` (chỉ cần tải đúng gói dành cho phần việc của bạn — xem hướng dẫn phân gói của nhóm trưởng).

### Bước 3: Chạy bộ Unit Tests xác minh nền tảng
```bash
# Chạy toàn bộ unit tests & kiểm tra link Markdown (chạy offline, không cần Docker hay GPU)
python -m unittest discover -s tests -v
```
*(Kết quả chuẩn trước khi bắt đầu code `WP-5`/`WP-6`: toàn bộ test hiện có phải **PASS 100%**).*

### Bước 4: Khởi động Hạ tầng Docker (Chính sách On-Demand tiết kiệm RAM)
Không cần bật Docker 24/7 khi chỉ đang viết code hoặc chạy unit tests. Chỉ bật đúng các service cần cho phần việc của bạn:

```bash
# Chỉ bật nhóm Big Data Streaming (cho WP-5 Batch 5B):
docker compose up -d kafka kafka-ui redis postgres

# Chỉ bật Qdrant (cho test Visual Search / Vector DB):
docker compose up -d qdrant

# Bật đầy đủ 5 dịch vụ khi chạy Demo Full-Stack (WP-6):
docker compose up -d

# Tắt tạm thời khi không dùng (giữ nguyên 100% dữ liệu trong volumes/):
docker compose stop
```

* **PostgreSQL 16 (ACID OLTP):** `localhost:5432` (DB: `fashion_app`, user: `fashion_user`)
* **Qdrant Dashboard:** `http://localhost:6333/dashboard` (gRPC: `6334`)
* **Redis:** `localhost:6379`
* **Kafka KRaft:** `localhost:9092` (host) / `kafka:29092` (container) — **Kafka UI:** `http://localhost:8080`
* *(Tùy chọn)* **MinIO S3:** `docker compose --profile s3 up -d` (`http://localhost:9001`)

---

## 5. Quy Ước Làm Việc Nhóm Trên GitHub (Team Workflow)

1. **Mỗi thành viên tạo nhánh riêng từ `main`** theo đúng phần việc được giao:
   * `feat/wp5-bigdata-streaming` (Thành viên 1 — `WP-5`: Spark Experiments + Kafka/Spark Streaming + JDBC)
   * `feat/wp6-backend-serving` (Thành viên 2 — `WP-6`: FastAPI Full Serving & E-Commerce OLTP API)
   * `feat/wp6-frontend-streamlit` (Thành viên 3 — `WP-6`: Streamlit 4 Tabs & Live Demo UI)
2. **Không sửa chéo phạm vi thư mục** của thành viên khác và không sửa các module `WP-0` $\rightarrow$ `WP-4` đã nghiệm thu (trừ khi đã thống nhất với Lead).
3. **Không commit file nặng** (`data/`, `models/*.pt|*.onnx|*.txt`, `volumes/`, `.env`) và luôn kiểm tra `git status` trước khi push.
4. **Không bịa số liệu (`Zero Hallucinated Metrics`):** Mọi kết quả benchmark phải xuất từ code chạy thực tế kèm `seed`, `timestamp_utc`, và cấu hình phần cứng thực thi.
5. **Chạy `python -m unittest discover -s tests -v` PASS 100%** trước khi mở Pull Request về `main`.
