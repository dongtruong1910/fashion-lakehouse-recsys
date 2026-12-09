# End-to-End Multimodal Visual Search & Real-Time Personalized Fashion Recommendation System on Lakehouse Architecture

> **Đồ án Liên môn:** Computer Vision $\times$ Big Data $\times$ Recommendation Systems  
> **Dataset cốt lõi:** H&M Personalized Fashion Recommendations (`105.542` sản phẩm, `1,37` triệu khách hàng, `31,79` triệu giao dịch) + Fashionpedia (`46.781` ảnh thời trang đường phố) + Tập ảnh thực tế Việt Nam (VN Streetwear Evaluation Set).  
> **Triết lý thiết kế:** *Baseline-first $\rightarrow$ Đo lường nghiêm ngặt (Zero Temporal Leakage) $\rightarrow$ Nâng cấp qua các cổng quyết định (Decision Gates).*

---

## 1. Tiến Độ & Kết Quả Thực Nghiệm (Verified Metrics)

Toàn bộ hệ thống kỹ thuật từ **`WP-0` $\rightarrow$ `WP-6`** (Data Lakehouse Medallion, 4 thí nghiệm tối ưu Spark, Kafka + Spark Structured Streaming + JDBC, **Apache Airflow Orchestration**, Computer Vision 3 tầng Coarse-to-Fine, Hybrid RecSys `L0 -> L4`, FastAPI Full Serving & PostgreSQL 16 ACID OLTP, và Streamlit 4 Tabs UI) đã **hoàn tất 100%** và qua kiểm chứng độc lập (**`115/115` unit tests PASS**, **Airflow `10/10` tasks `success`**, **Live Full-Stack E2E `8/8` PASS** trên Docker + Laptop **RTX 4060 8GB VRAM / 24GB RAM**).

| Phân hệ / Work Package | Trạng thái | Chỉ số thực nghiệm đã kiểm chứng (`reports/tables/`) |
| :--- | :---: | :--- |
| **Lakehouse Bronze/Silver & EDA (`WP-1`)** | ✅ **DONE** | Ingest `31,79M` giao dịch CSV (`3.558,41 MB`) $\rightarrow$ Delta Bronze (`910,62 MB`, `3,91×`) $\rightarrow$ Delta Silver (`444,50 MB`, **nén `8,01×`**; bảng `transactions` nén **`12,57×`** còn `264,63 MB`). EDA: Gini `0.7586`, Top 20% = `79.11%` tx, Online `70.40%`. |
| **CV Detector `YOLO11m` (`WP-2`)** | ✅ **DONE** | `GATE-CV-2` APPROVED: ONNX FP16 **`mAP@50 = 0.8481`** (**`+36.30 pp`** vs Zero-shot `YOLO-World` `0.4852`), `mAP@50:95 = 0.7076`, `p50 = 21.91 ms`, `44.04 FPS` (RTX 4060). |
| **CV Embedding + Stage 3.5 (`WP-2`)** | ✅ **DONE** | `GATE-CV-1` chốt `Marqo/marqo-fashionSigLIP` (`T2I R@10 = 0.8752` Val / `0.8731` Test, skip LoRA); `GATE-CV-3` Stage 2.5/3.5 (`α = 0.7`) tăng `I2I P@10(type+colour)` **`+22.57 pp`** (`0.2285 -> 0.4542` Val, `+22.30 pp` Test), `product_type` Top-1 `86.18%`, ONNX CPU `p95 = 0.75 ms`. |
| **CV Đánh giá 3 Tầng (`TASK-CV-06`)** | ✅ **DONE** *(A+B)* | Full `1.158` ảnh Fashionpedia Val (`3.967` GT boxes $\ge 32\text{ px}$): `YOLO11m ONNX` giảm Miss Rate **`57.88% -> 9.38%`**, nâng Production **E2E `CatConsistency@10` = `0.8682`** (**`+54.22 pp`** vs `YOLO-World` `0.3259`). Tầng C VN Streetwear sẵn sàng CLI & Tab 4 UI. |
| **Qdrant Vector DB (`TASK-CV-03/REC-06`)** | ✅ **DONE** | `105.099` sản phẩm (`visual_emb 768d` + `two_tower_emb 64d`), HNSW INT8 Rescore 2× đạt **`Recall@10 = 1.0000`**, **`p95 = 2.89 ms`** (`visual_emb`) / `3.11 ms` (`two_tower_emb`), RAM `401.4 MiB`. |
| **Hybrid RecSys `L0 -> L4` (`WP-3/WP-4`)** | ✅ **DONE** | Final Test Week `104` `MAP@12`: `L0_age_pop` (`0.008968`) $\rightarrow$ `L1_hybrid` (`0.026948`) $\rightarrow$ `L2_ALS` (`0.017633`) $\rightarrow$ `L3_LightGBM` (`0.032746`) $\rightarrow$ **`L4_expanded_120 = 0.033052`** (`+22.65%` vs L1). Two-Tower `id_meta_visual` tăng Unseen Cold-Item `Recall@100` lên **`0.2209`** (`5.69×` Random); $\beta^* = 0.01$ (`MRR@12 +10.62%`). |
| **Spark Opts & Streaming (`WP-5`)** | ✅ **DONE** | 4 Spark Opts (`31,79M` tx): AQE **`1.28×`** (`200->1` part), Broadcast Join **`3.77×`**, Skew Cap $\le 30$ **`1.08×`** (`-3.13%` pairs), Delta Z-Order **`1.48×`**. Streaming (`2.250` events, `0` mất mát): **`45.68 eps`**, `p50 = 5.37s`, `p95 = 10.11s`, `trend:15m = 1.244` items; Gold $\rightarrow$ Redis `33.555` keys (`15.75 MB`); Spark JDBC `4/4` bảng PostgreSQL. |
| **FastAPI Serving & Streamlit UI (`WP-6`)** | ✅ **DONE** | Official RTX 4060 (`17` REST APIs, `4/4` infra `"ok"`): **`visual-search p95 = 90.33 ms`** (`< 150 ms`), `recommend p95 = 17.44 ms`, `outfit p95 = 8.54 ms`, `events p95 = 4.72 ms`, **`VRAM = 839 MB`** (`<= 1.5 GB`). Streamlit 4 Tabs (Live + Mock Mode) `0` exceptions. |
| **Apache Airflow Orchestration (Big Data)** | ✅ **DONE** | Airflow `2.10.5` (`dags/fashion_lakehouse_dag.py`, `docker-compose.airflow.yml`): **2/2 runs `success`**, **`10/10` tasks xanh lá** (`validate -> [CSV, JDBC] -> Silver -> [EDA, Pop, Cooc, ALS] -> Redis -> Verify`, tổng `160.60s`). |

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
├── docker-compose.airflow.yml       # Stack Apache Airflow 2.10.5 độc lập (cổng 8088, kèm Dockerfile.airflow)
├── dags/                            # APACHE AIRFLOW DAG ĐIỀU PHỐI PIPELINE LAKEHOUSE (10 tasks)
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
│   ├── batch/                       # Batch Jobs (b0_ingest -> b5_als_model, b6_jdbc, b7_sync_gold_to_redis)
│   ├── streaming/                   # Spark Structured Streaming (s1_stream_processor)
│   └── experiments/                 # 4 thí nghiệm tối ưu hóa Apache Spark (WP-5)
│
├── scripts/                         # SCRIPTS TIỆN ÍCH, BENCHMARK & KIỂM ĐỊNH HẠ TẦNG
├── colab/                           # NOTEBOOK HUẤN LUYỆN COLAB PRO+ (YOLO11m 60 epochs & Zero-shot)
├── tests/                           # 115 UNIT TESTS, REGRESSION TESTS & MARKDOWN LINK CHECKS
├── reports/                         # BẢNG SỐ LIỆU JSON & BIỂU ĐỒ CÔNG BỐ (Đã commit lên GitHub)
│   ├── figures/
│   └── tables/
│
├── docs/                            # [Gitignored] Tài liệu nội bộ & nhật ký bàn giao (quản lý bằng kho local)
├── data/                            # [Gitignored] Raw CSV/Images & Delta Lakehouse
├── models/                          # [Gitignored] Trọng số .onnx/.pt/.txt (2 file .meta.json đã commit sẵn)
└── volumes/                         # [Gitignored] Dữ liệu persistent của PostgreSQL, Redis, Kafka
```

---

## 4. Hướng Dẫn Cài Đặt & Khởi Động Nhanh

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

# 3. Cài đặt dependencies
pip install -r requirements.txt
# Lưu ý: Nếu máy có GPU NVIDIA CUDA 12.1 (cho Backend AI / CV), cài PyTorch CUDA & onnxruntime-gpu trước khi cài requirements.
```

### Bước 2: Đặt gói dữ liệu & trọng số mô hình
Đặt các gói dữ liệu và trọng số đã tải về đúng vị trí tương đối từ thư mục gốc repo:
* `data/lakehouse/` (Delta Bronze/Silver/Gold + `gold/item_features_latest.parquet`, `gold/twotower_item_embeddings.parquet`) và `data/raw/hm/images/`.
* `models/` (`yolo11m_fashion_fp16.onnx`, `yolo11m_fashion_best.pt`, `fashion_attr_metric_head.onnx`, `two_tower_user.onnx`, `lgbm_ranker.txt` — 2 file `.meta.json` đã có sẵn trong repo).

### Bước 3: Chạy bộ Unit Tests xác minh toàn hệ thống
```bash
# Chạy toàn bộ 115 unit tests & kiểm tra liên kết Markdown (chạy offline, không cần Docker hay GPU)
python -m unittest discover -s tests -v
```
*(Kết quả chuẩn: **`115/115` tests PASS**, `0` failures, `0` skipped).*

### Bước 4: Khởi động Hạ tầng Docker (Chính sách On-Demand tiết kiệm RAM)
Chỉ bật các dịch vụ cần thiết khi chạy Streaming hoặc Demo Full-Stack, và dừng lại khi không dùng để giữ nguyên 100% dữ liệu trong `volumes/`:

```bash
# Chỉ bật nhóm Big Data Streaming (Kafka + Redis + PostgreSQL):
docker compose up -d kafka kafka-ui redis postgres

# Chỉ bật Qdrant (cho Visual Search / Vector DB):
docker compose up -d qdrant

# Bật đầy đủ 5 dịch vụ khi chạy Demo Full-Stack:
docker compose up -d

# Tắt tạm thời khi không dùng (giữ nguyên dữ liệu trong volumes/):
docker compose stop
```

* **PostgreSQL 16 (ACID OLTP):** `localhost:5432` (DB: `fashion_app`, user: `fashion_user`)
* **Qdrant Dashboard:** `http://localhost:6333/dashboard` (gRPC: `6334`)
* **Redis:** `localhost:6379`
* **Kafka KRaft:** `localhost:9092` (host) / `kafka:29092` (container) — **Kafka UI:** `http://localhost:8080`
* *(Tùy chọn)* **MinIO S3:** `docker compose --profile s3 up -d` (`http://localhost:9001`)

### Bước 5: Chạy Demo Full-Stack (FastAPI + Streamlit + Streaming)
```bash
# 1. (Lần đầu) Đồng bộ Batch Gold -> Redis (33.555 keys, ~13s):
python spark_jobs/batch/b7_sync_gold_to_redis.py

# 2. Khởi chạy FastAPI Serving Engine (chạy 1 worker để giữ VRAM <= 1.5 GB):
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --workers 1

# 3. Khởi chạy giao diện Web Streamlit 4 Tabs (Live Mode kết nối FastAPI hoặc Mock Mode offline):
streamlit run src/frontend/app.py

# 4. (Tùy chọn cho Tab 3 Streaming Monitor) Chạy Spark Structured Streaming & Event Simulator:
python spark_jobs/streaming/s1_stream_processor.py
python src/streaming/event_simulator.py --rate 50 --duration 45
```

---

## 5. Quy Chuẩn Kỹ Thuật & Tái Lập Thực Nghiệm (Engineering Standards)

1. **Không bịa số liệu (`Zero Hallucinated Metrics`):** Mọi kết quả trong báo cáo và bảng trên đều được xuất tự động từ mã nguồn chạy thực tế vào `reports/tables/*.json` kèm `seed=42`, `timestamp_utc` và cấu hình phần cứng.
2. **Chống rò rỉ dữ liệu nghiêm ngặt (`Zero Leakage`):** RecSys phân tách cứng theo lịch tuần neo `2018-09-19` (`Train 100..102` / `Dev 103` / `Final Test 104`, kiểm tra bằng `validate_no_temporal_leakage()`), Two-Tower stacking dùng checkpoint out-of-time `pre100`; CV phân tách theo `product_code` (`0` overlap).
3. **Cô lập kiểm thử (`--smoke-test`):** Mọi pipeline Batch/Streaming/Benchmark đều hỗ trợ cờ `--smoke-test` ghi tách biệt sang `data/lakehouse_smoke/`, không ghi đè dữ liệu chính.
4. **An toàn kho lưu trữ:** Không commit dữ liệu/trọng số nặng (`data/`, `models/*.pt|*.onnx|*.txt`, `volumes/`, `.env`). Mọi thay đổi đều phải vượt qua `python -m unittest discover -s tests -v`.
