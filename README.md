# Multimodal Fashion Visual Search & Real-Time Personalized Recommendation Engine on a Modern Data Lakehouse

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-3.5.3%20%2B%20Delta%203.2.1-E25A1C?logo=apachespark&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ONNX%20FP16-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving%20%2B%20ACID%20OLTP-009688?logo=fastapi&logoColor=white)
![Airflow](https://img.shields.io/badge/Airflow-2.10.5%20DAG-017CEE?logo=apacheairflow&logoColor=white)
![Tests](https://img.shields.io/badge/Unit%20Tests-120%2F120%20Passing-2EA44F)

An end-to-end production-style fashion e-commerce AI platform uniting a **Modern Data Lakehouse & Real-Time Streaming Engine (31.79M transactions)**, a **3-Stage Coarse-to-Fine Street-to-Shop Visual Search Pipeline (105K catalog items)**, and a **Two-Stage Hybrid Recommender (`L0 → L4` with Two-Tower Neural Retrieval & LightGBM)** — engineered to serve live traffic at **`90.33 ms p95`** within **`839 MB` GPU VRAM** on a single RTX 4060 workstation.

> **Engineering Philosophy:** *Baseline-first → Strict Zero-Leakage Chronological & Group Evaluation → Evidence-gated upgrades through 5 quantitative Decision Gates.* Every reported number is reproducible and traceable to verified JSON outputs under [`reports/tables/`](reports/tables/).

---

## Key Results at a Glance

| Domain | Metric / Experiment | Verified Result | Artifact |
| :--- | :--- | :--- | :--- |
| **Lakehouse Storage** | Raw CSV (`3.48 GB`) → Delta Silver (`31.79M` tx) | **`8.01×` overall compression** (`12.57×` on `transactions`: `264.63 MB`) | [`storage_benchmark.json`](reports/tables/storage_benchmark.json) |
| **Apache Spark Opts** | Broadcast Join / Z-Order / AQE / Skew Cap (`31.79M` tx) | **`3.77×`** Join · **`1.48×`** Z-Order · **`1.28×`** AQE · **`1.08×`** Skew Cap | [`spark_optimization_experiments.json`](reports/tables/spark_optimization_experiments.json) |
| **Real-Time & Airflow** | Kafka KRaft + Spark Streaming → Redis + Airflow DAG | **`45.68 eps`** (`0` loss, `1,244` trending items) · **`10/10`** Airflow tasks green | [`streaming_benchmark.json`](reports/tables/streaming_benchmark.json), [`airflow_orchestration_verification.json`](reports/tables/airflow_orchestration_verification.json) |
| **Garment Detection** | Fine-tuned `YOLO11m` ONNX FP16 vs. `YOLO-World` (12 classes) | **`mAP@50 = 84.81%`** (**`+36.30 pp`**), Miss Rate `57.88% → 9.38%`, `44.04 FPS` | [`detector_comparison.json`](reports/tables/detector_comparison.json) |
| **Fine-Grained CV** | Custom 2.22M-param `Multi-Task Attr & Metric Head` (Stage 3.5) | `I2I P@10(type+colour)` **`+22.30 pp`** Test (`21.82% → 44.12%`), **`0.65 ms` CPU** | [`cv_attr_metric_eval.json`](reports/tables/cv_attr_metric_eval.json) |
| **Street-to-Shop E2E** | Full 3-Stage Pipeline on `1,158` Fashionpedia Street Photos | **`CatConsistency@10 = 86.82%`** (**`+54.22 pp`** vs. Zero-shot `32.59%`) | [`cv_3tier_evaluation.json`](reports/tables/cv_3tier_evaluation.json) |
| **Hybrid RecSys (`L0→L4`)** | Final Test Week `104` `MAP@12` (`68,984` active users) | **`0.033052`** (**`+22.65%`** vs. Heuristic L1 `0.026948`) · Cold-Item **`5.69×`** Random | [`recsys_final_comparison.json`](reports/tables/recsys_final_comparison.json), [`two_tower_ablation.json`](reports/tables/two_tower_ablation.json) |
| **Live Serving (RTX 4060)** | FastAPI + Qdrant INT8 + Redis + PostgreSQL 16 ACID | `visual-search` **`90.33 ms p95`** · `recommend` **`17.44 ms p95`** · **`839 MB` VRAM** | [`serving_latency.json`](reports/tables/serving_latency.json) |

---

## System Architecture

```mermaid
flowchart TB
    subgraph BD["1. Big Data Lakehouse, Streaming & Orchestration"]
        AF["Apache Airflow 2.10.5\n10-Task Medallion DAG"]
        CSV["H&M Raw CSVs\n31.79M tx · 1.37M users · 105.5K items"] --> BR["Delta Bronze\nExplicit Schema · 10-char article_id"]
        PG[("PostgreSQL 16 ACID OLTP\nUsers · Cart · Orders")] -- "Spark JDBC" --> BR
        BR --> SV["Delta Silver\ncustomer_idx int32 · partition week_num\n(8.01x compression)"]
        SV --> GD["Delta Gold\nPopularity · Co-occurrence · Spark ALS\nActive-User Features (36.91M rows)"]
        AF -. "Schedule & Verify" .-> BR
        AF -. "Schedule & Verify" .-> GD
        KAFKA["Apache Kafka 3.9.0 KRaft\nTopic: fashion-events"] --> SS["Spark Structured Streaming\n10m Watermark · 15m/1m Window\nIdempotent Sink"]
        SS --> BR
    end

    subgraph CV["2. 3-Stage Coarse-to-Fine Street-to-Shop Visual Search"]
        IMG["Street Photo Query"] --> S1["Stage 1: YOLO11m ONNX FP16 (CUDA)\n12 Garment Classes · mAP@50 = 84.81%"]
        S1 --> S2["Stage 2: Marqo-FashionSigLIP (CUDA)\nFrozen ViT-B/16 · 768d Embedding"]
        S2 --> S25["Stage 2.5: Multi-Task Attr & Metric Head\nONNX CPU · 2.22M params · 0 MB VRAM"]
        S2 --> QD[("Qdrant v1.13.4 Vector DB\n105,099 items · HNSW INT8 Rescore 2x\nvisual_emb 768d + two_tower_emb 64d")]
        S25 --> S35["Stage 3.5: Hierarchical Re-ranker\nTop-50 -> Top-K (alpha=0.7, beta=0.01)"]
        QD --> S35
    end

    subgraph SERVE["3. Hybrid RecSys (L0-L4) & Real-Time Serving"]
        RD[("Redis 7.4 Feature & Session Store\nuser:recent · trend:15m · profiles · cooc")]
        TT["Two-Tower User Encoder\nBranchless ONNX CPU · 0.19 ms p95"]
        LGBM["LightGBM L4 Ranker\nbinary logloss · <=120 cands · 1.82 ms p95"]
        API["FastAPI Backend Engine (:8000)\n17+ REST APIs (AI + Streaming + ACID OLTP)\nvisual-search 90.33 ms p95 · 839 MB VRAM"]
        WEB["Minimalist Web Storefront SPA (HTML/CSS/JS at /)\nAuth · Personalized Feed · Interactive SVG BBox Search\nProduct Detail + Outfit · ACID Cart & Orders"]
        ST["Streamlit 4-Tab Operations Console\nVisual Search · Storefront · Streaming Monitor · Pooled Labeling"]
    end

    GD --> RD
    GD --> QD
    SS --> RD
    API <--> PG
    API <--> QD
    API <--> RD
    API --> TT --> QD
    API --> LGBM
    API <--> S35
    WEB <--> API
    ST <--> API
    API -- "view / click / dwell / cart / purchase" --> KAFKA
```

### Datasets

1. **H&M Personalized Fashion Recommendations (`3,558.41 MB` raw CSV):** `31,788,324` transactions (`2018-09-20` to `2020-09-22`, 105 weekly partitions), `1,371,980` customers, and `105,542` articles (`105,099` with `256×256` images).
2. **Fashionpedia (`3.24 GB`):** `46,781` unconstrained street-style fashion photos (`45,623` train / `1,158` val) mapped from 46 fine-grained categories to 12 standardized garment classes (`4,345` validation bounding boxes).

---

## Subsystems & Verified Benchmarks

### 1. Big Data Lakehouse, Spark Optimizations, Streaming & Airflow

* **Medallion Architecture (`PySpark 3.5.3` + `Delta Lake 3.2.1`):** Explicit `StructType` ingestion preserves 10-character zero-padded `article_id` strings; Silver compresses 64-char hex `customer_id` into `int32` `customer_idx`, partitions by chronological `week_num`, and shrinks storage **8.01× overall** (**12.57×** on `transactions`).
* **Full-Scale Spark Optimization Benchmarks (`31.79M` rows):** Verified Adaptive Query Execution (**`1.28×`**, coalescing `200 → 1` partitions), Broadcast Hash Join vs. Sort-Merge Join (**`3.77×`**), Skew Basket Cap ≤ 30 (**`1.08×`**, cutting `3.13%` combinatorial pair explosion across `1.54M` daily baskets), and Delta `OPTIMIZE ZORDER BY` (**`1.48×`** vs. plain Parquet).
* **Real-Time Speed Layer & Orchestration:** Kafka 3.9.0 KRaft + Spark Structured Streaming (`10m` watermark, `15m/1m` sliding window, poison-pill filtering, idempotent Redis sink via `SET ... NX`) sustains **`45.68 eps`** with `0` dropped events and **`1,244`** live trending items in `trend:15m`. A containerized **Apache Airflow 2.10.5** stack ([`dags/fashion_lakehouse_dag.py`](dags/fashion_lakehouse_dag.py)) orchestrates all **10 batch, JDBC, ALS, and Redis sync tasks** with `10/10` task success.

<p align="center">
  <img src="reports/figures/bigdata_spark_optimizations.png" alt="Apache Spark and Delta Lake Optimization Benchmarks" width="90%">
</p>

---

### 2. 3-Stage Coarse-to-Fine Street-to-Shop Visual Search

* **Stage 1 — Garment Detector (`YOLO11m` ONNX FP16):** Fine-tuned on 45.6K Fashionpedia images across 12 standardized classes ([`configs/class_mapping.yaml`](configs/class_mapping.yaml)). Achieves **`mAP@50 = 84.81%`** (**`+36.30 pp`** over open-vocabulary `YOLO-World` `48.52%`), improves all 12/12 classes (`top`: `19.41% → 85.42%`), drops empty-detection images to **`0.0%`**, and runs at **`44.04 FPS`** (`mean 22.71 ms`, `p50 21.91 ms`) on RTX 4060 CUDA.
* **Stage 2 — Frozen Multimodal Backbone + Qdrant INT8:** Benchmarked 4 zero-shot VLMs (`CLIP ViT-B/32`, `SigLIP-2 Base`, `FashionCLIP`, `Marqo-FashionSigLIP`) on a leak-free `product_code` split (`0` overlap). Selected **`Marqo/marqo-fashionSigLIP`** (`T2I R@10 = 87.52%` Val / `87.31%` Test). Indexed all `105,099` catalog vectors in **Qdrant v1.13.4** using **HNSW + INT8 Scalar Quantization + 2× Rescore**, cutting vector RAM 4× while keeping **`Recall@10 = 1.0000`** at **`2.89 ms p95`**.
* **Stage 2.5 & 3.5 — Custom Multi-Task Fashion Attribute & Metric Learning Head ([`src/cv/attribute_metric_head.py`](src/cv/attribute_metric_head.py)):** A lightweight `2.22M`-parameter Residual Adapter trained in `118.86s` on frozen `768d` embeddings with two parallel heads: (1) hierarchical multi-task attribute classification across 4 attributes (`product_type` 131 classes: **`84.41%` Top-1 / `96.99%` Top-3** Test, `colour`: `74.38%`, `pattern`: `79.76%`, `index_group`: `88.07%`), and (2) `SupCon` + PK-sampled residual metric learning ($\alpha = 0.7$). Running on CPU ONNX in **`0.65 ms`** (`0 MB` VRAM), Stage 3.5 more than doubles fine-grained retrieval accuracy (`I2I P@10(type+colour)`: **`21.82% → 44.12%`**, **`+22.30 pp`** Test) while simultaneously lifting cross-domain Fashionpedia `CatConsistency@10` by **`+13.18 pp`**.
* **End-to-End 3-Tier Street-to-Shop Evaluation:** Across all `1,158` Fashionpedia street photos (`3,967` valid GT boxes $\ge 32\text{ px}$), the production 3-stage pipeline cuts miss rate from `57.88%` to **`9.38%`** and achieves **`CatConsistency@10 = 86.82%`** (**`+54.22 pp`** over zero-shot `YOLO-World` `32.59%`).

<p align="center">
  <img src="reports/figures/cv_3tier_evaluation.png" alt="3-Tier Street-to-Shop Visual Search Evaluation" width="90%">
</p>
<p align="center">
  <img src="reports/figures/cv_attr_metric_tradeoff.png" alt="Multi-Task Attribute and Residual Metric Learning Trade-off" width="85%">
</p>

---

### 3. Hybrid Recommendation Engine (`L0 → L4`) & Cold-Start Neural Retrieval

Strict chronological evaluation anchored on the H&M weekly calendar prevents temporal leakage (`Train: weeks 100–102`, `Dev / Model Selection: week 103`, `Locked Final Holdout: week 104`, out-of-time Two-Tower `pre100` checkpoint for stacking). Active-user filtering constructs `36.91M` candidate-feature rows (`28` cols, `0` NaNs) cleanly within 24 GB RAM.

| Stage | Method | Dev Week `103` `MAP@12` | Final Test Week `104` `MAP@12` | Key Gain |
| :---: | :--- | :---: | :---: | :--- |
| **L0** | Age-Group Time-Decayed Popularity | `0.008153` | `0.008968` | Pure Cold-Start User fallback |
| **L1** | Hybrid Heuristic (Repurchase + Daily Basket Co-occurrence) | `0.026612` | `0.026948` | Strong domain baseline (`GATE-REC-1` bar) |
| **L2** | Spark MLlib Implicit ALS (+ Age-Pop Fallback) | `0.017005` | `0.017633` | Distributed latent candidate source |
| **L3** | LightGBM Ranker (`binary` logloss, 100 cands + Visual Affinity) | `0.031892` | `0.032746` | **`+21.52%`** vs. L1 · Visual Ablation `+0.000321` (TreeSHAP `#8/24`) |
| **L4** | **Two-Tower (`id_meta_visual`) + LightGBM (`L4_expanded_120`)** | **`0.032331`** | **`0.033052`** | **`+22.65%`** vs. L1 · `CandRecall@120 = 0.1626` · `tt_score` TreeSHAP **`#3/24`** |

* **Cold-Start Item Ablation (Two-Tower):** On `2,575` unseen cold-start items (`0` interactions in `weeks ≤ 102`), adding metadata and frozen visual embeddings lifts `Recall@100` from `0.0459` (`id_only`) → `0.1041` (`id_plus_meta`) → **`0.2209` (`id_meta_visual`, `5.69×` random)** using only `487.64 MB` peak training VRAM; the exported branchless User Tower ONNX runs on CPU at **`0.19 ms p95`** with `0 NaN` on empty histories.
* **Personalized Visual Search ($\beta$-Sweep):** Blending Two-Tower affinity at $\beta^* = 0.01$ lifts `MRR@12` by **`+10.62%`** (`0.6336 → 0.7009`) and `HitRate@12` (`93.60% → 95.25%`) without degrading visual similarity (`Cosine@12 = 0.9336`).
* **Full-Catalog Inference Verification:** Verified end-to-end Week `105` prediction generation for all **`1,371,980` H&M customers** in `641.87s` (`0` NaNs, `exact_customer_id_match = true`, `610,150` unique prediction lists).

<p align="center">
  <img src="reports/figures/recsys_progression_l0_to_l4.png" alt="RecSys Progression L0 to L4 and Beta Personalization Sweep" width="90%">
</p>
<p align="center">
  <img src="reports/figures/two_tower_cold_start_ablation.png" alt="Two-Tower Cold-Start Item Ablation" width="85%">
</p>

---

### 4. Real-Time Serving, ACID OLTP & Dual Web Interfaces

* **FastAPI Serving Engine ([`src/backend/main.py`](src/backend/main.py)):** Exposes 17+ REST endpoints separating `/health` (liveness) and `/ready` (real connectivity checks across PostgreSQL, Qdrant, Redis, Kafka, and all 5 AI models). Supports full ACID e-commerce transactions (`/auth`, `/products`, `/cart`, `PATCH /cart/items/{article_id}`, atomic `/orders` checkout that simultaneously emits Kafka `purchase` events) alongside real-time AI endpoints (`/visual-search`, `/recommend/{customer_id}` with Shopee-style `demote_purchased=true`, `/outfit/{article_id}`, `/events`).
* **Hardware Efficiency (RTX 4060 Official Benchmark, 30 reqs/endpoint, 4/4 infra live):**
  * `POST /api/v1/visual-search`: **`90.33 ms p95`** (`mean 61.44 ms`, `p50 52.81 ms`, target `< 150 ms`)
  * `GET /api/v1/recommend/{customer_id}`: **`17.44 ms p95`**
  * `GET /api/v1/outfit/{article_id}`: **`8.54 ms p95`**
  * `POST /api/v1/events`: **`4.72 ms p95`**
  * **Live Memory Footprint:** **`839.0 MB` GPU VRAM** (budget `≤ 1.5 GB`), `2.91 GB` process RSS.
* **Dual Web Frontends:**
  1. **Minimalist Editorial Web Storefront SPA ([`src/frontend_web/`](src/frontend_web/), served at `GET /`):** Pure HTML/CSS/JS storefront featuring dedicated Sign-in/Register, personalized `For You` feed, **Image-Only Visual Search with interactive SVG bounding boxes** rendered directly from YOLO11m detections, product detail pages with live `click`/`dwell_time_ms` telemetry and complementary outfit matching, ACID cart management, and order history.
  2. **Streamlit 4-Tab Operations Console ([`src/frontend/app.py`](src/frontend/app.py)):** Visual Search & Smart Outfit, Real-Time Storefront, Live Lakehouse & Kafka Streaming Monitor, and Blind Pooled Labeling UI (`nDCG@10` + Cohen's Kappa).

---

## Engineering Rigor: 5 Evidence-Based Decision Gates

Rather than blindly training complex models, every major architectural upgrade was gated on held-out Dev metrics:

| Gate | Engineering Question | Dev Evidence | Final Decision |
| :---: | :--- | :--- | :--- |
| **`GATE-CV-1`** | Fine-tune VLM backbone with LoRA? | Zero-shot `Marqo-FashionSigLIP` achieved `T2I R@10 = 87.52%` (`>> 35%` trigger) | **SKIPPED** — Preserved zero-shot generalization & avoided studio overfitting |
| **`GATE-CV-2`** | Fine-tune `YOLO11m` on Fashionpedia? | `YOLO-World` `mAP@50 = 48.52%` (`top = 19.41%`) → `YOLO11m ONNX FP16` **`84.81%`**, `p50 = 21.91 ms` | **APPROVED** — Deployed `ONNX FP16` to production |
| **`GATE-CV-3`** | Deploy custom Stage 3.5 Attribute & Metric Head? | Val `I2I P@10(tc)` **`+22.57 pp`**, Fashionpedia OOD **`+13.18 pp`**, CPU `0.65 ms` | **INTEGRATED** ($\alpha = 0.7$) |
| **`GATE-REC-1`** | Does LightGBM beat Heuristic L1? | `L3_binary_logloss` Dev `MAP@12 = 0.031892` (**`+19.84%`** vs. L1, outperforming `lambdarank`) | **LOCKED** as Core Ranker |
| **`GATE-REC-2`** | Keep Two-Tower in production retrieval? | Cold-Item `R@100 = 22.09%` (`5.69×` Random); Merged Cold `+5.81 pp`; Final `MAP@12 = 0.033052` | **INTEGRATED** (`id_meta_visual` in Qdrant + L4 Ranker) |

---

## Repository Structure

```text
.
├── docker-compose.yml              # Core infra: PostgreSQL 16, Qdrant, Redis, Kafka KRaft, Kafka-UI, MinIO (opt)
├── docker-compose.airflow.yml      # Standalone Apache Airflow 2.10.5 stack (port 8088) + Dockerfile.airflow
├── dags/                           # Apache Airflow 10-task Medallion Lakehouse DAG
├── configs/                        # Centralized YAML configs (paths, 12-class mapping, Spark, models)
├── sql/                            # PostgreSQL 16 ACID OLTP schema (users, cart, orders, order_items)
├── spark_jobs/
│   ├── spark_session.py            # Delta Lake 3.2.1 + AQE + Kafka/JDBC SparkSession factory
│   ├── batch/                      # Medallion ETL (Bronze -> Silver -> Gold, ALS, Spark JDBC, Redis sync)
│   ├── streaming/                  # Spark Structured Streaming Kafka -> Delta Bronze + Idempotent Redis Sink
│   └── experiments/                # 4 quantitative Apache Spark & Delta optimization benchmarks
├── src/
│   ├── contracts/                  # Strict Pydantic / Dataclass schemas (Kafka, Qdrant, REST API)
│   ├── cv/                         # YOLO11m ONNX, FashionSigLIP, Stage 2.5/3.5 Head, Qdrant indexer, 3-Tier Eval
│   ├── recsys/                     # L0/L1 Baselines, GPU visual features, LightGBM L3/L4, Two-Tower ONNX
│   ├── streaming/                  # Kafka KRaft event replay simulator & producer
│   ├── backend/                    # FastAPI real-time serving engine & ACID OLTP API
│   ├── frontend_web/               # Minimalist HTML/CSS/JS Web Storefront SPA (mounted at GET /)
│   ├── frontend/                   # Streamlit 4-tab operations & demo console
│   ├── metrics/                    # Standardized MAP@12, Recall@K, nDCG@10, CatConsistency, Cohen's Kappa
│   └── utils/                      # 10-char article_id normalization, anchored week_num, leakage guards
├── scripts/                        # Infra verification, serving benchmarks, ONNX sidecars, Kaggle submission
├── colab/                          # Reproducible Colab GPU training notebooks (YOLO11m & VLM benchmark)
├── tests/                          # 120 offline unit, contract, regression & Markdown link tests
└── reports/                        # Committed JSON benchmark logs & publication-grade figures
    ├── figures/
    └── tables/
```

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/dongtruong1910/fashion-lakehouse-recsys.git
cd fashion-lakehouse-recsys
cp .env.example .env            # PowerShell: Copy-Item .env.example .env

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
# Optional GPU acceleration: install PyTorch CUDA 12.1 & onnxruntime-gpu matching your CUDA runtime
```

### 2. Verify Codebase Offline (120 Unit Tests)
No Docker containers, GPU, or external datasets are required to run the full offline verification suite:
```bash
SKIP_MODEL_LOAD=1 python -m unittest discover -s tests -v
# Expected: Ran 120 tests — OK (0 failures, 0 skipped)
```

### 3. Launch Containerized Infrastructure (On-Demand)
```bash
# Start full serving + streaming stack (PostgreSQL 16, Qdrant, Redis, Kafka KRaft, Kafka-UI)
docker compose up -d

# Optional: start Apache Airflow 2.10.5 UI on http://localhost:8088 (admin / admin)
docker compose -f docker-compose.yml -f docker-compose.airflow.yml up -d airflow postgres redis

# Stop services cleanly while preserving persistent volumes
docker compose stop
```

* **Web Storefront SPA & FastAPI Docs:** `http://localhost:8000/` & `http://localhost:8000/docs`
* **Qdrant Dashboard:** `http://localhost:6333/dashboard`
* **Kafka UI:** `http://localhost:8080`
* **Apache Airflow UI:** `http://localhost:8088`

### 4. Run Live Serving & Streaming Demo
*(Requires prepared Lakehouse Delta tables under `data/lakehouse/` and trained weights under `models/`; `.meta.json` ONNX sidecars are already tracked in the repo.)*

```bash
# 1. Sync Gold batch features & co-occurrence tables to Redis (33,555 keys, ~13s)
python spark_jobs/batch/b7_sync_gold_to_redis.py

# 2. Launch FastAPI Serving Engine + Web Storefront SPA (single worker keeps VRAM <= 1.5 GB)
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --workers 1

# 3. Optional: Launch Streamlit 4-tab operations & monitoring console
streamlit run src/frontend/app.py

# 4. Optional: Run live Kafka replay simulator & Spark Structured Streaming
python spark_jobs/streaming/s1_stream_processor.py
python src/streaming/event_simulator.py --rate 50 --duration 45
```

---

## Honest Scope & Future Work

* **Single-Node Spark Execution:** All 31.79M-row Spark and Delta Lake benchmarks ran in local multi-threaded mode (20 CPU threads, 24 GB RAM). Storage paths and Spark sessions are decoupled via [`configs/paths.yaml`](configs/paths.yaml) and [`configs/spark_config.yaml`](configs/spark_config.yaml) for seamless migration to multi-node YARN/Kubernetes clusters and S3/HDFS (`s3a://`).
* **Field Streetwear Human Evaluation (Tier C):** Both the blind pooled evaluation CLI ([`src/cv/vn_pooled_eval.py`](src/cv/vn_pooled_eval.py)) and Streamlit Tab 4 labeling interface (`nDCG@10` with Shared Pool IDCG + Cohen's Kappa) are implemented and tested; collecting and human-annotating an in-the-wild Vietnam streetwear photo set remains open future work.
* **Kaggle Late Submission:** Week `105` predictions for all `1,371,980` users are generated and schema-verified ([`scripts/generate_kaggle_submission.py`](scripts/generate_kaggle_submission.py)); live Kaggle leaderboard scoring is left optional outside the locked local holdout evaluation.
