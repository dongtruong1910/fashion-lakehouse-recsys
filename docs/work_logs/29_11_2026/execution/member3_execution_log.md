# Member 3 — WP-6 Batch 6B execution log

**Ngày thực hiện:** 02/12/2026

**Nhánh làm việc:** `lna` (theo lựa chọn của người dùng)

**Phạm vi:** `TASK-SRV-02`, giao diện Streamlit local; không thay đổi backend, CV, RecSys, Spark hoặc tài liệu trạng thái.

## Đầu ra

- `src/frontend/app.py`: Sidebar chọn Live/Mock Mode, trạng thái dịch vụ, đăng ký/đăng nhập, ba persona demo, giỏ hàng, checkout và lịch sử đơn.
- `src/frontend/api_client.py`: interface dùng chung, `HttpBackendClient` theo REST contract và `MockBackendClient` với trạng thái phiên bền qua Streamlit rerun. Khi thiếu parquet, Mock dùng catalog synthetic để demo offline.
- `src/frontend/components/`: ảnh H&M theo thứ tự local → API → PIL placeholder; vẽ bbox được chọn; product card chung.
- `src/frontend/tabs/`: Tab 1 Visual Search và Outfit; Tab 2 storefront, feed theo phiên và `dwell_time_ms` đo từ đồng hồ; Tab 3 KPI streaming từ API và benchmark đọc từ `reports/`; Tab 4 pooled blind labeling, CSV 9 cột, smoke pool cô lập và gọi trực tiếp `score_vn_blind_ratings()`.
- `tests/test_wp6_batch6b.py`: 8 kiểm thử offline cho khởi động độc lập với PYTHONPATH, Mock auth/cart/order, sự kiện/feed, visual/outfit, ảnh, bbox, HTTP form/event contract và CSV/scoring.

## Kiểm thử đã chạy

1. `python -m compileall -q src/frontend tests/test_wp6_batch6b.py`: PASS.
2. `py -3.13 -m unittest tests.test_wp6_batch6b -v`: **8/8 PASS**, khoảng 4,2 giây sau sửa lỗi khởi động, gồm bài gọi trực tiếp `score_vn_blind_ratings()` tính nDCG/Kappa. Môi trường `.venv` chỉ cài thư viện frontend nên bài chấm điểm gốc bị skip do thiếu `torch`.
3. Streamlit `AppTest` trong `DEMO_MOCK_MODE=1`: mở Sidebar + bốn tab, **0 exception**. Đã thử chọn persona, Visual Search text → 12 kết quả, thêm vào giỏ → đặt đơn `PAID` → giỏ rỗng, mở/đóng chi tiết → tạo `click` và `view` với `dwell_time_ms` dương, tạo Smoke Pool → chấm một cặp → lưu CSV 10 dòng. Dùng Python hệ thống có CV để chấm đủ hai CSV từ giao diện: file `vn_ui_score.json` được tạo với `status=DONE`, **0 exception**. Tab 3 đọc được nén `8.01×`, Gini và tỷ lệ online từ JSON báo cáo.
4. `py -3.13 -m unittest discover -s tests -v`: **chưa PASS toàn bộ**, 87 tests chạy, 2 failures, 10 errors, 2 skips. Các lỗi do môi trường thiếu `qdrant_client`, `pyspark`, `ultralytics`, `lightgbm`, `onnx`; một bài cần `data/raw/fashionpedia/dataset_infos.json` chưa có; bài markdown link gặp tài liệu/dữ liệu thiếu từ gói repo hiện tại, gồm `AGENTS.md`. Bài FastAPI cũ `test_fastapi_visual_search_all_3_modes` nhận HTTP `503` thay vì `200` khi chạy độc lập trong checkout này. Không có file backend nào bị sửa trong Batch 6B.

**Sửa lỗi khởi động ngày 02/12/2026:** Đã tái hiện `ModuleNotFoundError: No module named 'src'` khi thư mục gốc không nằm trong `sys.path`. `app.py` nay tự xác định gốc repo từ `__file__` trước khi import các module nội bộ. Test subprocess `python -I` chạy từ thư mục tạm PASS; Streamlit AppTest trong Python cô lập cũng render với 0 exception. Kiểm thử trước đó đã vô tình dùng đường dẫn repo có sẵn trong môi trường test nên chưa bắt được lỗi này.

## Kịch bản demo 5 phút

1. Bật `DEMO_MOCK_MODE=1`, chạy `streamlit run src/frontend/app.py`, chọn persona Cold-Start hoặc đăng ký mới. Kiểm tra trạng thái Mock trong Sidebar.
2. Tab 1: tải ảnh, xem bbox, đổi `box_id`, đọc bốn thuộc tính, thử từ khóa và hai toggle, mở Outfit khác nhóm trang phục.
3. Tab 2: xem feed, chọn một món, đóng chi tiết để ghi `dwell_time_ms`, làm mới feed; thêm vào giỏ, đặt hàng và xem lịch sử `PAID` ở Sidebar.
4. Tab 3: xem benchmark từ `reports/tables/` và biểu đồ từ `reports/figures/`; trạng thái streaming chưa có luồng thật phải hiện thông báo, không hiển thị KPI giả.
5. Tab 4: tạo Smoke Pool, chấm đủ các cặp với `rater_a` và `rater_b`, lưu CSV, chạy chấm điểm khi môi trường CV đã cài đủ dependency. Kết quả smoke chỉ dùng để thử UI, không dùng làm số liệu thực nghiệm VN Streetwear.

## Giới hạn và bước tích hợp

- Live FastAPI chưa xác minh end-to-end vì phần backend member 2 và hạ tầng liên quan chưa hoàn chỉnh trong checkout này. `HttpBackendClient` được kiểm tra đường dẫn/payload bằng HTTP mock.
- `data/lakehouse/gold/item_features_latest.parquet` chưa có trong checkout; Mock Mode đang dùng sản phẩm synthetic theo fallback của brief.
- Ba persona là tài khoản demo tạo trên chế độ hiện hành; chưa có ID khách H&M thật để gắn lịch sử Ladieswear/Menswear.
- Khi cần chạy đầy đủ bài chấm điểm Tab 4 và toàn bộ suite, cài môi trường theo `requirements.txt` cùng dữ liệu/tài liệu thiếu của repo. Giao diện có thể chạy offline với nhóm dependency frontend tối thiểu đã nêu trong brief.
- `docs/` hiện bị `.gitignore` bỏ qua. Khi bàn giao bằng Git, cần chủ động thêm file log này (ví dụ `git add -f docs/work_logs/29_11_2026/execution/member3_execution_log.md`). Chưa tạo commit hoặc PR.
