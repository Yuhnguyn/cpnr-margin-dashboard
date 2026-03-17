# CPNR Risk Dashboard 📊 https://cpnr-margin-dashboard.streamlit.app/

Risk Management Dashboard for Margin Lending (CPNR & P(call) Simulation). 
Hệ thống phân tích và trực quan hóa rủi ro ký quỹ dựa trên mô hình định lượng **Markov Regime-Switching** và giả lập **Monte Carlo**.

## 🌟 Tính Năng Nổi Bật (Key Features)

- **Mô phỏng rủi ro ngẫu nhiên (Monte Carlo):** Chạy 2000+ vòng lặp giả lập đường giá cho từng mã cổ phiếu để tính toán chính xác hai tỷ lệ cốt lõi:
  - `P(call)`: Xác suất chạm ngưỡng giải chấp (margin call) trong kỳ tính toán.
  - `CPNR`: Xác suất tiếp tục suy giảm giá trị tài sản sau sự kiện margin call (Conditional Probability of Negative Return).
- **Phân tích luân chuyển trạng thái (Markov):** Phân loại rủi ro độ trễ thị trường qua mô hình Markov 3 trạng thái.
- **Trực quan hoá tương tác (Streamlit + Plotly):**
  - **Hero Metrics & Alert Timeline:** Hệ thống cảnh báo tự động các mã tiệm cận mốc rủi ro cao.
  - **Risk Heatmap:** Bản đồ nhiệt đánh giá phân bổ danh mục theo tỷ lệ P(call) vs CPNR.
  - **Fan Chart:** Bản đồ mô phỏng các phân vị đường giá tương lai (5-95%) với các nhận định phân phối tự động.
- **Tính toán Stress Test Tức Thời:** Cung cấp công cụ đánh giá sức chịu đựng của danh mục trước các kịch bản sốc (giả định tỷ lệ rủi ro tăng 25%).
- **Tự động trích xuất dữ liệu:** Tích hợp `vnstock3` để tải dữ liệu lịch sử giá trực tiếp từ CTCK.

## 🚀 Cài Đặt (Installation)

### 1. Nền tảng yêu cầu
- Python 3.9+
- Git

### 2. Cài đặt môi trường ảo (Khuyến nghị)
```bash
# Tạo môi trường ảo (virtual environment)
python -m venv venv

# Kích hoạt venv (MacOS/Linux)
source venv/bin/activate
# Kích hoạt venv (Windows)
# venv\Scripts\activate
```

### 3. Cài đặt các thư viện cần thiết
```bash
pip install -r dashboard/requirements.txt
```

*(Lưu ý: Bạn cũng có thể cài đặt thêm thư viện `vnstock3` nếu muốn chạy luồng trích xuất dữ liệu: `pip install vnstock3`)*

## 🕹️ Hướng Dẫn Sử Dụng (Usage)

### 1. Khởi động Risk Dashboard
Khởi chạy ứng dụng web Streamlit bằng lệnh sau:
```bash
streamlit run dashboard/app.py
```
Ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

### 2. Chạy luồng phân tích đầy đủ (Full Pipeline)
Nếu bạn có thay đổi về xếp hạng cổ phiếu (file `adjust_rank.csv`) và muốn trích xuất dữ liệu mới, chạy lại phân tích CPNR từ đầu:

```bash
# B1: Crawl dữ liệu giá lịch sử
python crawl_stockcomp.py

# B2: Chạy thuật toán mô phỏng CPNR cho toàn bộ danh mục
python scripts/run_mrs.py
```
Kết quả phân tích lõi sẽ được tự động xuất ra file `output/cpnr_results.csv` và các biểu đồ đường giá ở `output/figures/`. Risk Dashboard sẽ lập tức cập nhật dựa trên dữ liệu mới này.

### 3. Công cụ Kiểm Chứng (Validation)
Để đảm bảo tính toàn vẹn của thuật toán Monte Carlo, bạn có thể chạy đối chiếu (Brute-force vs Simulated vs Historical) cho một mã cổ phiếu bất kỳ:
```bash
python scripts/verify_cpnr.py --ticker [TÊN_MÃ]
# Ví dụ: python scripts/verify_cpnr.py --ticker SSI
```

## 📂 Kiến Trúc Dự Án (Project Structure)
```text
.
├── adjust_rank.csv           # File cấu hình (input) chứa danh sách và phân hạng (Grade) cổ phiếu
├── crawl_stockcomp.py        # Script tải dữ liệu giá lịch sử (Output -> prices_brokerage.csv)
├── prices_brokerage.csv      # CSDL giá lịch sử nội bộ sử dụng cho toàn hệ thống
├── analysis/                 # THƯ VIỆN LÕI ĐỊNH LƯỢNG RỦI RO (CORE ENGINE)
│   ├── markov_model.py       # Thuật toán Markov Regime-Switching
│   ├── preprocessing.py      # Module tiền xử lý, tính log return & classify states
│   ├── risk_engine.py        # Động cơ mô phỏng danh mục
│   ├── simulation.py         # Sandbox chạy Monte Carlo
│   └── metrics_config.py     # Tham số thuật toán (horizon, loss threshold...)
├── dashboard/                # ỨNG DỤNG WEB TRỰC QUAN (UI LAYER)
│   ├── app.py                # File khởi chạy Streamlit Dashboard
│   ├── settings.py           # Cấu hình ngưỡng cảnh báo UI
│   └── services/             # Lớp dịch vụ lấy data và render biểu đồ
├── scripts/                  # CÁC KỊCH BẢN TỰ ĐỘNG (PIPELINES)
│   ├── run_mrs.py            # Chạy tự động luồng tính toán CPNR
│   └── verify_cpnr.py        # Công cụ đối kết quả thuật toán
└── output/                   # Lưu trữ kết quả đầu ra
    ├── cpnr_results.csv      # Báo cáo rủi ro cho Dashboard
    └── figures/              # Hình ảnh biểu đồ các mã
```
