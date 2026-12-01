# Thực nghiệm Time Series Foundation Models (mục 9)

So sánh **Chronos**, **TimesFM**, **Lag-Llama** với **ARIMA (baseline)** trên ETTh1 và ETTh2
(biến `OT`, context 512, horizon 96/192/336/720), bằng MAE, MSE, RMSE, MAPE, R².

## Cấu trúc thư mục
```
tsfm_experiment/
├── data/                    Dữ liệu gốc ETTh1.csv, ETTh2.csv + giấy phép + nguồn (xem data/README.md)
├── src/                     Code (không chứa kết quả)
│   ├── config.py            Toàn bộ thiết lập: dataset, context, horizon, chia dữ liệu, tên mô hình
│   ├── data.py              Đọc dữ liệu, tạo các mốc dự báo (rolling origin)
│   ├── metrics.py           MAE, MSE, RMSE, MAPE, R² (có self_test)
│   ├── models.py            Các bộ dự báo: ARIMA, Chronos, TimesFM, Lag-Llama, TimeGPT, Seasonal Naive
│   ├── runner.py            Chạy mô hình, đo thời gian, cache kết quả
│   ├── evaluate.py          Tổng hợp bảng kết quả
│   └── run_experiment.py    Chạy từ dòng lệnh (không cần notebook)
├── notebooks/
│   └── Thuc_nghiem_TSFM_muc9.ipynb   Chạy, hiển thị bảng, biểu đồ, phân tích 5 điểm của mục 9.5
├── results/                 Tự sinh khi chạy: dự báo cache (.npy), bảng (.csv), hình (.png)
├── requirements.txt
└── README.md
```

## Cách 1: Google Colab (khuyên dùng, cần GPU)
1. Upload `tsfm_experiment.zip` lên Colab và giải nén:
   `!unzip -q tsfm_experiment.zip -d /content`
2. *Runtime → Change runtime type → T4 GPU*.
3. Mở `notebooks/Thuc_nghiem_TSFM_muc9.ipynb` → *Run all*.
   Ô đầu tiên tự cài thư viện và tải checkpoint Lag-Llama. Nếu Colab báo cần khởi động lại thì *Restart session* rồi *Run all* lại.
4. Cuối notebook tự tải về `ket_qua_thuc_nghiem.zip` (bảng CSV + hình PNG).

## Cách 2: Chạy trên máy cá nhân
```bash
pip install -r requirements.txt
git clone https://github.com/time-series-foundation-models/lag-llama
pip install -r lag-llama/requirements.txt
python -c "from huggingface_hub import hf_hub_download as d; d('time-series-foundation-models/Lag-Llama','lag-llama.ckpt',local_dir='lag-llama')"

# chạy bằng notebook
jupyter notebook notebooks/Thuc_nghiem_TSFM_muc9.ipynb

# hoặc chạy bằng dòng lệnh
python -m src.run_experiment                          # tất cả mô hình
python -m src.run_experiment --models arima chronos   # chỉ một số mô hình
python -m src.run_experiment --stride 288             # chạy thử nhanh (ít mốc dự báo hơn)
```
Chỉ cần `numpy pandas matplotlib scipy statsmodels` là chạy được ARIMA + Seasonal Naive (không cần GPU). Mô hình nào thiếu thư viện sẽ bị bỏ qua kèm lý do, các mô hình còn lại vẫn chạy.

## Thiết kế thực nghiệm
- **Chia dữ liệu theo thời gian** 12/4/4 tháng (train/val/test), không xáo trộn. Mô hình nền tảng chạy zero-shot; tập validation dùng để chọn bậc ARIMA; **tập test chỉ dùng để chấm điểm**.
- **Rolling origin:** nhiều mốc dự báo trong tập test, cách nhau `STRIDE=96` giờ. Mỗi mốc dùng 512 giờ trước đó làm đầu vào. Mọi mô hình dùng cùng bộ mốc, nên so sánh công bằng và không rò rỉ dữ liệu.
- **Chỉ số** tính trên thang đo gốc (°C), gộp mọi mốc. MAPE bỏ các điểm `|y| ≈ 0`.
- Chronos và Lag-Llama được chấm bằng **trung vị của 20 quỹ đạo**.
- **Seasonal Naive (24h)** là mốc tham chiếu thêm, không thuộc đề bài.
- **TimeGPT** là tùy chọn, chỉ chạy khi đặt biến môi trường `NIXTLA_API_KEY`.

## Kết quả
Thư mục `results/` để trống. Số liệu sinh ra khi bạn chạy notebook/CLI (không có số nào điền tay):
`ket_qua_day_du.csv`, `mo_hinh_tot_nhat.csv`, `cai_thien_so_voi_arima.csv`, `thoi_gian_chi_phi.csv`, và các hình `fig_*.png`.

## Lưu ý
- API của `timesfm` và `lag-llama` thay đổi theo phiên bản. Nếu một mô hình báo lỗi, chỉ cần sửa hàm tương ứng trong `src/models.py`.
- Chưa kiểm tra bộ ETT có nằm trong dữ liệu tiền huấn luyện của từng mô hình hay không. Hãy xem tài liệu của mô hình khi diễn giải kết quả zero-shot.
- Dữ liệu ETT: CC BY-ND 4.0, xem `data/README.md`.
