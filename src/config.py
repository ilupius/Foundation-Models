"""Toàn bộ thiết lập thực nghiệm (mục 9.2). Chỉnh ở đây, hoặc ghi đè bằng biến môi trường:
    TSFM_MODELS = "arima,chronos"   chỉ chạy một số mô hình
    TSFM_STRIDE = 288               ít mốc dự báo hơn -> chạy thử nhanh
    NIXTLA_API_KEY = "..."          bật TimeGPT (tùy chọn)
"""
import os
from pathlib import Path

# ----------------------------- đường dẫn -----------------------------
ROOT         = Path(__file__).resolve().parent.parent
DATA_DIR     = ROOT / "data"
RESULTS_DIR  = ROOT / "results"
LAGLLAMA_DIR = ROOT / "lag-llama"                       # repo Lag-Llama được clone vào đây
LAGLLAMA_CKPT = LAGLLAMA_DIR / "lag-llama.ckpt"
RESULTS_DIR.mkdir(exist_ok=True)
OUT = RESULTS_DIR

# ----------------------------- dữ liệu & thiết lập -----------------------------
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"   # nguồn gốc
DATASETS = ["ETTh1", "ETTh2"]
TARGET   = "OT"                       # biến mục tiêu
CONTEXT  = 512                        # độ dài đầu vào: 512 quan sát gần nhất
HORIZONS = [96, 192, 336, 720]        # các khoảng dự báo (giờ)
H_MAX    = max(HORIZONS)
STRIDE   = int(os.environ.get("TSFM_STRIDE", 96))   # bước nhảy giữa các mốc dự báo
NUM_SAMPLES = 20                      # số mẫu quỹ đạo (Chronos, Lag-Llama)
SEED = 42

# Chia THEO THỨ TỰ THỜI GIAN, chuẩn ETT: 12 / 4 / 4 tháng (không xáo trộn)
TRAIN_END, VAL_END, TEST_END = 12*30*24, 16*30*24, 20*30*24      # 8640 / 11520 / 14400

# ----------------------------- mô hình -----------------------------
ALL_MODELS = "arima,chronos,timesfm,lagllama,timegpt,snaive"
MODELS = os.environ.get("TSFM_MODELS", ALL_MODELS).split(",")

CHRONOS_ID   = "amazon/chronos-t5-small"            # 46M tham số
TIMESFM_REPO = "google/timesfm-1.0-200m-pytorch"    # 200M tham số
NIXTLA_API_KEY = os.environ.get("NIXTLA_API_KEY")
ARIMA_CANDIDATES = [(1,1,1), (2,1,2), (3,1,2), (5,1,0)]   # chọn bậc trên tập VALIDATION

# ----------------------------- tên hiển thị -----------------------------
BASE = "ARIMA (baseline)"
REF  = "Seasonal Naive (24h)"
NAME = {"arima": BASE, "chronos": "Chronos", "timesfm": "TimesFM", "lagllama": "Lag-Llama",
        "timegpt": "TimeGPT", "snaive": REF}
PARAMS = {BASE: "vài hệ số (p+q)", "Chronos": "46M (small)", "TimesFM": "200M",
          "Lag-Llama": "~2.45M", "TimeGPT": "không công bố (API)", REF: "0"}
NEED_GPU = {BASE: "Không", "Chronos": "Nên có", "TimesFM": "Nên có", "Lag-Llama": "Nên có",
            "TimeGPT": "Không (API)", REF: "Không"}
COST_NOTE = {BASE: "Miễn phí", "Chronos": "Miễn phí (open-source)", "TimesFM": "Miễn phí (open-source)",
             "Lag-Llama": "Miễn phí (open-source)", "TimeGPT": "Trả phí theo API/quota", REF: "Miễn phí"}

try:
    import torch
    DEVICE = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
except Exception:
    DEVICE = "CPU"
