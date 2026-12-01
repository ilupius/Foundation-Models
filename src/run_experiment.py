"""Chạy thực nghiệm từ dòng lệnh (không cần notebook):

    python -m src.run_experiment                       # chạy tất cả mô hình
    python -m src.run_experiment --models arima chronos
    python -m src.run_experiment --stride 288          # chạy thử nhanh

Kết quả: results/ket_qua_day_du.csv
"""
import argparse
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", help="vd: arima chronos timesfm lagllama timegpt snaive")
    ap.add_argument("--stride", type=int, help="bước nhảy giữa các mốc dự báo (mặc định 96)")
    args = ap.parse_args()
    # đặt biến môi trường TRƯỚC khi import config
    if args.models:
        os.environ["TSFM_MODELS"] = ",".join(args.models)
    if args.stride:
        os.environ["TSFM_STRIDE"] = str(args.stride)

    import pandas as pd
    from .config import OUT, MODELS, DATASETS
    from .data import load_all
    from .runner import run_models
    from .evaluate import build_results
    from .metrics import self_test

    self_test()
    _, data = load_all(DATASETS)
    preds, times, status = run_models(data, MODELS)
    print("\nTrạng thái:"); [print(f"  {k}: {v}") for k, v in status.items()]
    res, pw, order, fm, main_ = build_results(preds, data)
    res.to_csv(OUT / "ket_qua_day_du.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n", res.drop(columns=["MAPE_loai_diem"]).round(4).to_string(index=False))
    print(f"\nĐã lưu: {OUT / 'ket_qua_day_du.csv'}")


if __name__ == "__main__":
    main()
