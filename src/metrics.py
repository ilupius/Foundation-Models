"""Năm chỉ số đánh giá (mục 9.4): MAE, MSE, RMSE, MAPE, R²."""
import numpy as np

MAPE_EPS = 1e-3   # bỏ các điểm |y| ~ 0 khi tính MAPE (MAPE không phù hợp khi y gần 0)


def metrics(y, p):
    y = np.asarray(y, float).ravel()
    p = np.asarray(p, float).ravel()
    err = y - p
    mse = float(np.mean(err ** 2))
    m = np.abs(y) > MAPE_EPS
    return dict(
        MAE=float(np.mean(np.abs(err))),
        MSE=mse,
        RMSE=float(np.sqrt(mse)),
        MAPE=float(np.mean(np.abs(err[m] / y[m])) * 100),
        R2=float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        MAPE_loai_diem=int((~m).sum()),
    )


def self_test():
    y = np.array([10., 12., 15., 18., 20.])
    assert metrics(y, y)["MAE"] == 0 and abs(metrics(y, y)["R2"] - 1) < 1e-12
    assert abs(metrics(y, np.full(5, y.mean()))["R2"]) < 1e-12     # dự báo bằng mean -> R2 = 0
    assert abs(metrics(y, y + 2)["RMSE"] - 2) < 1e-12
    return True
