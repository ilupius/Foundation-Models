"""Tính bảng kết quả (MAE, MSE, RMSE, MAPE, R², NMAE) từ các dự báo."""
import numpy as np
import pandas as pd

from .config import HORIZONS, BASE, REF
from .metrics import metrics

ORDER_ALL = [BASE, "Chronos", "TimesFM", "Lag-Llama", "TimeGPT", REF]


def build_results(preds, data):
    """Trả về RES (bảng dài), PW (MAE từng mốc, để kiểm định), ORDER, FM, MAIN."""
    rows, pw = [], {}
    for (ds, mname), p in preds.items():
        d = data[ds]
        for H in HORIZONS:
            y, ph = d.truth[:, :H], p[:, :H]
            r = metrics(y, ph)
            r["NMAE"] = r["MAE"] / d.test_std           # MAE chuẩn hóa theo std của OT trên test
            r.update(Dataset=ds, Model=mname, Horizon=H)
            rows.append(r)
            pw[(ds, mname, H)] = np.mean(np.abs(y - ph), axis=1)
    res = pd.DataFrame(rows)
    order = [n for n in ORDER_ALL if n in res.Model.unique()]
    fm = [n for n in order if n not in (BASE, REF)]          # các mô hình nền tảng
    main = [BASE] + fm                                       # nhóm so sánh chính
    res["Model"] = pd.Categorical(res.Model, order, ordered=True)
    res = res.sort_values(["Dataset", "Horizon", "Model"]).reset_index(drop=True)
    return res, pw, order, fm, main
