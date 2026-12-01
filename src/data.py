"""Nạp dữ liệu ETT và tạo các mốc dự báo (rolling origin)."""
import numpy as np
import pandas as pd

from .config import (DATA_DIR, URL, TARGET, CONTEXT, H_MAX, STRIDE, VAL_END, TEST_END, DATASETS)


def load_ett(name):
    """Đọc data/<name>.csv; nếu thiếu thì tải từ repo gốc rồi lưu lại."""
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        pd.read_csv(URL.format(name)).to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"]).iloc[:TEST_END]


class DS:
    """Gói dữ liệu một bộ ETT: chuỗi OT, mốc dự báo, giá trị thực tương lai."""


def make_ds(name, raw=None):
    raw = load_ett(name) if raw is None else raw
    d = DS()
    d.name = name
    d.dates = raw["date"].values
    d.series = raw[TARGET].values.astype(np.float32)
    # Mốc t nào cũng đủ chỗ dự báo H_MAX bước; 4 horizon dùng chung bộ mốc này
    d.origins = list(range(VAL_END, TEST_END - H_MAX + 1, STRIDE))
    d.truth = np.stack([d.series[t:t + H_MAX] for t in d.origins])          # (n_mốc, H_MAX)
    d.test_std = float(d.series[VAL_END:].std())
    return d


def load_all(datasets=DATASETS):
    raw = {n: load_ett(n) for n in datasets}
    return raw, {n: make_ds(n, raw[n]) for n in datasets}
