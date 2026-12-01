"""Chạy các mô hình trên từng bộ dữ liệu, đo thời gian, lưu cache để chạy lại không phải tính lại."""
import json
from time import perf_counter
import numpy as np

from .config import OUT, STRIDE, CONTEXT, H_MAX, NAME, MODELS, DATASETS
from .models import RUNNERS


def run_models(data, models=MODELS, datasets=DATASETS, verbose=True):
    """Trả về (PREDS, TIMES, STATUS), khóa là (dataset, tên mô hình).
    Mô hình lỗi (thiếu thư viện, thiếu API key...) bị bỏ qua và ghi lý do vào STATUS."""
    preds, times, status = {}, {}, {}
    tfile = OUT / f"times_s{STRIDE}_c{CONTEXT}.json"
    saved = json.load(open(tfile)) if tfile.exists() else {}

    for ds in datasets:
        d = data[ds]
        for m in models:
            key = f"{ds}|{m}"
            f = OUT / f"pred_{ds}_{m}_s{STRIDE}_c{CONTEXT}.npy"
            try:
                if f.exists() and key in saved:
                    p, sec, src = np.load(f), saved[key], "cache"
                else:
                    if verbose:
                        print(f"{ds} / {NAME[m]} ...", flush=True)
                    t0 = perf_counter()
                    p = np.asarray(RUNNERS[m](d), dtype=float)
                    sec = perf_counter() - t0
                    assert p.shape == (len(d.origins), H_MAX), f"sai shape {p.shape}"
                    assert np.isfinite(p).all(), "dự báo có NaN/inf"
                    np.save(f, p)
                    saved[key] = sec
                    json.dump(saved, open(tfile, "w"))
                    src = "mới chạy"
                preds[(ds, NAME[m])], times[(ds, NAME[m])] = p, sec
                status[(ds, NAME[m])] = f"OK ({src}, {sec:.1f}s)"
            except Exception as e:
                status[(ds, NAME[m])] = f"BỎ QUA: {type(e).__name__}: {str(e)[:90]}"
                if verbose:
                    print("   ✗", status[(ds, NAME[m])])
    return preds, times, status
