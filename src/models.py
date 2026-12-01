"""Các bộ dự báo. Mỗi hàm predict_*(d) nhận DS (xem data.py) và trả về mảng (n_mốc, H_MAX)."""
import sys
import numpy as np
import pandas as pd

from .config import (CONTEXT, H_MAX, NUM_SAMPLES, SEED, TRAIN_END, VAL_END, ARIMA_CANDIDATES,
                     CHRONOS_ID, TIMESFM_REPO, LAGLLAMA_DIR, LAGLLAMA_CKPT, NIXTLA_API_KEY)

_cache = {}


# ----------------------------- Seasonal Naive (mốc tham chiếu) -----------------------------
def predict_snaive(d, period=24):
    out = []
    for t in d.origins:
        last = d.series[t - period:t]
        out.append(np.tile(last, int(np.ceil(H_MAX / period)))[:H_MAX])
    return np.array(out)


# ----------------------------- ARIMA (baseline) -----------------------------
ARIMA_ORDER = {}


def select_arima_order(d):
    """Chọn bậc (p,d,q) có MAE@96 thấp nhất trên các mốc của tập VALIDATION (không đụng tập test)."""
    from statsmodels.tsa.arima.model import ARIMA
    vor = list(range(TRAIN_END, VAL_END - 96 + 1, 480))
    rows = []
    for o in ARIMA_CANDIDATES:
        errs = []
        for t in vor:
            try:
                f = ARIMA(d.series[t - CONTEXT:t].astype(float), order=o).fit().forecast(96)
                errs.append(np.mean(np.abs(f - d.series[t:t + 96])))
            except Exception:
                errs.append(np.inf)
        rows.append((o, float(np.mean(errs))))
    best = min(rows, key=lambda r: r[1])[0]
    print(f"[ARIMA/{d.name}] MAE@96 trên validation:", {str(o): round(e, 3) for o, e in rows}, "→ chọn", best)
    return best


def predict_arima(d):
    from statsmodels.tsa.arima.model import ARIMA
    if d.name not in ARIMA_ORDER:
        ARIMA_ORDER[d.name] = select_arima_order(d)
    order = ARIMA_ORDER[d.name]
    out, fails = [], 0
    for t in d.origins:
        ctx = d.series[t - CONTEXT:t].astype(float)
        try:
            out.append(ARIMA(ctx, order=order).fit().forecast(H_MAX))
        except Exception:
            out.append(np.full(H_MAX, ctx[-1]))      # dự phòng: naive
            fails += 1
    if fails:
        print(f"   cảnh báo: {fails} cửa sổ ARIMA không hội tụ, dùng naive thay thế")
    return np.array(out)


# ----------------------------- Chronos -----------------------------
def predict_chronos(d):
    import torch
    from chronos import ChronosPipeline
    if "chronos" not in _cache:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _cache["chronos"] = ChronosPipeline.from_pretrained(
            CHRONOS_ID, device_map=dev,
            torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
    pipe = _cache["chronos"]
    torch.manual_seed(SEED)
    ctxs = [torch.tensor(d.series[t - CONTEXT:t]) for t in d.origins]
    out = []
    for i in range(0, len(ctxs), 8):
        s = pipe.predict(ctxs[i:i + 8], H_MAX, num_samples=NUM_SAMPLES, temperature=1.0,
                         top_k=50, top_p=1.0, limit_prediction_length=False)
        out.append(s.float().median(dim=1).values.cpu().numpy())      # trung vị của 20 quỹ đạo
    return np.concatenate(out)


# ----------------------------- TimesFM -----------------------------
def predict_timesfm(d):
    import timesfm
    import torch
    if "timesfm" not in _cache:
        if hasattr(timesfm, "TimesFm"):                               # API 1.x (bản 1.0-200M)
            _cache["timesfm"] = ("v1", timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="gpu" if torch.cuda.is_available() else "cpu",
                    per_core_batch_size=16, horizon_len=H_MAX, context_len=CONTEXT,   # bội số của 32
                    num_layers=20, model_dims=1280),
                checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id=TIMESFM_REPO)))
        else:                                                         # API 2.x (fallback: bản 2.5-200M)
            m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
            m.compile(timesfm.ForecastConfig(max_context=CONTEXT, max_horizon=H_MAX,
                                             normalize_inputs=True, infer_is_positive=False))
            _cache["timesfm"] = ("v2", m)
    kind, tfm = _cache["timesfm"]
    inputs = [d.series[t - CONTEXT:t] for t in d.origins]
    if kind == "v1":
        point, _ = tfm.forecast(inputs, freq=[0] * len(inputs))      # freq=0: dữ liệu tần suất cao (giờ)
    else:
        point, _ = tfm.forecast(horizon=H_MAX, inputs=inputs)
    return np.asarray(point)[:, :H_MAX]


# ----------------------------- Lag-Llama -----------------------------
def predict_lagllama(d):
    import torch
    from gluonts.dataset.common import ListDataset
    sys.path.append(str(LAGLLAMA_DIR))
    from lag_llama.gluon.estimator import LagLlamaEstimator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(LAGLLAMA_CKPT), map_location=device, weights_only=False)
    a = ckpt["hyper_parameters"]["model_kwargs"]
    if "lagllama_hparams" not in _cache:
        keys = ["n_layer", "n_head", "n_embd_per_head", "context_length", "input_size", "scaling"]
        _cache["lagllama_hparams"] = {k: a[k] for k in keys if k in a}
        print("Hyperparameters Lag-Llama (đọc từ checkpoint):", _cache["lagllama_hparams"])
    est = LagLlamaEstimator(
        ckpt_path=str(LAGLLAMA_CKPT), prediction_length=H_MAX, context_length=CONTEXT,
        input_size=a["input_size"], n_layer=a["n_layer"], n_embd_per_head=a["n_embd_per_head"],
        n_head=a["n_head"], scaling=a["scaling"], time_feat=a["time_feat"],
        rope_scaling={"type": "linear", "factor": max(1.0, (CONTEXT + H_MAX) / a["context_length"])},
        batch_size=4, num_parallel_samples=NUM_SAMPLES, device=device)
    predictor = est.create_predictor(est.create_transformation(), est.create_lightning_module())
    items = [{"start": pd.Timestamp(d.dates[t - CONTEXT]), "target": d.series[t - CONTEXT:t]} for t in d.origins]
    try:
        ds = ListDataset(items, freq="h")
    except Exception:
        ds = ListDataset(items, freq="H")
    torch.manual_seed(SEED)
    return np.array([np.median(f.samples, axis=0) for f in predictor.predict(ds, num_samples=NUM_SAMPLES)])


# ----------------------------- TimeGPT (tùy chọn) -----------------------------
def predict_timegpt(d):
    if not NIXTLA_API_KEY:
        raise RuntimeError("Chưa đặt NIXTLA_API_KEY nên bỏ qua TimeGPT")
    from nixtla import NixtlaClient
    cli = NixtlaClient(api_key=NIXTLA_API_KEY)
    out = []
    for t in d.origins:
        df = pd.DataFrame({"ds": pd.to_datetime(d.dates[t - CONTEXT:t]),
                           "y": d.series[t - CONTEXT:t].astype(float)})
        fc = cli.forecast(df=df, h=H_MAX, freq="h", model="timegpt-1-long-horizon")
        out.append(fc["TimeGPT"].values)
    return np.array(out)


RUNNERS = {"arima": predict_arima, "chronos": predict_chronos, "timesfm": predict_timesfm,
           "lagllama": predict_lagllama, "timegpt": predict_timegpt, "snaive": predict_snaive}
