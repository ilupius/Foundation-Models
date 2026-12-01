# Dữ liệu: ETT (Electricity Transformer Temperature)

| File | Nội dung |
|---|---|
| `ETTh1.csv` | Trạm máy biến áp 1, ghi theo **giờ**, 17.420 dòng (07/2016 – 06/2018) |
| `ETTh2.csv` | Trạm máy biến áp 2, ghi theo **giờ**, 17.420 dòng (07/2016 – 06/2018) |
| `LICENSE_ETT_CC-BY-ND-4.0.txt` | Giấy phép của bộ dữ liệu (bản sao từ repo gốc) |

**Cột:** `date`, `HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL` (6 biến phụ tải) và `OT` (nhiệt độ dầu, là **biến mục tiêu** của thực nghiệm này).

**Nguồn gốc (không chỉnh sửa):** https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small
Hai file được tải nguyên bản từ
`https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{ETTh1,ETTh2}.csv`.

**Giấy phép:** CC BY-ND 4.0 (Creative Commons Attribution-NoDerivatives 4.0), theo file LICENSE của repo gốc.
Vì là NoDerivatives nên file trong thư mục này được giữ **nguyên bản**. Mọi bước cắt/chia dữ liệu đều thực hiện trong code (`src/data.py`), không sửa file.

**Trích dẫn (theo yêu cầu của tác giả):**
```bibtex
@inproceedings{haoyietal-informer-2021,
  author    = {Haoyi Zhou and Shanghang Zhang and Jieqi Peng and Shuai Zhang and Jianxin Li and Hui Xiong and Wancai Zhang},
  title     = {Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting},
  booktitle = {The Thirty-Fifth {AAAI} Conference on Artificial Intelligence, {AAAI} 2021, Virtual Conference},
  volume    = {35}, number = {12}, pages = {11106--11115},
  publisher = {{AAAI} Press}, year = {2021},
}
```

**Cách dùng trong thực nghiệm:** chỉ lấy 14.400 dòng đầu (20 tháng × 30 ngày × 24 giờ) và chia theo thời gian
train / validation / test = 8.640 / 2.880 / 2.880 (12/4/4 tháng, không xáo trộn).
