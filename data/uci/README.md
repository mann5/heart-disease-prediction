# External data for the multi-hospital study

Used only by `scripts/multisite_study.py`. The served model is still trained on `data/heart.csv` and does not use these files.

| File | Source | Patients | License |
|---|---|---|---|
| `processed.cleveland.data` | UCI Heart Disease, Cleveland Clinic Foundation | 303 | CC BY 4.0 |
| `processed.hungarian.data` | UCI Heart Disease, Hungarian Institute of Cardiology, Budapest | 294 | CC BY 4.0 |
| `processed.switzerland.data` | UCI Heart Disease, University Hospitals Zurich and Basel | 123 | CC BY 4.0 |
| `processed.va.data` | UCI Heart Disease, V.A. Medical Center, Long Beach | 200 | CC BY 4.0 |
| `heart-disease.names` | UCI Heart Disease attribute documentation | n/a | CC BY 4.0 |
| `z_alizadeh_sani.xlsx` | UCI Z-Alizadeh Sani (Tehran), renamed from `Z-Alizadeh sani dataset.xlsx` | 303 | CC BY 4.0 |

Downloaded unchanged on 2026-12-17 from
[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart-disease) (zip SHA-256 `b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc`) and
[UCI Z-Alizadeh Sani](https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani) (zip SHA-256 `48210a6623fa6112423d9bc357f72fe3fca12ae77866e63e08632e15d95b724e`).

Citations:

- Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Alizadeh Sani, Z. et al. Z-Alizadeh Sani [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/412/z+alizadeh+sani

File SHA-256 (checked by `tests/test_multisite_study.py`):

```
a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8  processed.cleveland.data
d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796  processed.hungarian.data
834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314  processed.switzerland.data
e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f  processed.va.data
90fefd4ecdb6263b3f2a260bb2b5d3b9fa92ba35d626dd56ad8c6db5fbbad163  z_alizadeh_sani.xlsx
```

Notes: these files use the original UCI codes (cp 1-4, slope 1-3, thal 3/6/7, `num` 0-4 where `num > 0` means
more than 50% narrowing), unlike the Kaggle re-coding in `data/heart.csv`. `?` marks a missing value, and
cholesterol or blood pressure of 0 is also treated as missing. No patients were generated or altered.

Cross-check with `data/heart.csv`: all 303 Kaggle rows match a raw Cleveland row with the same label, but the Kaggle
copy contains one patient twice (its rows 163 and 164, both in the served model's training split) and omits raw
Cleveland row 184. The study uses the raw file, so it has 303 distinct Cleveland patients.
