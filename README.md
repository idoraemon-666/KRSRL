# KRSRL_Repro

Minimal reproduction project for KRSRL on Sabes Lab Zenodo data.

## Run order

```bash
python scripts/01_preprocess_sabes.py
python scripts/02_train_krsrl.py
python scripts/03_eval_krsrl.py
python scripts/04_exp_small_data.py
python scripts/05_exp_missing_channels.py
```

## Expected data

Place the raw file here:

```text
data/raw/indy_20170124_01.mat
```

Generated processed data:

```text
data/processed/indy_20170124_01_mua_100ms.npz
```
