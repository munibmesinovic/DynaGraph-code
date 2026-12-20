# DynaGraph

This repository contains the code for our paper "DynaGraph: Interpretable Dynamic Graph Learning for Temporal Electronic Health Records".

We use MIMIC-III, eICU, and HiRID from PhysioNet and EHRSHOT from Stanford, which all require credentialed access. `dynagraph.preprocess` builds the inputs of each dataset from its files in `data/<dataset>/raw`.

For MIMIC-III, these are `all_hourly_data.h5` from MIMIC-Extract (https://github.com/MLforHealth/MIMIC_Extract), saved as `MIMIC_EXTRACT_all_hourly_data.h5`, and `phenotypes.csv`, with one row per `icustay_id` and the phenotype labels of the MIMIC-III benchmark (https://github.com/YerevaNN/mimic3-benchmarks). The `Icustay` column of the benchmark's episode file gives the `icustay_id` of each stay in its phenotyping listfile.

For eICU, these are `preprocessed_labels.csv`, `preprocessed_flat.csv`, and `preprocessed_diagnoses.csv` from the eICU preprocessing of Rocheteau et al. (https://github.com/EmmaRocheteau/TPC-LoS-prediction), with age, height, weight, and hour left unscaled and unclipped in `eICU_preprocessing/flat_and_labels.py`, and their lab and aperiodic vital sign exports after `reconfigure_timeseries` in `eICU_preprocessing/timeseries.py`, saved as `timeseries_lab.csv` and `timeseries_aperiodic.csv`. We also use `diagnosis.csv.gz` and `vitalPeriodic.csv.gz` from eICU 2.0.

For HiRID, these are the imputed stage (`imputed_stage/csv`) and `general_table.csv` of HiRID 1.1.1, and `hirid_labels.csv`, with one row per admission of at least 24 hours, `mortality` from `discharge_status` in `general_table.csv`, and `circulatory_failure` equal to 1 if `Dynamic_CircFailure_12Hours` from the HiRID-ICU-Benchmark (https://github.com/ratschlab/HIRID-ICU-Benchmark) is 1 at or after hour 24.

For EHRSHOT, these are `ehrshot.csv` and the `labeled_patients.csv` of each task from the benchmark (https://github.com/som-shahlab/ehrshot-benchmark).

For each dataset and seed, training takes as input `X_train_<seed>.npy`, `X_val_<seed>.npy`, `X_test_<seed>.npy`, `y_train_<seed>.npy`, `y_val_<seed>.npy`, and `y_test_<seed>.npy` in `data/<dataset>/processed`, where each `X` has shape (samples, time steps, features) and each `y` has shape (samples, labels).

```
pip install -r requirements.txt
python -m dynagraph.preprocess --dataset mimic --config configs/preprocessing/mimic.yaml
bash run_seeds.sh mimic
python -m dynagraph.evaluate --config configs/mimic.yaml --seed 42 --checkpoint runs/mimic/seed42/best_model_seed42.pt --out eval/mimic/seed42
python -m dynagraph.aggregate --runs runs --datasets mimic
```

We ran the code with Python 3.10 and PyTorch 2.11.0 with CUDA 12.8. The datasets are `mimic`, `eicu`, `hirid`, and `ehrshot`, and `configs/<dataset>.yaml` contains the settings we use in the paper. `run_seeds.sh` trains the five seeds of the paper (42, 1992, 1709, 250, and 213). `dynagraph.evaluate` evaluates a saved checkpoint, and `dynagraph.aggregate` prints the mean and standard deviation of the test AUROC, AUPRC, F1, and sensitivity for each dataset.
