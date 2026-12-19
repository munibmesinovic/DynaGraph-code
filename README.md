# DynaGraph

This repository contains the code for our paper "DynaGraph: Interpretable Dynamic Graph Learning for Temporal Electronic Health Records".

We use MIMIC-III, eICU, and HiRID from PhysioNet and EHRSHOT from Stanford, which all require credentialed access. For each dataset and seed, training takes as input `X_train_<seed>.npy`, `X_val_<seed>.npy`, `X_test_<seed>.npy`, `y_train_<seed>.npy`, `y_val_<seed>.npy`, and `y_test_<seed>.npy` in `data/<dataset>/processed`, where each `X` has shape (samples, time steps, features) and each `y` has shape (samples, labels).

```
pip install -r requirements.txt
bash run_seeds.sh mimic
python -m dynagraph.evaluate --config configs/mimic.yaml --seed 42 --checkpoint runs/mimic/seed42/best_model_seed42.pt --out eval/mimic/seed42
python -m dynagraph.aggregate --runs runs --datasets mimic
```

We ran the code with Python 3.10 and PyTorch 2.11.0 with CUDA 12.8. The datasets are `mimic`, `eicu`, `hirid`, and `ehrshot`, and `configs/<dataset>.yaml` contains the settings we use in the paper. `run_seeds.sh` trains the five seeds of the paper (42, 1992, 1709, 250, and 213), keeping the checkpoint with the highest validation AUPRC and evaluating it on the test set. `dynagraph.evaluate` evaluates a saved checkpoint, and `dynagraph.aggregate` prints the mean and standard deviation of the test AUROC, AUPRC, F1, and sensitivity for each dataset.
