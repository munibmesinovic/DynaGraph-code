# DynaGraph

Code for "DynaGraph: Interpretable Dynamic Graph Learning for Temporal Electronic Health Records".

## Data

MIMIC-III, eICU, and HiRID are available on PhysioNet, and EHRSHOT from Stanford, after credentialed access. For each dataset and seed, training reads `X_train_<seed>.npy`, `X_val_<seed>.npy`, `X_test_<seed>.npy`, `y_train_<seed>.npy`, `y_val_<seed>.npy`, and `y_test_<seed>.npy` from `data/<dataset>/processed`. Each `X` array has shape (samples, time steps, features), and each `y` array has shape (samples, labels).

## Usage

```
pip install -r requirements.txt
bash run_seeds.sh mimic
python -m dynagraph.evaluate --config configs/mimic.yaml --seed 42 --checkpoint runs/mimic/seed42/best_model_seed42.pt --out eval/mimic/seed42
python -m dynagraph.aggregate --runs runs --datasets mimic
```

The code was run with Python 3.10 and PyTorch 2.11.0 with CUDA 12.8. Datasets are `mimic`, `eicu`, `hirid`, and `ehrshot`, with the settings of the paper in `configs/<dataset>.yaml`. `run_seeds.sh` trains the five seeds used in the paper (42, 1992, 1709, 250, and 213). Training keeps the checkpoint with the highest validation AUPRC and evaluates it on the test set. `dynagraph.evaluate` evaluates a saved checkpoint, and `dynagraph.aggregate` prints the mean and standard deviation of the test AUROC, AUPRC, F1, and sensitivity for each dataset.
