# BA-SIA

Bandwidth-Aware Sparse Incremental Aggregation for Satellite Federated Learning

This ARIS-assisted course project simulates model updates traveling along a serial path of satellite relays. BA-SIA limits each outgoing aggregate to a per-hop transmission budget and carries unsent coordinates into later rounds. The simulation uses synthetic link rates and measures update collection only.

## Run on one GPU

Use Python 3.10 or 3.11 on Linux with a CUDA-compatible GPU. Run the commands from the repository root. Change the GPU index to the single device assigned to you. If a container already exposes one GPU, keep its existing device mapping.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
python prepare.py
python aggregation.py
python -u run.py pilot
```

Preparation downloads and verifies the upstream LeNet implementation and the MNIST and Fashion-MNIST archives. The pilot checks all six policies over five rounds. For the full experiment, run the following commands in order.

```bash
python -u run.py main
python -u run.py extra
mkdir -p paper
python report.py
```

The main sweep compares six policies across two datasets and three seeds. The extra sweep varies path length, bandwidth and local sparsity on Fashion-MNIST. Training skips completed CSV files. Use a fresh working directory to repeat an experiment after changing settings.

The reporting script reads the 36 main and 45 extra runs, checks recorded rounds and writes a local summary, plots and table rows. Generated files stay outside version control.

## Attribution

The relay controller, simulation and reporting code were developed with Codex and ARIS assistance. The SIA and TC-SIA baselines were reimplemented after consulting [Mukherjee et al.'s repository](https://github.com/sourav2609/Sparse-Incremental-Aggregation/tree/995a840b0debc5ef50c8f6e7d843bf5a3eb61917). The preparation script fetches their unchanged LeNet class at that revision.

Please cite S. Mukherjee, N. Razmi, A. Dekorsy, P. Popovski and B. Matthiesen, [Sparse Incremental Aggregation in Multi-Hop Federated Learning](https://arxiv.org/abs/2407.18200), IEEE SPAWC 2024.
