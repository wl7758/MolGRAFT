# MolGRAFT: Molecular Graph Residual Augmentation with Feature-Grounded Text for Molecular Property Prediction

MolGRAFT predicts molecular properties from molecular graphs and descriptions generated from the same structures. A pretrained MolMCL graph encoder and a trainable text branch exchange information at four layers. Each prediction head uses the text to weight atom features, and learned weights combine the layer predictions. Semantic prototypes regularize the two branches. Structural templates selected from the training set correct the final predictions.

![MolGRAFT model workflow](assets/model_workflow.png)

## Supported datasets

| Task | Datasets | Metric | Main config |
|---|---|---|---|
| Classification | BACE, BBBP<br>ClinTox, Tox21, SIDER, ToxCast | ROC-AUC | [`configs/config_classification.yaml`](configs/config_classification.yaml)<br>[`configs/config_multitask_full_aux03.yaml`](configs/config_multitask_full_aux03.yaml) |
| Regression | ESOL, FreeSolv, Lipophilicity | RMSE | [`configs/config_regression_best.yaml`](configs/config_regression_best.yaml) |

Each dataset uses a [fixed scaffold split](configs/scaffold_splits.json) with approximately 80% of molecules for training, 10% for validation and 10% for testing.

## What is included

```text
configs/                  Training configurations and fixed scaffold indices
core/engine/              Training and evaluation utilities
data/                     Dataset and text/graph preprocessing
data_processing/          Runtime data loaders and split logic
main/                     Classification and regression entry points
models/                   MolGRAFT encoders, prediction heads and structural correction
scripts/                  Environment setup, data preparation and repository checks
requirements-tested.txt   Dependency versions verified by the end-to-end release check
```

Raw datasets, processed tensors, generated descriptions, text embeddings, run checkpoints, logs, and local model caches are intentionally excluded from Git.

## Quick start

Run all commands from the repository root unless a step explicitly says otherwise.

### 1. Clone the repository and obtain the checkpoint

Access to this private repository requires an authorized GitHub account. Download the GIN checkpoint from [MolMCL](https://github.com/yuewan2/MolMCL) and place it at `checkpoint/zinc-gnn_best.pt`.

```bash
git clone https://github.com/wl7758/MolGRAFT.git
cd MolGRAFT
mkdir -p checkpoint
```

The reported experiments used a checkpoint of 18,149,433 bytes with the following SHA256 digest.

```text
35E293C53F9FD78BE91A1D16DE39DD3EBF9BE2BD4C3625D2EB918A55F8925971
```

The supplied configurations already point to this path. If the official download has a different filename, rename it to `zinc-gnn_best.pt`.

### 2. Create the Python environment

Use Python 3.10. On Windows, run the setup script in PowerShell.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1
conda activate molgraft
```

The script creates `molgraft`, installs the tested dependency versions, selects the official PyTorch CUDA 13.0 wheel when an NVIDIA GPU is detected, and verifies PyTorch, PyTorch Geometric, CUDA, and the GPU name. The CUDA wheel is approximately 1.9 GB, so the first installation may take several minutes.

The script also supports the following options.

```powershell
# Clean rebuild
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -Recreate

# CPU-only installation
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -ComputePlatform cpu

# Explicit CUDA wheel channel
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -ComputePlatform cu126
```

The default tested stack is Python 3.10.20, PyTorch 2.12.1, CUDA wheel `cu130`, and PyTorch Geometric 2.8.0. Override `-ComputePlatform` if the target machine requires another official PyTorch wheel.

For manual setup, run the following commands.

```powershell
conda env create -f environment.yml
conda activate molgraft
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-tested.txt
```

For CPU-only use, replace the PyTorch index URL suffix with `cpu`. Linux users should select a wheel compatible with their driver from the official PyTorch installation page, then install `requirements-tested.txt`. `requirements.txt` remains available as a less strictly pinned alternative.

Check the installed versions and CUDA availability.

```bash
python -c "import torch, torch_geometric; print('torch:', torch.__version__); print('pyg:', torch_geometric.__version__); print('cuda:', torch.cuda.is_available())"
```

### 3. Verify the source package

```bash
python scripts/verify_repository.py
```

Run this check before generating data. It checks the source files, dataset lists, split indices and Python syntax, flags generated files and verifies the external checkpoint when present.

### 4. Prepare one dataset

The training commands require processed graph tensors and text embeddings. A fresh clone does **not** contain these generated files.

The example below uses BACE. To prepare another dataset, replace `bace` with its lowercase name in the download, preprocessing and split commands.

```bash
python -X utf8 scripts/download_datasets.py --datasets bace --output-dir data
```

The [text generation script](data/user_text_scripts/sdf_to_deepseek_desc2.py) sends canonical SMILES to `deepseek-chat` with a fixed prompt and temperature 0.2. SciBERT encodes the descriptions into frozen 768-dimensional sentence vectors. Set `DEEPSEEK_API_KEY` in the current shell before preprocessing. API usage may incur charges.

**PowerShell**

```powershell
$env:PYTHONUTF8 = "1"
$env:DEEPSEEK_API_KEY = "<your-key>"
Push-Location data
python -X utf8 process_raw_datasets.py `
  --dataset bace `
  --model scibert --scibert_path allenai/scibert_scivocab_uncased
Pop-Location
python -X utf8 scripts/prepare_splits.py --datasets bace
```

**Bash**

```bash
export DEEPSEEK_API_KEY="<your-key>"
cd data
python process_raw_datasets.py \
  --dataset bace \
  --model scibert --scibert_path allenai/scibert_scivocab_uncased
cd ..
python scripts/prepare_splits.py --datasets bace
```

Run `process_raw_datasets.py` inside `data/` and `scripts/prepare_splits.py` from the repository root. If you already have matching graph and text tensors in `data/processed_bace/`, run only the split command. It reads local files without calling the text service. The resulting BACE directory layout is shown below.

```text
data/
  bace.csv
  processed_bace/
    bace_cleaned_for_text.csv
    bace_deepseek_text.json
    bace_full_graphs_molmcl_super_rich.pt
    bace_full_text_embeddings_scibert.pt
  aligned/processed_bace/
    bace_cleaned_for_text.csv
    bace_full_graphs_molmcl_super_rich.pt
    bace_full_text_embeddings_scibert.pt
    split.csv
    split.json
```

The split command checks graph IDs, labels, missing values and molecule identities. It reorders the graph and text rows together. The fixed splits contain 1,477 molecules for ClinTox, 8,576 for ToxCast and 916 of the 1,128 source rows for ESOL. Tox21 preprocessing normalizes explicit hydrogens on aluminum in eight records.

Prepare each dataset before training. Generated descriptions can change as the external service evolves. Exact comparisons require the original descriptions or matching cached embeddings.

### 5. Run a one-epoch smoke test

```bash
python -u main/main.py \
  --config_file configs/config_classification.yaml \
  --dataset bace \
  --text_model scibert \
  --base_seed 2025 \
  --num_runs 1 \
  --num_epochs 1 \
  --run_tag smoke_bace
```

PowerShell accepts the same command on one line, or with backticks instead of backslashes. A successful run prints the split digest, epoch metrics, best validation epoch and test summary.

## Full experiments

### Classification

BACE and BBBP have one binary endpoint per molecule.

```bash
python -u main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --base_seed 2025 --num_runs 5
python -u main/main.py --config_file configs/config_classification.yaml --dataset bbbp --text_model scibert --base_seed 2025 --num_runs 5
```

ClinTox, Tox21, SIDER and ToxCast have multiple binary endpoints. The reported ROC-AUC is the mean over endpoints with both positive and negative labels in the evaluated split.

```bash
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset clintox --text_model scibert --seed 2025 --runs 5
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset tox21   --text_model scibert --seed 2025 --runs 5
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset sider   --text_model scibert --seed 2025 --runs 5
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset toxcast --text_model scibert --seed 2025 --runs 5
```

### Regression

```bash
python -u main/main.py --config_file configs/config_regression_best.yaml --dataset esol          --text_model scibert --base_seed 2025 --num_runs 5
python -u main/main.py --config_file configs/config_regression_best.yaml --dataset freesolv      --text_model scibert --base_seed 2025 --num_runs 5
python -u main/main.py --config_file configs/config_regression_best.yaml --dataset lipophilicity --text_model scibert --base_seed 2025 --num_runs 5
```

The commands report means and sample standard deviations across five runs. The checkpoint with the highest validation ROC-AUC or lowest validation RMSE is saved under `runs/` and evaluated once on the test set.

## Ablations

The following commands run the four ablations on BACE. For `cross_attention`, first add the frozen SciBERT token states from the same descriptions with `--with-tokens`. This step reuses the cached text and makes no DeepSeek requests.

```bash
# Graph only
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --ablation_mode graph_only

# Text only
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --ablation_mode text_only

# Cross attention between atoms and text tokens
python scripts/prepare_splits.py --datasets bace --with-tokens
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --ablation_mode cross_attention

# Without semantic prototypes and structural correction
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --ablation_mode without_prototype
```

The graph-only and text-only runs disable prototype losses and structural correction. Cross attention retains both and replaces the global exchange and atom readout with bidirectional atom–token attention. To isolate structural correction, set `readout.structural_gain` to `0` with `ablation.mode` set to `full`. The original concatenation control remains available with `--concat_fusion_ablation`.

## Common problems

### Missing graph, text or split files

The training scripts read `data/aligned/processed_<dataset>/`. If you only have the original tensors under `data/processed_<dataset>/`, run the split command in step 4. If verification fails, check that the CSV, graph tensors and text embeddings contain the same molecules in the same order.

### `Missing DEEPSEEK_API_KEY`

Set `DEEPSEEK_API_KEY` in the same terminal session used to launch preprocessing. Do not commit keys, `.env` files, or credentials.

### Text encoder cannot be downloaded

The preprocessing command downloads the configured text encoder unless the encoder path points to a complete local model directory. Check network access or provide a local path.

### CUDA is unavailable or PyTorch Geometric fails to import

Use `scripts/setup_environment.ps1` with the appropriate `-ComputePlatform`. A plain `pip install torch` may select a CPU wheel even on an NVIDIA machine. CPU execution is possible but substantially slower for full experiments.

### `UnicodeEncodeError` on Windows

The dataset tools print Unicode progress markers. Set `$env:PYTHONUTF8="1"` in the PowerShell session or launch the command with `python -X utf8`, as shown above.

### Graph checkpoint is missing

Download the GIN checkpoint from the upstream checkpoint source, save it as `checkpoint/zinc-gnn_best.pt`, and rerun `python scripts/verify_repository.py`.

## Reproducibility notes

- The [training configurations](configs/) use MolMCL (GIN), SciBERT, four interaction layers, two rounds per layer and learnable softmax weights over layer predictions.
- AdamW starts at a learning rate of `8e-5` with weight decay `1e-4`, cosine annealing, batch size 256 and 100 epochs. Training drops the last incomplete batch for BACE, BBBP and the regression datasets. It keeps that batch for the other classification datasets.
- All runs use the same split for each dataset. The training seed does not change split membership.
- The atom readout scale is 0.375. The [structural correction](models/structural_prototype.py) selects 96 training templates using 25% Morgan fingerprint similarity and 75% descriptor similarity. It fits ridge coefficients with penalty 2.0 to training residuals each epoch and applies a gain of 2.0 during evaluation.
- Each configuration weights prediction, alignment and prototype contrast differently. The weights are `0.9/0.9/0.9` for BACE and BBBP, `0.9/0.3/0.3` for the other classification datasets and `1.0/0.05/0.05` for regression. BACE and BBBP use five prediction-only epochs and regression uses 30, followed by a 20-epoch warmup for the auxiliary losses.
- Missing endpoint labels are stored as `-1` and excluded from ROC-AUC. Multiply scores on the 0–1 scale by 100 to express ROC-AUC as a percentage.
- Regression uses a gated 95-descriptor branch. Training data determine the descriptor and target standardization. Reported RMSE and MAE use the original target units.
