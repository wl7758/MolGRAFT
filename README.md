# MolGRAFT: Molecular Graph Residual Augmentation with Feature-Grounded Text

MolGRAFT combines a pretrained MolMCL molecular graph encoder with feature-grounded textual descriptions. Frozen language-model embeddings are adapted by a lightweight text branch and integrated with hierarchical graph states through residual cross-modal augmentation. Prototype-response regularization supplies the auxiliary alignment signal.

![MolGRAFT model workflow](assets/model_workflow.png)

## Supported tasks

| Setting | Datasets | Metric | Main config |
|---|---|---|---|
| Single-task classification | BACE, BBBP, HIV | ROC-AUC | `configs/config_classification.yaml` |
| Multitask classification | ClinTox, SIDER, Tox21, ToxCast | Macro ROC-AUC over valid tasks | `configs/config_multitask_full_aux03.yaml` |
| Regression | ESOL, FreeSolv, Lipophilicity | RMSE / MAE | `configs/config_regression_best.yaml` |

The paper-facing protocol uses an 80/10/10 split, split seed 42, and five training seeds from 2025 through 2029.

## What is included

```text
configs/                  Paper-facing task configurations
core/engine/              Training and evaluation utilities
data/                     Dataset and text/graph preprocessing
data_processing/          Runtime data loaders and split logic
main/                     Single-task and multitask entry points
models/                   MolGRAFT and MolMCL model definitions
scripts/                  One-command environment setup, dataset download, and repository checks
requirements-tested.txt   Dependency versions verified by the end-to-end release check
```

Raw datasets, processed tensors, generated descriptions, text embeddings, run checkpoints, logs, and local model caches are intentionally excluded from Git.

## Quick start

Run all commands from the repository root unless a step explicitly says otherwise.

### 1. Clone the repository and obtain the checkpoint

The pretrained MolMCL checkpoint is not redistributed in this repository. Download the GIN checkpoint from the [official MolMCL checkpoint folder](https://drive.google.com/drive/folders/1G_Yejbv8LCkV5guSf1WOJq2v3Nx55e58), linked by the [official MolMCL repository](https://github.com/yuewan2/MolMCL), and place it at `checkpoint/zinc-gnn_best.pt`.

```bash
git clone https://github.com/wl7758/MolGRAFT.git
cd MolGRAFT
mkdir -p checkpoint
```

The checkpoint used for the reported experiments has size 18,149,433 bytes and SHA256:

```text
35E293C53F9FD78BE91A1D16DE39DD3EBF9BE2BD4C3625D2EB918A55F8925971
```

The three supplied task configurations already point to this path. If the official download has a different filename, rename it to `zinc-gnn_best.pt`.

### 2. Create the Python environment

Python 3.10 is required. On Windows, the recommended one-command setup is:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1
conda activate molgraft
```

The script creates `molgraft`, installs the tested dependency versions, selects the official PyTorch CUDA 13.0 wheel when an NVIDIA GPU is detected, and verifies PyTorch, PyTorch Geometric, CUDA, and the GPU name. The CUDA wheel is approximately 1.9 GB, so the first installation may take several minutes.

Useful options:

```powershell
# Clean rebuild
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -Recreate

# CPU-only installation
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -ComputePlatform cpu

# Explicit CUDA wheel channel
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_environment.ps1 -ComputePlatform cu126
```

The default tested stack is Python 3.10.20, PyTorch 2.12.1, CUDA wheel `cu130`, and PyTorch Geometric 2.8.0. Override `-ComputePlatform` if the target machine requires another official PyTorch wheel.

Manual fallback:

```powershell
conda env create -f environment.yml
conda activate molgraft
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-tested.txt
```

For CPU-only use, replace the PyTorch index URL suffix with `cpu`. Linux users should select a wheel compatible with their driver from the official PyTorch installation page, then install `requirements-tested.txt`. `requirements.txt` remains available as a less strictly pinned alternative.

Verify the runtime:

```bash
python -c "import torch, torch_geometric; print('torch:', torch.__version__); print('pyg:', torch_geometric.__version__); print('cuda:', torch.cuda.is_available())"
```

### 3. Verify the source package

```bash
python scripts/verify_repository.py
```

This command checks required source files, parses the YAML configs, compiles all Python sources, and rejects common generated/private artifacts. If the external checkpoint is present, its hash is also validated.

### 4. Prepare one dataset

The training commands require processed graph tensors and SciBERT text embeddings. A fresh clone does **not** contain these generated files.

Download a raw dataset into `data/`:

```bash
python -X utf8 scripts/download_datasets.py --datasets bace --output-dir data
```

The paper’s text modality uses structure-grounded descriptions generated through a DeepSeek-compatible API and then encoded with SciBERT. Set the API key before preprocessing. API usage can incur cost.

PowerShell:

```powershell
$env:PYTHONUTF8 = "1"
$env:DEEPSEEK_API_KEY = "<your-key>"
Push-Location data
python -X utf8 process_raw_datasets.py `
  --dataset bace `
  --model scibert `
  --scibert_path allenai/scibert_scivocab_uncased
Pop-Location
```

Bash:

```bash
export DEEPSEEK_API_KEY="<your-key>"
cd data
python process_raw_datasets.py \
  --dataset bace \
  --model scibert \
  --scibert_path allenai/scibert_scivocab_uncased
cd ..
```

Run `process_raw_datasets.py` from inside `data/`. For BACE, the resulting layout must include:

```text
data/
  bace.csv
  processed_bace/
    bace_cleaned_for_text.csv
    bace_deepseek_text.json
    bace_full_graphs_molmcl_super_rich.pt
    bace_full_text_embeddings_scibert.pt
```

Graph rows and text-embedding rows must have identical order and count. Do not combine graph and text caches from different filtering or preprocessing runs.

The DeepSeek-hosted model is an external service that evolves over time. This repository therefore targets **executable reproduction**: the same pipeline should download data, generate valid descriptions, build aligned graph/text tensors, and train successfully. Newly generated descriptions and final metrics are not expected to match an earlier run exactly, even with the same prompt and seeds. A frozen description JSON or embedding cache is only required when comparing exact historical numbers; it is not required to run the code.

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

PowerShell accepts the same command on one line, or with backticks instead of backslashes. A successful run prints the train/validation/test split summary, epoch metrics, the selected checkpoint, and a final test summary.

## Full experiments

### Single-task classification

```bash
python -u main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --base_seed 2025 --num_runs 5 --alignment_loss_weight 0.7 --contrastive_loss_weight 0.7
python -u main/main.py --config_file configs/config_classification.yaml --dataset bbbp --text_model scibert --base_seed 2025 --num_runs 5 --alignment_loss_weight 0.7 --contrastive_loss_weight 0.7
python -u main/main.py --config_file configs/config_classification.yaml --dataset hiv  --text_model scibert --base_seed 2025 --num_runs 5 --alignment_loss_weight 0.7 --contrastive_loss_weight 0.7
```

The explicit `0.7/0.7` auxiliary-loss overrides reproduce the original single-task classification command. Command-line values take precedence over the `0.9/0.9` defaults in the reusable YAML template.

### Regression

```bash
python -u main/main.py --config_file configs/config_regression_best.yaml --dataset esol          --text_model scibert --base_seed 2025 --num_runs 5
python -u main/main.py --config_file configs/config_regression_best.yaml --dataset freesolv      --text_model scibert --base_seed 2025 --num_runs 5
python -u main/main.py --config_file configs/config_regression_best.yaml --dataset lipophilicity --text_model scibert --base_seed 2025 --num_runs 5
```

### Multitask classification

```bash
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset clintox --text_model scibert --seed 2025 --runs 5
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset sider   --text_model scibert --seed 2025 --runs 5
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset tox21   --text_model scibert --seed 2025 --runs 5
python -u main/main_multitask.py --config_file configs/config_multitask_full_aux03.yaml --dataset toxcast --text_model scibert --seed 2025 --runs 5
```

The commands report the mean and population standard deviation over seeds 2025–2029. Best-validation checkpoints are saved under `runs/`, which is ignored by Git.

## Ablations

The single-task entry point supports the principal matched ablations:

```bash
# Graph only
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --ablation_mode graph_only

# Text only
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --ablation_mode text_only

# Direct graph-text concatenation
python main/main.py --config_file configs/config_classification.yaml --dataset bace --text_model scibert --concat_fusion_ablation
```

## Common problems

### `Missing processed files in .../data/processed_<dataset>`

The raw CSV alone is not sufficient. Complete the preprocessing step and confirm that both the MolMCL graph tensor and SciBERT embedding tensor exist under `data/processed_<dataset>/`.

### `Missing DEEPSEEK_API_KEY`

Set `DEEPSEEK_API_KEY` in the same terminal session used to launch preprocessing. Do not commit keys, `.env` files, or credentials.

### SciBERT cannot be downloaded

The preprocessing command downloads `allenai/scibert_scivocab_uncased` from Hugging Face unless `--scibert_path` points to a complete local model directory. Check network access or provide a local path.

### CUDA is unavailable or PyTorch Geometric fails to import

Use `scripts/setup_environment.ps1` with the appropriate `-ComputePlatform`. A plain `pip install torch` may select a CPU wheel even on an NVIDIA machine. CPU execution is possible but substantially slower for full experiments.

### `UnicodeEncodeError` on Windows

The dataset tools print Unicode progress markers. Set `$env:PYTHONUTF8="1"` in the PowerShell session or launch the command with `python -X utf8`, as shown above.

### MolMCL checkpoint is missing

Download the GIN checkpoint from the official MolMCL checkpoint folder, save it as `checkpoint/zinc-gnn_best.pt`, and rerun `python scripts/verify_repository.py`.

## Reproducibility notes

- Split ratio: 80/10/10.
- Split seed: 42.
- Training seeds: 2025, 2026, 2027, 2028, and 2029.
- Classification selection/reporting metric: ROC-AUC.
- Regression targets are standardized for optimization and transformed back for reported RMSE/MAE.
- Multitask labels equal to `-1` are treated as missing and excluded from loss and metric calculations.
- DeepSeek-generated descriptions are dynamic external inputs. Re-running preprocessing validates the pipeline but does not guarantee identical text embeddings or metrics.
- Keep base-model results separate from ensembles, stacking, or other post-processing.

## Third-party components

The MolMCL encoder implementation and pretrained checkpoint are derived from the [official MolMCL project](https://github.com/yuewan2/MolMCL). Dataset files are obtained from public MoleculeNet/DeepChem mirrors and are not redistributed here.

## Citation

Citation metadata will be added after the manuscript title, author order, venue, and DOI/arXiv identifier are final.

## License

No public license is granted by this repository. The copyright holder must select and add a `LICENSE` file before publishing the repository. Without a license, other users do not receive permission to reuse, modify, or redistribute the code.
