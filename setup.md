# LatentDrive setup from scratch

This guide sets up the `feat/v2-demo-carla` branch from a fresh clone on Windows, Linux, or macOS. It downloads the model artifacts and V-JEPA source from Hugging Face, then starts the local app.

## Requirements

- Git
- Python 3.11 (64-bit)
- PowerShell on Windows; Bash or Zsh on Linux/macOS
- A Hugging Face account with read access to the private repositories
- Enough free disk space for the checkpoints and token cache. The optional nuScenes download can require substantially more.

Do not put Hugging Face tokens in this file, in source control, or in commands that you save. If a token was previously pasted into chat, revoke it and create a new read token. Authenticate interactively with `hf auth login`.

## 1. Clone the branch

```powershell
git clone --branch feat/v2-demo-carla https://github.com/Anmol-Joshi004/latentdrive.git
Set-Location .\latentdrive
```

## 2. Create the Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m pip install --upgrade huggingface_hub
```

The project has been tested with CPU PyTorch. NVIDIA GPU acceleration is optional; install the PyTorch build that matches the target machine's CUDA setup if GPU inference is desired.

## 3. Authenticate and download model artifacts

Log in interactively. Enter a newly created Hugging Face read token at the prompt; do not paste it into this guide or source files.

```powershell
.\.venv\Scripts\hf.exe auth login
```

The commands below assume the model repository is `tanveeiii/latentdrive-artifacts` and contains these paths:

```text
checkpoints/best_model_custom_ac_v3_residual_anchor.pt
checkpoints/vjepa2_1_vitb_dist_vitG_384.pt
data/tokens_144_cache_680scenes_causal.pt
vjepa2_official/...
```

Download only the files needed to run the app:

```powershell
$env:HF_ARTIFACT_REPO = "tanveeiii/latentdrive-artifacts"
$env:HF_ARTIFACT_ROOT = Join-Path $env:USERPROFILE "latentdrive-artifacts"

@'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_ARTIFACT_REPO"],
    repo_type="model",
    local_dir=os.environ["HF_ARTIFACT_ROOT"],
    allow_patterns=[
        "checkpoints/best_model_custom_ac_v3_residual_anchor.pt",
        "checkpoints/vjepa2_1_vitb_dist_vitG_384.pt",
        "data/tokens_144_cache_680scenes_causal.pt",
        "vjepa2_official/**",
    ],
)
'@ | .\.venv\Scripts\python.exe -
```

If the artifacts are in another Hugging Face repository or under different paths, update `HF_ARTIFACT_REPO` and the matching `allow_patterns`. The paths under `latentdrive-artifacts` must match the layout above for the default app configuration.

## 4. Configure and verify the V-JEPA source

Point `VJEPA2_ROOT` at the downloaded source checkout. Set this again in each new PowerShell window unless you choose to persist it as a Windows user environment variable.

```powershell
$env:VJEPA2_ROOT = Join-Path $env:USERPROFILE "latentdrive-artifacts\vjepa2_official"
Test-Path "$env:VJEPA2_ROOT\src\models\vision_transformer.py"
```

The check should print `True`. Verify Python can import the encoder implementation:

```powershell
.\.venv\Scripts\python.exe -c "import src.model; from src.models.vision_transformer import VisionTransformer; print('V-JEPA source OK')"
```

If the file check prints `False`, confirm the source folder name and its location in the Hugging Face repository, then adjust `VJEPA2_ROOT` and the download pattern.

## 5. Optional: download the nuScenes dataset

The token cache and predictor checkpoint are sufficient for cached-token replay and live MetaDrive. Download nuScenes only if you also want recorded camera replay. The dataset must include both the requested version metadata (for example `v1.0-mini`) and its `samples\CAM_FRONT` images. Download and redistribute it only as permitted by its license.

Set the repository ID to the Hugging Face **dataset** repository that contains your authorized nuScenes files:

```powershell
$env:HF_NUSCENES_REPO = "YOUR_ACCOUNT/YOUR_NUSCENES_DATASET"
$env:LATENTDRIVE_DATA_ROOT = "D:\datasets\nuscenes"
New-Item -ItemType Directory -Force -Path $env:LATENTDRIVE_DATA_ROOT | Out-Null

@'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_NUSCENES_REPO"],
    repo_type="dataset",
    local_dir=os.environ["LATENTDRIVE_DATA_ROOT"],
)
'@ | .\.venv\Scripts\python.exe -
```

After download, ensure `D:\datasets\nuscenes\v1.0-mini\scene.json` exists. If the repository adds another directory level, point `LATENTDRIVE_DATA_ROOT` at the directory containing `v1.0-mini`.

## 6. Install MetaDrive for live simulation

This is optional for cached-token replay, but required for the generated-scene closed loop:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements-metadrive.txt
```

The MetaDrive requirements pin compatible NumPy and OpenCV versions. On a fresh virtual environment, install them before starting the app.

## 7. Start the app

The default artifact paths are under `%USERPROFILE%\latentdrive-artifacts`. Set the V-JEPA source path and launch the app from the repository root in the same PowerShell window:

```powershell
$env:VJEPA2_ROOT = Join-Path $env:USERPROFILE "latentdrive-artifacts\vjepa2_official"
.\.venv\Scripts\python.exe .\app.py --port 8050
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). Cached replay does not load the image encoder. In **Live closed-loop MetaDrive**, start a seeded scene; use **RANDOM SCENE** for a different road layout and leave **Pedestrian crossings** checked to include walkers.

To enable recorded nuScenes camera replay, set these before launching:

```powershell
$env:LATENTDRIVE_DATA_ROOT = "D:\datasets\nuscenes"
$env:LATENTDRIVE_NUSCENES_VERSION = "v1.0-mini"
```

## Troubleshooting

- **Missing cache/checkpoint:** Confirm the three artifact files exist under `%USERPROFILE%\latentdrive-artifacts\data` and `...\checkpoints`.
- **V-JEPA source error:** Confirm `VJEPA2_ROOT` is set in the same PowerShell window used to launch the app, and that `src\models\vision_transformer.py` exists below it.
- **Hugging Face access denied:** Re-run `.\.venv\Scripts\hf.exe auth login` with an account that has read access to the private repository.
- **Slow live prediction:** CPU-only V-JEPA inference is computationally intensive. A CUDA-capable GPU can improve inference speed; cached-token replay avoids loading the image encoder.
- **Memory pressure:** The encoder checkpoint is large. Close other memory-heavy applications and ensure adequate free RAM and disk space before starting live inference.

The live trajectory controller is a demo, not a safety-validated driving policy or collision-avoidance system.

## Linux and macOS

### 1. Install prerequisites and clone

Install Git and Python 3.11 using your system package manager. For example:

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install -y git python3.11 python3.11-venv
```

```bash
# macOS with Homebrew
brew install git python@3.11
```

Then clone the demo branch:

```bash
git clone --branch feat/v2-demo-carla https://github.com/Anmol-Joshi004/latentdrive.git
cd latentdrive
```

### 2. Create the Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --upgrade huggingface_hub
```

### 3. Authenticate and download model artifacts

Authenticate interactively with a newly created Hugging Face read token. Do not put the token in this guide, shell scripts, or source control.

```bash
hf auth login
```

The following assumes the model repo is `tanveeiii/latentdrive-artifacts` and uses the artifact layout listed in the Windows instructions:

```bash
export HF_ARTIFACT_REPO="tanveeiii/latentdrive-artifacts"
export HF_ARTIFACT_ROOT="$HOME/latentdrive-artifacts"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_ARTIFACT_REPO"],
    repo_type="model",
    local_dir=os.environ["HF_ARTIFACT_ROOT"],
    allow_patterns=[
        "checkpoints/best_model_custom_ac_v3_residual_anchor.pt",
        "checkpoints/vjepa2_1_vitb_dist_vitG_384.pt",
        "data/tokens_144_cache_680scenes_causal.pt",
        "vjepa2_official/**",
    ],
)
PY
```

### 4. Configure and verify V-JEPA

```bash
export VJEPA2_ROOT="$HOME/latentdrive-artifacts/vjepa2_official"
test -f "$VJEPA2_ROOT/src/models/vision_transformer.py" && echo "V-JEPA source found"
python -c "import src.model; from src.models.vision_transformer import VisionTransformer; print('V-JEPA source OK')"
```

If the file check fails, confirm the source folder name and its location in the Hugging Face repo, then update both `VJEPA2_ROOT` and the download pattern.

### 5. Optional: download nuScenes

The token cache and predictor checkpoint are enough for cached replay and live MetaDrive. nuScenes is only needed for recorded camera replay. Download only data you are authorized to access and store.

```bash
export HF_NUSCENES_REPO="YOUR_ACCOUNT/YOUR_NUSCENES_DATASET"
export LATENTDRIVE_DATA_ROOT="$HOME/datasets/nuscenes"
mkdir -p "$LATENTDRIVE_DATA_ROOT"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["HF_NUSCENES_REPO"],
    repo_type="dataset",
    local_dir=os.environ["LATENTDRIVE_DATA_ROOT"],
)
PY
```

For camera replay, check that `$LATENTDRIVE_DATA_ROOT/v1.0-mini/scene.json` exists and that the matching `samples/CAM_FRONT` images are present. If the downloaded repo adds another directory level, set `LATENTDRIVE_DATA_ROOT` to the directory containing `v1.0-mini`.

### 6. Install MetaDrive and run

MetaDrive is required only for live generated-scene simulation:

```bash
python -m pip install -r requirements-metadrive.txt
export VJEPA2_ROOT="$HOME/latentdrive-artifacts/vjepa2_official"
# Optional, only if nuScenes camera replay was downloaded:
# export LATENTDRIVE_DATA_ROOT="$HOME/datasets/nuscenes"
# export LATENTDRIVE_NUSCENES_VERSION="v1.0-mini"
python app.py --port 8050
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). Live MetaDrive requires a desktop/display session because the simulator opens a rendered scene window; cached-token replay can run without the simulator. CPU inference is supported but can be slow.
