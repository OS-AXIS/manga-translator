#!/usr/bin/env bash
# Installation sur un serveur GPU Ubuntu (Vast.ai) : bash install.sh
# Peut être relancé sans risque : ce qui est déjà en place n'est pas refait.
set -euo pipefail
cd "$(dirname "$0")"

if ! nvidia-smi > /dev/null; then
  echo "Aucun GPU NVIDIA visible : loue une instance avec une RTX 4090 (24 Go)." >&2
  exit 1
fi
free=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
if [ "$free" -lt 30 ] && [ ! -d .venv ]; then
  echo "Il reste ${free} Go de disque, il en faut 30 : recrée l'instance avec plus d'espace." >&2
  exit 1
fi

echo "== Paquets système"
sudo=$([ "$(id -u)" = 0 ] || echo sudo)
$sudo apt-get update -qq
$sudo apt-get install -y -qq --no-install-recommends curl ca-certificates openssl python3

echo "== Environnement Python"
export PATH="$HOME/.local/bin:$PATH"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv --torch-backend=auto -r requirements.txt  # auto : version CUDA adaptée au pilote
command -v python > /dev/null || $sudo ln -s "$(command -v python3)" /usr/local/bin/python

echo "== Claude Code (traduire avec un abonnement Claude, sans clé API)"
command -v claude > /dev/null || curl -fsSL https://claude.ai/install.sh | bash
[ -e /usr/local/bin/claude ] || $sudo ln -s "$(command -v claude)" /usr/local/bin/claude  # visible de tous les terminaux

echo "== Navigateur"
.venv/bin/playwright install --with-deps chromium

echo "== Modèles (environ 10 Go)"
.venv/bin/hf download mayocream/koharu-layout-highres model.safetensors
.venv/bin/hf download PaddlePaddle/PaddleOCR-VL-1.8 --exclude "*.py"  # poids seulement : aucun code tiers exécuté
.venv/bin/hf download black-forest-labs/FLUX.2-klein-4B \
  --include model_index.json --include "scheduler/*" --include "transformer/*" --include "vae/*"

.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'PyTorch ne voit pas le GPU'; print('GPU :', torch.cuda.get_device_name())"
echo
echo "Installation terminée. Pour traduire avec ton abonnement Claude :  claude auth login"
echo "Pour lancer l'application :  python app.py"
