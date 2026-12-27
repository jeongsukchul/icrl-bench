#!/bin/bash
# One-time setup for the original-protocol experiments: the public ASTEROID code at the commit we compare against, and its Python environment.
# Both go under $ICRL_WORK (default: icrl-own next to this checkout), never into Git.
here=$(cd "$(dirname "$0")" && pwd)
work=${ICRL_WORK:-$(cd "$here/../../.." && pwd)/icrl-own}
mkdir -p "$work/orig" "$work/out/logs" "$work/tmp"; cd "$work/orig"
[ -d asteroid ] || { git clone https://github.com/WEIRDLabUW/asteroid.git && git -C asteroid checkout 95eee5ee66488af3aaa0aa55a09ae163b1ca3778; }
[ -x venv/bin/python ] || { python3 -m venv venv && venv/bin/pip install -q --upgrade pip && venv/bin/pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 \
  && venv/bin/pip install -q "numpy<2" "transformers>=4.30,<5" tqdm wandb matplotlib scipy gym==0.23.1 imageio pillow pyyaml; }
venv/bin/python -c "import torch, transformers, gym; print(torch.__version__, torch.cuda.is_available())"
