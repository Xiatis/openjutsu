#!/usr/bin/env bash
# Openjutsu (mask-video fork) on a RunPod pod (RunPod PyTorch template, or one that already has ComfyUI).
#
#   Install everything (ComfyUI if missing, custom nodes, models, Node.js, the proxy, the app) and start it:
#     mkdir -p /workspace && curl -fsSL https://raw.githubusercontent.com/Xiatis/openjutsu/manual-mask/runpod/setup.sh -o /workspace/setup.sh && bash /workspace/setup.sh
#   Start again after a pod restart (with a volume disk, nothing is downloaded again):
#     bash /workspace/setup.sh start
#
# Everything goes under /workspace. Running it again skips finished downloads and clones.
# On a network volume (it cannot chmod, so git, pip and npm fail there) only the models and the app's password go
# on the volume; the code is installed on the pod's own disk, so on every new pod run the full command again
# (a few minutes, nothing big is downloaded).
# The app listens on port 3000 with a password; expose HTTP port 3000 in the pod settings and open it from Connect.
set -euo pipefail

VOL=/workspace
W=$VOL
MODELS=
if ! (touch $VOL/.chmod-test && chmod 644 $VOL/.chmod-test) 2>/dev/null; then
  W=/root/openjutsu-pod
  MODELS=$VOL/models
fi
rm -f $VOL/.chmod-test
mkdir -p $W
APP=$W/openjutsu
NODE_DIR=$W/node
PROXY_VENV=$W/.venv-proxy
SYSTEM_PY=$(command -v python3)  # before PATH puts the proxy's venv first
export PATH="$NODE_DIR/bin:$PROXY_VENV/bin:$PATH"

COMFY="${COMFY:-}"
if [ -z "$COMFY" ]; then
  for d in $W/ComfyUI $W/comfyui /ComfyUI /comfyui; do [ -f "$d/main.py" ] && COMFY=$d && break; done
fi
if [ -z "$COMFY" ] && [ "${1:-}" != "start" ]; then
  echo "== ComfyUI (not found, installing the latest into $W/ComfyUI)"
  git clone -q --depth 1 https://github.com/comfyanonymous/ComfyUI.git $W/ComfyUI
  COMFY=$W/ComfyUI
  NEW_COMFY=1
fi
if [ -z "$COMFY" ] || [ ! -f "$COMFY/main.py" ]; then echo "ComfyUI not found. Run again as: COMFY=/path/to/ComfyUI bash $0"; exit 1; fi
if [ -n "$MODELS" ] && [ ! -L "$COMFY/models" ]; then
  echo "== Models folder on the network volume: $MODELS"
  mkdir -p "$MODELS"
  rm -rf "$COMFY/models"
  ln -s "$MODELS" "$COMFY/models"
fi

# ComfyUI's own Python, for the custom nodes' requirements.
PY="${PY:-}"
if [ -z "$PY" ]; then
  for p in "$COMFY/venv/bin/python" "$COMFY/.venv/bin/python" $W/venv/bin/python $W/.venv/bin/python; do [ -x "$p" ] && PY=$p && break; done
  PY=${PY:-$SYSTEM_PY}
fi

comfy_has() { curl -s -m 10 "http://127.0.0.1:8188/object_info/$1" | grep -q "\"$1\""; }

start() {
  # Start ComfyUI when nothing answers on 8188 (a template's own ComfyUI is left alone).
  if ! curl -s -m 5 -o /dev/null http://127.0.0.1:8188/system_stats; then
    (cd "$COMFY" && nohup "$PY" main.py --listen 127.0.0.1 --port 8188 > $W/comfyui.log 2>&1 &)
    echo "Starting ComfyUI (log: $W/comfyui.log)..."
    for _ in $(seq 120); do curl -s -m 5 -o /dev/null http://127.0.0.1:8188/system_stats && break; sleep 5; done
  fi
  comfy_has H3OneClickSwapPlan || { echo "ComfyUI on 127.0.0.1:8188 is not running or has not loaded the custom nodes yet. Restart ComfyUI, then run: bash $0 start"; exit 1; }
  # Next names its server process "next-server", not "next start": stop both, and wait until port 3000 is free,
  # or the new app cannot listen and the old one keeps serving the old code.
  pkill -f "comfy-api-proxy run" 2>/dev/null || true
  pkill -f "next-server|next start" 2>/dev/null || true
  for _ in $(seq 30); do ss -ltn | grep -q ":3000 " || break; sleep 1; done
  nohup comfy-api-proxy run --max-upload-mb 500 > $W/proxy.log 2>&1 &
  cd "$APP"
  nohup npx next start --hostname 0.0.0.0 -p 3000 > $W/openjutsu.log 2>&1 &
  sleep 5
  echo
  echo "Openjutsu is starting on port 3000 (logs: $W/openjutsu.log, $W/proxy.log)."
  echo "Open it from RunPod: Connect -> HTTP Service [Port 3000]. Username: openjutsu  Password: $(grep '^OPENJUTSU_PASSWORD=' "$APP/.env.local" | cut -d= -f2)"
}

if [ "${1:-}" = "start" ]; then start; exit 0; fi

echo "== ComfyUI: $COMFY (Python: $PY)"
# Keep the image's CUDA build of PyTorch: no requirements file may swap it for another build.
"$PY" -m pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > $W/torch-constraints.txt || true
export PIP_CONSTRAINT=$W/torch-constraints.txt PIP_BREAK_SYSTEM_PACKAGES=1
# Always: on a network volume ComfyUI survives a new pod, its Python packages do not.
"$PY" -m pip install -q -r "$COMFY/requirements.txt"

echo "== Custom nodes"
cd "$COMFY/custom_nodes"
for repo in Kosinkadink/ComfyUI-VideoHelperSuite kijai/ComfyUI-KJNodes D3voz/comfyui-h3-oneclick-swap ethanfel/ComfyUI-MiniMaxH3-Context-Loop \
            Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder D3voz/comfyui-websocket-reconnect-fix; do
  name=${repo#*/}
  if [ -d "$name" ]; then git -C "$name" pull -q --ff-only || true; else git clone -q --depth 1 "https://github.com/$repo.git"; fi
done
"$PY" -m pip install -q -r ComfyUI-VideoHelperSuite/requirements.txt -r ComfyUI-KJNodes/requirements.txt -r ComfyUI-Fantastic-MiniMaxH3-PromptBuilder/requirements.txt

echo "== Models (about 61 GB)"
download() { # folder, Hugging Face repo, path in the repo
  local dir="$COMFY/models/$1" file; file=$(basename "$3")
  mkdir -p "$dir"
  if [ -f "$dir/$file" ]; then echo "   have $file"; return; fi
  echo "   $file"
  curl -fL --retry 5 -C - ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$dir/$file.part" "https://huggingface.co/$2/resolve/main/$3"
  mv "$dir/$file.part" "$dir/$file"
}
download diffusion_models Comfy-Org/MiniMax-H3 diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
download loras Kijai/MiniMax-H3-experimental loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors
# The app's default H3 text encoder is an int4 file with no official download: Comfy-Org's int8 one answers to that
# name too (ComfyUI reads the quantization from the file, not its name), so the default works without a setting.
download text_encoders Comfy-Org/MiniMax-H3 text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
ln -sf qwen3vl_32b_minimax_h3_int8_convrot.safetensors "$COMFY/models/text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors"
download text_encoders Comfy-Org/Qwen3-VL text_encoders/qwen3vl_8b_int8_convrot.safetensors
download vae Comfy-Org/MiniMax-H3 vae/minimax_h3_video_vae_int8_convrot.safetensors
download vae Comfy-Org/MiniMax-H3 vae/minimax_h3_audio_vae_fp32.safetensors
# SAM 3.1, for the tabs that track people themselves (Advanced, Object swap, Simple without a mask video).
download checkpoints Comfy-Org/sam3.1 checkpoints/sam3.1_multiplex_fp16.safetensors

echo "== Node.js 22"
if ! node -e 'process.exit(+process.versions.node.split(".")[0] >= 22 ? 0 : 1)' 2>/dev/null; then
  tarball=$(curl -fsSL https://nodejs.org/dist/latest-v22.x/SHASUMS256.txt | grep -o 'node-v22[^ ]*-linux-x64.tar.xz' | head -1)
  mkdir -p "$NODE_DIR"
  curl -fsSL "https://nodejs.org/dist/latest-v22.x/$tarball" | tar -xJ -C "$NODE_DIR" --strip-components=1
fi
node -v

echo "== Openjutsu app"
if [ -d "$APP/.git" ]; then git -C "$APP" pull -q --ff-only; else git clone -q -b manual-mask https://github.com/Xiatis/openjutsu.git "$APP"; fi
cd "$APP"
if [ ! -f .env.local ]; then
  # The password is kept on the volume, so it stays the same on every new pod.
  [ -s $VOL/.openjutsu-password ] || head -c 18 /dev/urandom | base64 | tr -d '/+=' > $VOL/.openjutsu-password
  cp .env.example .env.local
  sed -i "s/^OPENJUTSU_PASSWORD=.*/OPENJUTSU_PASSWORD=$(cat $VOL/.openjutsu-password)/" .env.local
fi
npm ci --no-audit --no-fund
npm run build

echo "== comfy-api-proxy"
[ -x "$PROXY_VENV/bin/python" ] || "$SYSTEM_PY" -m venv "$PROXY_VENV"
"$PROXY_VENV/bin/python" -m pip install -q comfy-api-proxy==0.1.6
"$PROXY_VENV/bin/python" "$APP/patch_proxy.py"

echo
start
