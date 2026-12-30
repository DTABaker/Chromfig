# Server environment for the VLM pilot (bash; source it, then call server_env_setup).
#
#   source kit/server_env.sh && server_env_setup [provenance dir]
#
# Builds the vLLM environment on node-local disk from the lock file if it is not there yet (about 4 minutes,
# 11 GB; compute nodes have internet for pip), reuses it when the same lock was installed before on this node,
# puts it first on PATH, and sets the offline and no-telemetry variables. Caches (pip, vLLM, torch.compile,
# Triton) go to node-local disk too, so that nothing is written outside $CHROMFIG_VLM_ROOT and /tmp.
#
# Variables (defaults for the cluster):
#   CHROMFIG_VLM_ROOT   /project/<account>/chromfig_vlm  (shared disk; holds hf/, kit/, results/)
#   SERVER_LOCK_FILE    $KIT_DIR/vllm0191_cu129.lock   (pip freeze of a checked environment)
#   SERVER_BASE_PYTHON  /project/<account>/miniconda3/bin/python (3.13; only used to create the venv)
#   NODE_TMP            /tmp/chromfig_vlm_<uid>        (node-local; wiped after the job)
#   SERVER_VENV         $NODE_TMP/venv_vllm0191
#   TORCH_INDEX_URL     https://download.pytorch.org/whl/cu129

server_env_setup() {
  local prov="${1:-}"
  : "${CHROMFIG_VLM_ROOT:?set CHROMFIG_VLM_ROOT (site.env)}"
  : "${KIT_DIR:=$CHROMFIG_VLM_ROOT/kit}"
  : "${SERVER_LOCK_FILE:=$KIT_DIR/vllm0191_cu129.lock}"
  : "${SERVER_BASE_PYTHON:?set SERVER_BASE_PYTHON (site.env)}"
  : "${NODE_TMP:=/tmp/chromfig_vlm_$(id -u)}"
  : "${SERVER_VENV:=$NODE_TMP/venv_vllm0191}"
  : "${TORCH_INDEX_URL:=https://download.pytorch.org/whl/cu129}"
  export CHROMFIG_VLM_ROOT KIT_DIR NODE_TMP SERVER_VENV

  # --- offline, no telemetry, caches on node-local disk ---------------------------------------
  export HF_HOME="${HF_HOME:-$CHROMFIG_VLM_ROOT/hf}"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_DATASETS_OFFLINE=1
  export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1
  export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
  export XDG_CACHE_HOME="$NODE_TMP/cache" XDG_CONFIG_HOME="$NODE_TMP/config"
  export VLLM_CACHE_ROOT="$NODE_TMP/cache/vllm" TRITON_CACHE_DIR="$NODE_TMP/cache/triton"
  export TORCHINDUCTOR_CACHE_DIR="$NODE_TMP/cache/inductor" PIP_CACHE_DIR="$NODE_TMP/cache/pip"
  # caches that default to $HOME rather than XDG_CACHE_HOME (FlashInfer JIT workspace, CUDA PTX JIT cache)
  export FLASHINFER_WORKSPACE_BASE="$NODE_TMP" CUDA_CACHE_PATH="$NODE_TMP/cache/nv"
  export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
  mkdir -p "$NODE_TMP" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" || { echo "[server_env] cannot create $NODE_TMP" >&2; return 1; }

  [[ -f "$SERVER_LOCK_FILE" ]] || { echo "[server_env] lock file not found: $SERVER_LOCK_FILE" >&2; return 1; }
  local want have marker="$SERVER_VENV/.chromfig_lock_sha256"
  want="$(sha256sum "$SERVER_LOCK_FILE" | cut -d' ' -f1)"
  have="$(cat "$marker" 2>/dev/null || true)"
  if [[ "$have" == "$want" && -x "$SERVER_VENV/bin/vllm" ]]; then
    echo "[server_env] reusing $SERVER_VENV (lock $want)"
  else
    echo "[server_env] building $SERVER_VENV from $SERVER_LOCK_FILE (lock $want); base python $SERVER_BASE_PYTHON"
    local t0; t0=$(date +%s)
    rm -rf "$SERVER_VENV"
    "$SERVER_BASE_PYTHON" -m venv "$SERVER_VENV" || { echo "[server_env] venv creation failed" >&2; return 1; }
    "$SERVER_VENV/bin/python" -m pip install --no-input -r "$SERVER_LOCK_FILE" --extra-index-url "$TORCH_INDEX_URL" \
      || { echo "[server_env] pip install from the lock file FAILED (see the lines above)" >&2; return 1; }
    "$SERVER_VENV/bin/python" -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)' \
      || { echo "[server_env] the new environment cannot import vllm/torch/transformers" >&2; return 1; }
    [[ -x "$SERVER_VENV/bin/vllm" ]] || { echo "[server_env] no vllm executable in $SERVER_VENV/bin" >&2; return 1; }
    echo "$want" > "$marker"
    echo "[server_env] built in $(( $(date +%s) - t0 )) s"
  fi
  export VIRTUAL_ENV="$SERVER_VENV" PATH="$SERVER_VENV/bin:$PATH"
  if [[ -n "$prov" ]]; then
    mkdir -p "$prov"
    {
      echo "server_venv=$SERVER_VENV"; echo "lock_file=$SERVER_LOCK_FILE"; echo "lock_sha256=$want"
      echo "base_python=$SERVER_BASE_PYTHON"; echo "hf_home=$HF_HOME"
      "$SERVER_VENV/bin/python" -c 'import sys, vllm, torch, transformers; print("python", sys.version.split()[0]); print("vllm", vllm.__version__); print("torch", torch.__version__, "cuda", torch.version.cuda, "cuda_available", torch.cuda.is_available()); print("transformers", transformers.__version__)' 2>&1
    } > "$prov/server_env.txt"
    "$SERVER_VENV/bin/python" -m pip freeze > "$prov/server_pip_freeze.txt" 2>&1 || true
  fi
  return 0
}
