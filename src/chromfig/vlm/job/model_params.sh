# Settings of the chosen model for the VLM pilot. Sourced (bash) by run_stages.sh (the multi-stage job,
# kit/pilot_job.slurm) and by job_template.slurm (the older one-run job). Every value can be overridden from
# the environment at submission, e.g.  sbatch --export=ALL,SHARDS=6 kit/pilot_job.slurm
# Facts behind the values: README.md, "The cluster job" (step 2, "Why") and "Runs of 2026-11-12".
# (Comments corrected on 2026-11-13; the copy of this file on the cluster keeps the earlier, wrong reason for the
# first probe's crash until the kit is uploaded again. No value or behaviour changed.)

# --- model ---------------------------------------------------------------------------------
: "${MODEL_ID:=Qwen/Qwen3.8-27B-FP8}"                                   # Hugging Face repository
: "${MODEL_REVISION:=c3a462cc3d38cf351f3b26cbd763469eeb74ef81}"         # pinned commit; snapshot already in $HF_HOME
: "${MODEL_NAME:=Qwen/Qwen3.8-27B-FP8}"   # name the client sends; the server serves the model under this name

# --- server --------------------------------------------------------------------------------
# Environment: vLLM 0.19.1 + torch 2.10.0 (CUDA 12.9 build) + transformers 5.22.2 from the lock file, built on
# node-local /tmp by kit/server_env.sh (vLLM >= 0.22 needs CUDA 13, which driver 560.28.03 cannot run).
: "${SERVER_ENV_SETUP:=source \"\$KIT_DIR/server_env.sh\" && server_env_setup}"
: "${SERVER_VERSION_CMD:=vllm --version; python -m pip freeze}"

# Option sets tried in order by kit/start_server.sh (one per line: name|client max tokens|run-folder suffix|options).
# Why --max-num-seqs 16: the first GPU probe (job 298116, default max_num_seqs) ran out of memory at start-up, and
# NOT because of the image size. Without --enforce-eager, vLLM 0.19.1 profiles CUDA-graph memory at start-up with a
# minimal KV cache of max_cudagraph_capture_size blocks: 512 with the default max_num_seqs (server log "Overriding
# num_gpu_blocks=0 with num_gpu_blocks_override=512"). For this hybrid model an attention block holds 784 tokens and
# a token takes 4096 bytes per full-attention layer (16 of the 64 layers): 784 x 4096 B x 512 = 1.53 GiB per layer.
# The allocation failed at the 12th layer's tensor (28.51 GiB weights + 11 x 1.53 GiB = 45.35 GiB, 45.51 GiB in use).
# With --max-num-seqs 16 the profiling cache has 32 blocks and fits: job 300029 had option set 1 (capA_maxpixels)
# ready after 519 s with 43,968 of 49,140 MiB in use (its log: num_gpu_blocks_override=32).
# Why the image cap: the image processor allows 16,777,216-pixel images (16,384 image tokens) and video by default;
# the client never sends more than 1536 px on the long side (2,359,296 pixels, 2,304 image tokens), so video is
# disabled and the image size capped to what the client sends (this bounds the token budget below; it was not the
# cause of the probe's crash).
# Which spelling of the cap vLLM 0.19.1 honours is not known: both are tried. A checker request needs about
# 2 x 2,304 image tokens + ~2,000 prompt tokens + up to 8,192 output tokens (~14,800) < 16,384.
# The last two sets have a smaller context, so the client's max tokens drop to 5120 (the pilot put their answers in
# run folders with the suffix _ctx12k). The chromfig job (run_stages.sh) does NOT try them: it writes every answer to
# the fixed folders reader/ and checker/, and the client's resume key does not hold max tokens, so answers made with
# 5120 would mix there with 8192-token answers. run_stages.sh skips every set whose max-tokens field is neither empty
# nor 8192, and stops with exit code 2 when READER_MAX_TOKENS or CHECKER_MAX_TOKENS is not 8192.
# An empty max-tokens field keeps READER_MAX_TOKENS / CHECKER_MAX_TOKENS.
if [[ -z "${SERVER_OPTION_SETS+set}" ]]; then
SERVER_OPTION_SETS='capA_maxpixels||| --max-model-len 16384 --max-num-seqs 16 --limit-mm-per-prompt {"image": 2, "video": 0} --mm-processor-kwargs {"max_pixels": 2359296}
capB_size||| --max-model-len 16384 --max-num-seqs 16 --limit-mm-per-prompt {"image": 2, "video": 0} --mm-processor-kwargs {"size": {"longest_edge": 2359296, "shortest_edge": 65536}}
capA_maxpixels_eager||| --max-model-len 16384 --max-num-seqs 16 --enforce-eager --limit-mm-per-prompt {"image": 2, "video": 0} --mm-processor-kwargs {"max_pixels": 2359296}
capB_size_eager||| --max-model-len 16384 --max-num-seqs 16 --enforce-eager --limit-mm-per-prompt {"image": 2, "video": 0} --mm-processor-kwargs {"size": {"longest_edge": 2359296, "shortest_edge": 65536}}
capA_maxpixels_eager_ctx12k|5120|_ctx12k| --max-model-len 12288 --max-num-seqs 8 --enforce-eager --gpu-memory-utilization 0.92 --limit-mm-per-prompt {"image": 2, "video": 0} --mm-processor-kwargs {"max_pixels": 2359296}
capB_size_eager_ctx12k|5120|_ctx12k| --max-model-len 12288 --max-num-seqs 8 --enforce-eager --gpu-memory-utilization 0.92 --limit-mm-per-prompt {"image": 2, "video": 0} --mm-processor-kwargs {"size": {"longest_edge": 2359296, "shortest_edge": 65536}}'
fi
# JSON values in the option sets are written without shell quotes: start_server.sh splits each line into
# arguments itself (a {...} group is one argument), so no shell evaluation of the line takes place.

# One-run job (job_template.slurm + run_pilot.sh): the first option set as a single command.
# (not written as ${SERVER_CMD:=...}: the braces of {PORT} and of the JSON would end that expansion early)
if [[ -z "${SERVER_CMD:-}" ]]; then
  SERVER_CMD="vllm serve $MODEL_ID --revision $MODEL_REVISION --host 127.0.0.1 --port {PORT} --served-model-name $MODEL_NAME --max-model-len 16384 --max-num-seqs 16 --limit-mm-per-prompt '{\"image\": 2, \"video\": 0}' --mm-processor-kwargs '{\"max_pixels\": 2359296}'"
fi

# --- request body ----------------------------------------------------------------------------
# Thinking is on by default for this model; it is switched off per request through the chat template.
if [[ -z "${EXTRA_BODY+set}" ]]; then EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'; fi

# --- output length ---------------------------------------------------------------------------
: "${READER_MAX_TOKENS:=8192}"
: "${CHECKER_MAX_TOKENS:=8192}"

# --- sampling presets to compare (one per run; RUN_NAME carries the preset name) -------------
#   deterministic     temperature 0 (greedy); top_p, top_k and presence_penalty not sent
#   card_nonthinking  the model card's recommendation for non-thinking use
: "${SAMPLING_PRESET:=deterministic}"
: "${SAMPLING_SEED:=1234}"
sampling_args() {
  case "$1" in
    deterministic)    echo "--temperature 0 --seed $SAMPLING_SEED" ;;
    card_nonthinking) echo "--temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5 --seed $SAMPLING_SEED" ;;
    *) echo "unknown SAMPLING_PRESET '$1' (deterministic or card_nonthinking)" >&2; return 1 ;;
  esac
}
