# Start the model server for the multi-stage job (bash; sourced by run_stages.sh, which then calls start_server).
#
#   source kit/start_server.sh; start_server <provenance dir>     -> 0 ready, 1 no option set worked, 143 stopped
#
# Tries the option sets of $SERVER_OPTION_SETS (kit/model_params.sh; one per line:
# name|client max tokens|run-folder suffix|options) in order. Every attempt is
#   vllm serve $MODEL_ID --revision $MODEL_REVISION --host 127.0.0.1 --port <free port> --served-model-name $MODEL_NAME <options>
# in its own process group (setsid). An attempt has failed when the server process exits, or when /v1/models does
# not list $MODEL_NAME within $SERVER_READY_TIMEOUT seconds; its process group is then stopped, the GPU memory is
# given up to 90 s to drain, and the next set is tried. The server binds 127.0.0.1 only.
#
# On success it sets (in the calling shell): SERVER_PID, SERVER_PORT, BASE_URL, SERVER_SET_NAME,
# SERVER_SET_MAX_TOKENS (empty = default), SERVER_SET_SUFFIX, and writes <prov>/server_choice.txt (which set
# worked, its full command, seconds to ready, GPU memory in use once ready) and <prov>/server_attempts.txt
# (every attempt with its outcome). Before the first attempt it saves "vllm serve --help=all" and "vllm --version"
# for the record. The caller stops the server with stop_server.
#
# Stop request: if the variable STOP_REQUESTED becomes 1 (set by the caller's signal trap), the attempt is
# abandoned and start_server returns 143.

SERVER_PID=""

_ss_log() { echo "[start_server $(date +%H:%M:%S)] $*" | tee -a "${SS_PROV:-/dev/null}/timeline.txt" >&2; }

# Split an option string into arguments without shell evaluation: whitespace separates arguments, except inside
# a {...} group (JSON), which stays one argument. Prints the arguments NUL-separated.
_ss_split() {
  "${CLIENT_PYTHON:-python3}" -c '
import sys
s, out, cur, depth = sys.argv[1], [], "", 0
for ch in s:
    if ch == "{": depth += 1
    if ch == "}": depth -= 1
    if ch.isspace() and depth == 0:
        if cur: out.append(cur); cur = ""
    else:
        cur += ch
if depth != 0: sys.exit("unbalanced braces in option set: " + s)
if cur: out.append(cur)
sys.stdout.write("".join(a + "\0" for a in out))
' "$1"
}

_ss_free_port() {
  "${CLIENT_PYTHON:-python3}" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()' | tr -d '\r'
}

_ss_gpu_used_mib() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9'
}

stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  _ss_log "stopping server (pid/group $SERVER_PID)"
  kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null
  local i
  for i in $(seq 1 30); do
    kill -0 -- "-$SERVER_PID" 2>/dev/null || kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$SERVER_PID" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
}

start_server() {
  SS_PROV="$1"; mkdir -p "$SS_PROV"
  : "${SERVER_READY_TIMEOUT:=1500}"
  local setsid_cmd; setsid_cmd="$(command -v setsid || true)"   # present on the cluster (Rocky Linux); absent in Git Bash tests
  case "$MODEL_NAME$MODEL_ID$MODEL_REVISION" in *[[:space:]]*) _ss_log "MODEL_ID / MODEL_NAME / MODEL_REVISION must not contain spaces"; return 1 ;; esac

  # for the record: the server's own description of its options (needs the GPU node; not readable on the login node)
  # (in the background + wait, so that a stop signal is handled at once)
  timeout 600 vllm serve --help=all < /dev/null > "$SS_PROV/vllm_serve_help_all.txt" 2>&1 &
  wait $! || echo "(vllm serve --help=all exited with $?)" >> "$SS_PROV/vllm_serve_help_all.txt"
  timeout 120 vllm --version < /dev/null > "$SS_PROV/vllm_version.txt" 2>&1 &
  wait $!
  [[ "${STOP_REQUESTED:-0}" == 1 ]] && return 143
  {
    echo "options named in the option sets, as found in vllm serve --help=all:"
    for o in --limit-mm-per-prompt --mm-processor-kwargs --enforce-eager --max-model-len --max-num-seqs --gpu-memory-utilization max_pixels longest_edge; do
      echo "  $o: $(grep -c -- "$o" "$SS_PROV/vllm_serve_help_all.txt" 2>/dev/null) lines"
    done
  } > "$SS_PROV/vllm_help_grep.txt"

  local line name maxtok suffix opts n=0
  : > "$SS_PROV/server_attempts.txt"
  while IFS= read -r line <&3; do
    [[ -z "${line// /}" || "$line" == \#* ]] && continue
    n=$((n + 1))
    IFS='|' read -r name maxtok suffix opts <<< "$line"
    if [[ -n "${ONLY_OPTION_SET:-}" && "$ONLY_OPTION_SET" != "$name" ]]; then continue; fi
    [[ "${STOP_REQUESTED:-0}" == 1 ]] && return 143
    local args=() a port t0 log rc=0 ready=0
    while IFS= read -r -d '' a; do args+=("$a"); done < <(_ss_split "$opts")
    for a in "${args[@]}"; do
      case "$a" in --host|--host=*|--port|--port=*|0.0.0.0|::) _ss_log "option set $name may not set --host/--port"; return 1 ;; esac
    done
    port="$(_ss_free_port)"
    log="$SS_PROV/server_${n}_${name}.log"
    local cmd=(vllm serve "$MODEL_ID" --revision "$MODEL_REVISION" --host 127.0.0.1 --port "$port" --served-model-name "$MODEL_NAME" "${args[@]}")
    printf '%q ' "${cmd[@]}" > "$SS_PROV/server_${n}_${name}.cmd"; echo >> "$SS_PROV/server_${n}_${name}.cmd"
    _ss_log "option set $n ($name): starting on 127.0.0.1:$port"
    t0=$(date +%s)
    $setsid_cmd "${cmd[@]}" < /dev/null > "$log" 2>&1 &
    SERVER_PID=$!
    local why=""
    while true; do
      if [[ "${STOP_REQUESTED:-0}" == 1 ]]; then why="stop requested"; break; fi
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then wait "$SERVER_PID" 2>/dev/null; rc=$?; why="server process exited (code $rc)"; break; fi
      if curl --noproxy '*' -sf -m 5 "http://127.0.0.1:$port/v1/models" -o "$SS_PROV/models.json" 2>/dev/null; then
        if kill -0 "$SERVER_PID" 2>/dev/null && grep -qF "\"$MODEL_NAME\"" "$SS_PROV/models.json"; then ready=1; break; fi
        why="/v1/models on port $port does not come from our server or does not list $MODEL_NAME: $(head -c 300 "$SS_PROV/models.json")"; break
      fi
      if (( $(date +%s) - t0 >= SERVER_READY_TIMEOUT )); then why="not ready after $SERVER_READY_TIMEOUT s"; break; fi
      sleep 2
    done
    if [[ "$ready" == 1 ]]; then
      local secs=$(( $(date +%s) - t0 )) mem
      mem="$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null | head -n1)"
      SERVER_PORT="$port"; BASE_URL="http://127.0.0.1:$port/v1"
      SERVER_SET_NAME="$name"; SERVER_SET_MAX_TOKENS="$maxtok"; SERVER_SET_SUFFIX="$suffix"
      echo "$n $name: READY after $secs s; GPU memory (name, used, total): $mem" >> "$SS_PROV/server_attempts.txt"
      {
        echo "option_set_index=$n"; echo "option_set_name=$name"; echo "option_set_options=$opts"
        echo "client_max_tokens_override=${maxtok:-none}"; echo "run_folder_suffix=${suffix:-none}"
        echo "command=$(cat "$SS_PROV/server_${n}_${name}.cmd")"; echo "seconds_to_ready=$secs"
        echo "gpu_memory_once_ready=$mem"; echo "models=$(cat "$SS_PROV/models.json")"
      } > "$SS_PROV/server_choice.txt"
      _ss_log "option set $n ($name) READY after $secs s; GPU memory: $mem"
      return 0
    fi
    echo "$n $name: FAILED ($why) after $(( $(date +%s) - t0 )) s; last lines of $log:" >> "$SS_PROV/server_attempts.txt"
    tail -n 15 "$log" | sed 's/^/    /' >> "$SS_PROV/server_attempts.txt"
    _ss_log "option set $n ($name) FAILED: $why"
    stop_server
    [[ "${STOP_REQUESTED:-0}" == 1 ]] && return 143
    # let the GPU memory of the failed attempt drain before the next one (worker processes may linger briefly)
    local i used
    for i in $(seq 1 45); do
      used="$(_ss_gpu_used_mib)"; [[ -z "$used" || "$used" -lt 2000 ]] && break
      sleep 2
    done
  done 3<<< "$SERVER_OPTION_SETS"
  _ss_log "GIVING UP: none of the $n server option sets started (details in $SS_PROV/server_attempts.txt and server_*.log)"
  return 1
}
