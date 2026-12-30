#!/usr/bin/env bash
# chromfig vision-model cross-check in ONE cluster job: build/reuse the server environment on node-local disk,
# start the server once (trying the option sets of model_params.sh), then run the stages in order. Every stage
# is resumable: a resubmitted job skips finished stages and, inside an unfinished one, every figure that already
# has a valid answer. On USR1 (Slurm sends it 5 minutes before the time limit, see job.slurm), TERM or INT the
# clients are stopped, the server is stopped and the answers are packed for copying back. See README.md.
#
# Stages (folders under $RESULTS):
#   smoke    smoke/     reader + checker on $SMOKE_N figures with an overlay, temperature 0, one request at a
#                       time; any refusal or invalid answer STOPS the job
#   reader   reader/    reader on every figure of the bundle, temperature 0
#   checker  checker/   checker on every figure, temperature 0, summary without the flag lines
# The reader and checker stages run $SHARDS client processes in parallel (vlm_client.py --shard K/N) and merge
# their summaries (merge_shards.py) into the run summary. A unit gets a second pass for figures left without a
# valid answer, then is marked done (UNIT_DONE); figures still without one are listed in
# provenance/<job id>/missing_<mode>.txt.
#
# Variables (site.env sets the site's values; all can be set at submission with sbatch --export=ALL,NAME=value):
#   CHROMFIG_VLM_BUNDLE (required; job.slurm sets it)   KIT_DIR $CHROMFIG_VLM_BUNDLE/job
#   RESULTS $CHROMFIG_VLM_BUNDLE/results   SHARDS 4   STAGES "smoke reader checker"   SMOKE_N 5
#   CLIENT_PYTHON /usr/bin/python3   CLIENT_TIMEOUT 900
# Exit codes: 0 all stages done; 143 stopped by signal (resubmit to continue); 10 smoke test failed;
#   11 server environment failed; 12 no server option set started; 5 client start-up probe refused; 6 client
#   or merge failure; 7 the server stopped answering during a stage (the unit is not marked done; resubmit);
#   2 configuration error (also: READER_MAX_TOKENS or CHECKER_MAX_TOKENS other than 8192, or no option set left).
# Every answer is made with max tokens 8192: option sets of model_params.sh with another client max tokens (the
# _ctx12k fall-back sets) are not tried, because reader/ and checker/ are fixed folders and the client's resume
# key does not hold max tokens (answers with two output limits would mix there).
set -uo pipefail

[[ -n "${CHROMFIG_VLM_BUNDLE:-}" ]] || { echo "[run_stages] ERROR: set CHROMFIG_VLM_BUNDLE to the bundle folder on the cluster (job.slurm sets it)" >&2; exit 2; }
: "${KIT_DIR:=$CHROMFIG_VLM_BUNDLE/job}"
if [[ -f "$KIT_DIR/site.env" ]]; then
  # shellcheck source=/dev/null
  source "$KIT_DIR/site.env" || { echo "cannot read $KIT_DIR/site.env" >&2; exit 2; }
elif [[ -z "${CHROMFIG_VLM_ROOT:-}" ]]; then
  echo "[run_stages] ERROR: no $KIT_DIR/site.env and CHROMFIG_VLM_ROOT is not set: the bundle was made without --site." >&2
  echo "  Run 'chromfig vlm bundle --site FILE' again, or copy $KIT_DIR/job.slurm.template to job.slurm, replace every" >&2
  echo "  {{KEY}} and write site.env by hand, as described in $KIT_DIR/README.md." >&2
  exit 2
fi
export CHROMFIG_VLM_ROOT CHROMFIG_VLM_BUNDLE KIT_DIR
# shellcheck source=model_params.sh
source "$KIT_DIR/model_params.sh" || { echo "cannot read $KIT_DIR/model_params.sh" >&2; exit 2; }
# shellcheck source=server_env.sh
source "$KIT_DIR/server_env.sh" || { echo "cannot read $KIT_DIR/server_env.sh" >&2; exit 2; }
# shellcheck source=start_server.sh
source "$KIT_DIR/start_server.sh" || { echo "cannot read $KIT_DIR/start_server.sh" >&2; exit 2; }

: "${RESULTS:=$CHROMFIG_VLM_BUNDLE/results}"
: "${SHARDS:=4}"
: "${STAGES:=smoke reader checker}"
: "${SMOKE_N:=5}"
: "${CLIENT_PYTHON:=/usr/bin/python3}"
: "${CLIENT_TIMEOUT:=900}"
export CLIENT_PYTHON PYTHONDONTWRITEBYTECODE=1
JOB="${SLURM_JOB_ID:-manual_$(date +%Y%m%dT%H%M%S)}"
PROV="$RESULTS/provenance/$JOB"

die() { echo "[run_stages] ERROR: $*" >&2; exit 2; }
[[ "$SHARDS" =~ ^[1-9][0-9]?$ ]] || die "SHARDS must be an integer 1..99 (got '$SHARDS')"
[[ "$SMOKE_N" =~ ^[1-9][0-9]*$ ]] || die "SMOKE_N must be a positive integer (got '$SMOKE_N')"
[[ "$JOB" =~ ^[A-Za-z0-9_.-]+$ ]] || die "job id '$JOB' has unexpected characters"
[[ -f "$CHROMFIG_VLM_BUNDLE/manifest.json" ]] || die "no bundle at $CHROMFIG_VLM_BUNDLE (manifest.json missing)"
for st in $STAGES; do
  case "$st" in smoke|reader|checker) ;; *) die "unknown stage '$st' (smoke, reader, checker)" ;; esac
done
# One output limit for every answer: the answers go to the fixed folders reader/ and checker/ and the client's
# resume key does not hold max tokens, so answers made with another limit would mix with these on a resubmission.
CLIENT_MAX_TOKENS=8192
[[ "$READER_MAX_TOKENS" == "$CLIENT_MAX_TOKENS" && "$CHECKER_MAX_TOKENS" == "$CLIENT_MAX_TOKENS" ]] \
  || die "READER_MAX_TOKENS and CHECKER_MAX_TOKENS must be $CLIENT_MAX_TOKENS (got '$READER_MAX_TOKENS', '$CHECKER_MAX_TOKENS')"
# Option sets with another client max tokens (the _ctx12k fall-back sets of model_params.sh) are not tried.
OPT_KEPT="" OPT_REFUSED=() OPT_N=0
while IFS= read -r opt_line; do
  if [[ -n "${opt_line// /}" && "$opt_line" != \#* ]]; then
    IFS='|' read -r opt_name opt_maxtok _ <<< "$opt_line"
    if [[ -n "$opt_maxtok" && "$opt_maxtok" != "$CLIENT_MAX_TOKENS" ]]; then OPT_REFUSED+=("$opt_name"); continue; fi
    [[ -z "${ONLY_OPTION_SET:-}" || "$ONLY_OPTION_SET" == "$opt_name" ]] && OPT_N=$((OPT_N + 1))
  fi
  OPT_KEPT+="$opt_line"$'\n'
done <<< "$SERVER_OPTION_SETS"
(( OPT_N > 0 )) || die "no server option set to try with client max tokens $CLIENT_MAX_TOKENS${ONLY_OPTION_SET:+ named '$ONLY_OPTION_SET'} (not tried: ${OPT_REFUSED[*]:-none})"
SERVER_OPTION_SETS="$OPT_KEPT"
mkdir -p "$PROV" || die "cannot create $PROV"

log() { echo "[run_stages $(date +%H:%M:%S)] $*" | tee -a "$PROV/timeline.txt"; }
status() { echo "$*" >> "$PROV/job_status.txt"; log "STATUS: $*"; }

# ---------------------------------------------------------------------------------------------------------
# signals and clean-up
STOP_REQUESTED=0
CLIENT_PIDS=()
FINAL_RC=0
START_EPOCH=$(date +%s)
on_signal() {
  if [[ "$STOP_REQUESTED" == 1 ]]; then return; fi
  STOP_REQUESTED=1
  log "signal $1 received: stopping the clients and the server, then packing"
  local p
  for p in "${CLIENT_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
}
trap 'on_signal USR1' USR1
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT

# sed pattern (basic regular expression, '/' as delimiter) that matches the text $1 literally
sed_literal() { printf '%s' "$1" | sed -e 's/[]\/$*.^[]/\\&/g'; }

# replace the root folder by <root>, and the user and account names by <user> where they are a whole path
# component ("/name/" or "/name" before a character that cannot be part of a name), in the text files of the
# provenance. Files that are copies of bundle content or have a fixed format are left as they are: apply needs
# bundle_manifest.json and bundle_id.txt unchanged, and a name may occur in a figure id or a hash.
SCRUB_KEEP=(bundle_manifest.json bundle_id.txt prompt_versions.txt kit_sha256.txt requests.tsv 'missing_*.txt')
scrub_provenance() {
  local args=() v names=() f e keep=()
  [[ -n "${CHROMFIG_VLM_ROOT:-}" ]] && args+=(-e "s/$(sed_literal "$CHROMFIG_VLM_ROOT")/<root>/g")
  for v in "${USER:-}" "$(id -un 2>/dev/null)" "${SLURM_JOB_USER:-}" "${SLURM_JOB_ACCOUNT:-}"; do
    [[ -n "$v" && "$v" != *$'\n'* ]] && names+=("$v")
  done
  # longest first, so that a name that contains another one is replaced whole; each expression twice, because a
  # match takes the '/' that follows the name, so "/name/name" needs a second pass for its second component
  while IFS= read -r v; do
    if [[ -n "$v" ]]; then
      e="$(sed_literal "$v")"
      args+=(-e "s/\\/$e\\([^A-Za-z0-9._-]\\)/\\/<user>\\1/g" -e "s/\\/$e\\([^A-Za-z0-9._-]\\)/\\/<user>\\1/g"
             -e "s/\\/$e\$/\\/<user>/")
    fi
  done < <(for v in "${names[@]}"; do printf '%d\t%s\n' "${#v}" "$v"; done | sort -rn | uniq | cut -f2-)
  [[ "${#args[@]}" -gt 0 ]] || return 0
  for v in "${SCRUB_KEEP[@]}"; do keep+=(! -name "$v"); done
  while IFS= read -r -d '' f; do
    grep -Iq . "$f" 2>/dev/null && sed -i "${args[@]}" "$f"
  done < <(find "$RESULTS/provenance" -type f "${keep[@]}" -print0)
}

cleanup() {
  local p
  for p in "${CLIENT_PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
  for p in "${CLIENT_PIDS[@]}"; do wait "$p" 2>/dev/null; done
  stop_server
  nvidia-smi > "$PROV/nvidia-smi_end.txt" 2>&1 || true
  echo "total_wall_s=$(( $(date +%s) - START_EPOCH ))" >> "$PROV/run_info.txt"
  echo "exit_code=$FINAL_RC" >> "$PROV/run_info.txt"
  "$CLIENT_PYTHON" "$KIT_DIR"/job_records.py requests --results "$RESULTS" --out "$PROV/requests.tsv" >> "$PROV/job_records.log" 2>&1 \
    || log "requests.tsv could not be written (see $PROV/job_records.log)"
  log "job finished with exit code $FINAL_RC; packing"
  scrub_provenance
  mkdir -p "$RESULTS/packed"
  local pack="$RESULTS/packed/answers_${JOB}.tar.gz" dirs=() d
  for d in reader checker provenance; do [[ -d "$RESULTS/$d" ]] && dirs+=("$d"); done
  # (these last lines reach the timeline after packing; the next job's archive carries them, scrubbed)
  if (cd "$RESULTS" && tar czf "packed/answers_${JOB}.tar.gz" "${dirs[@]}"); then
    log "packed $pack ($(du -h "$pack" | cut -f1)); copy this file back (the newest one holds all answers)"
  else
    log "packing FAILED; copy the folders ${dirs[*]} from $RESULTS instead"
  fi
  exit "$FINAL_RC"
}
trap cleanup EXIT

# wait for every pid in CLIENT_PIDS; exit codes in WAIT_RCS (a wait interrupted by a signal is repeated)
wait_clients() {
  WAIT_RCS=()
  local p r
  for p in "${CLIENT_PIDS[@]}"; do
    wait "$p"; r=$?
    while (( r > 128 )) && kill -0 "$p" 2>/dev/null; do wait "$p"; r=$?; done
    WAIT_RCS+=("$r")
  done
  CLIENT_PIDS=()
}

# the server process is alive and /v1/models answers (loopback, no proxy)
server_alive() {
  [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null \
    && curl --noproxy '*' -sf -m 10 "$BASE_URL/models" -o /dev/null 2>/dev/null
}

# CMD = client command line: build_cmd <run folder> <mode> <bundle> [more client args]
build_cmd() {
  local out="$1" mode="$2" bundle="$3"; shift 3
  CMD=("$CLIENT_PYTHON" "$KIT_DIR/vlm_client.py" --mode "$mode" --bundle "$bundle" --out "$out"
       --base-url "$BASE_URL" --model "$MODEL_NAME" --extra-body "$EXTRA_BODY"
       --reader-max-tokens "$RMAX" --checker-max-tokens "$CMAX" --max-side 1536 --checker-with-crop
       --timeout "$CLIENT_TIMEOUT" "$@")
}

# run_unit <run folder> <mode> <bundle> <label> [more client args]: SHARDS clients in parallel, merge, retry once
run_unit() {
  local dir="$1" mode="$2" bundle="$3" label="$4"; shift 4
  local done_file="$dir/$mode/UNIT_DONE" pass k t0 r m tag
  if [[ -f "$done_file" ]]; then log "$label $mode: already done ($(head -n1 "$done_file"))"; return 0; fi
  mkdir -p "$dir/$mode"
  for pass in 1 2; do
    [[ "$STOP_REQUESTED" == 1 ]] && return 143
    tag="${JOB}_p${pass}"
    t0=$(date +%s)
    log "$label $mode: pass $pass with $SHARDS client shards -> $dir"
    CLIENT_PIDS=()
    for (( k = 0; k < SHARDS; k++ )); do
      build_cmd "$dir" "$mode" "$bundle" "$@" --shard "$k/$SHARDS" --summary-tag "$tag"
      "${CMD[@]}" < /dev/null > "$PROV/client_${label}_${mode}_p${pass}_shard${k}.log" 2>&1 &
      CLIENT_PIDS+=("$!")
    done
    printf '%q ' "${CMD[@]}" > "$PROV/client_${label}_${mode}_cmd_example.txt"
    wait_clients
    echo "$label $mode pass $pass: shard exit codes ${WAIT_RCS[*]}; wall $(( $(date +%s) - t0 )) s" >> "$PROV/units.txt"
    [[ "$STOP_REQUESTED" == 1 ]] && { log "$label $mode: interrupted (answers written so far are kept)"; return 143; }
    # a dead server turns every remaining figure into an 'error' answer (and the next start-up probe into exit 5):
    # never mark a unit done, and never report a refusal, while the server does not answer
    if ! server_alive; then
      log "$label $mode: the SERVER NO LONGER ANSWERS (process gone or /v1/models fails); the unit is NOT marked done; see $PROV/server_*.log"
      return 7
    fi
    for r in "${WAIT_RCS[@]}"; do
      if [[ "$r" == 5 ]]; then
        log "$label $mode: the client's start-up probe was refused by the server (request format, extra body or sampling); see $PROV/client_${label}_${mode}_p${pass}_shard*.log"
        return 5
      fi
      if [[ "$r" != 0 && "$r" != 3 ]]; then log "$label $mode: a client shard ended with exit code $r (see its log)"; return 6; fi
    done
    "$CLIENT_PYTHON" "$KIT_DIR/merge_shards.py" --out "$dir" --mode "$mode" --tag "$tag" >> "$PROV/merge_${label}_${mode}.log" 2>&1
    m=$?
    if [[ "$m" == 0 ]]; then
      echo "complete: every figure has a valid answer (job $JOB, pass $pass)" > "$done_file"
      log "$label $mode: complete"; return 0
    fi
    if [[ "$m" != 1 ]]; then log "$label $mode: shard summaries could not be merged (see $PROV/merge_${label}_${mode}.log)"; return 6; fi
    log "$label $mode: pass $pass left figures without a valid answer"
  done
  echo "complete after 2 passes; figures without a valid answer are listed in the newest run_summary (missing_ids) and in provenance/$JOB/missing_$mode.txt (job $JOB)" > "$done_file"
  "$CLIENT_PYTHON" "$KIT_DIR"/job_records.py missing --unit-dir "$dir/$mode" --out "$PROV/missing_$mode.txt" >> "$PROV/job_records.log" 2>&1 \
    || log "$label $mode: missing_$mode.txt could not be written (see $PROV/job_records.log)"
  log "$label $mode: done with figures that have no valid answer (listed in $PROV/missing_$mode.txt)"
  return 0
}

stage_smoke() {
  local dir="$RESULTS/smoke" mode r rc=0 ids=()
  if [[ -f "$dir/SMOKE_PASSED" ]]; then log "smoke: passed in an earlier job ($(head -n1 "$dir/SMOKE_PASSED"))"; return 0; fi
  mkdir -p "$dir"
  mapfile -t ids < <("$CLIENT_PYTHON" "$KIT_DIR"/job_records.py smoke-ids --bundle "$CHROMFIG_VLM_BUNDLE" --n "$SMOKE_N")
  local cr=$'\r'; ids=("${ids[@]%"$cr"}")   # (a Windows Python in local tests ends lines with CR)
  [[ "${#ids[@]}" -ge 1 ]] || { log "smoke: no figures with an overlay in $CHROMFIG_VLM_BUNDLE"; return 10; }
  "$CLIENT_PYTHON" "$KIT_DIR"/job_records.py stage-sizes --bundle "$CHROMFIG_VLM_BUNDLE" --out "$dir/stage_sizes.json" >> "$PROV/job_records.log" 2>&1 \
    || { log "smoke: stage_sizes.json could not be written (see $PROV/job_records.log)"; return 10; }
  log "smoke: ${#ids[@]} figures (first ids with an overlay, sorted): ${ids[*]}"
  for mode in reader checker; do
    local more=()
    [[ "$mode" == checker ]] && more=(--summary-without-flags)
    # shellcheck disable=SC2046
    build_cmd "$dir" "$mode" "$CHROMFIG_VLM_BUNDLE" $(sampling_args deterministic) "${more[@]}" --no-resume --ids "${ids[@]}"
    CLIENT_PIDS=()
    "${CMD[@]}" < /dev/null > "$PROV/client_smoke_${mode}.log" 2>&1 &
    CLIENT_PIDS+=("$!")
    wait_clients; r="${WAIT_RCS[0]}"
    echo "smoke $mode: exit code $r" >> "$PROV/units.txt"
    [[ "$STOP_REQUESTED" == 1 ]] && return 143
    if [[ "$r" == 5 ]]; then log "smoke $mode: the server REFUSED the start-up probe (request format, thinking switch or sampling): $(tail -n 3 "$PROV/client_smoke_${mode}.log" | tr '\n' ' ')"; rc=10; fi
    [[ "$r" != 0 && "$r" != 5 ]] && log "smoke $mode: client exit code $r (see $PROV/client_smoke_${mode}.log)"
  done
  "$CLIENT_PYTHON" "$KIT_DIR/smoke_report.py" --smoke "$dir" --ids "${ids[@]}" --stage-sizes "$dir/stage_sizes.json" \
      --shards "$SHARDS" > "$PROV/smoke_report.txt" 2>&1
  r=$?
  cp "$dir/timing.txt" "$PROV/timing.txt" 2>/dev/null
  if [[ "$r" != 0 || "$rc" != 0 ]]; then
    log "SMOKE TEST FAILED - the job stops here. Problems:"
    grep -E '^\[smoke\]' "$PROV/smoke_report.txt" | tee -a "$PROV/timeline.txt"
    return 10
  fi
  echo "passed in job $JOB, server option set $SERVER_SET_NAME" > "$dir/SMOKE_PASSED"
  log "smoke: passed; timing in $dir/timing.txt"
  sed 's/^/    /' "$dir/timing.txt" | tee -a "$PROV/timeline.txt" > /dev/null
  return 0
}

run_stage() {
  local st="$1" det
  det="$(sampling_args deterministic)"
  case "$st" in
    smoke) stage_smoke; return $? ;;
    reader)
      # shellcheck disable=SC2086
      run_unit "$RESULTS" reader "$CHROMFIG_VLM_BUNDLE" reader $det ;;
    checker)
      # shellcheck disable=SC2086
      run_unit "$RESULTS" checker "$CHROMFIG_VLM_BUNDLE" checker $det --summary-without-flags ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------
# provenance written before the server starts
if ! "$CLIENT_PYTHON" "$KIT_DIR"/job_records.py provenance --bundle "$CHROMFIG_VLM_BUNDLE" --out "$PROV" >> "$PROV/job_records.log" 2>&1; then
  status "provenance could not be written (bundle id or prompt versions; see $PROV/job_records.log)"; FINAL_RC=2; exit
fi
cp "$CHROMFIG_VLM_BUNDLE/manifest.json" "$PROV/bundle_manifest.json" \
  || { status "the bundle's manifest.json could not be copied"; FINAL_RC=2; exit; }
{
  echo "job_id=$JOB"; echo "host=$(hostname)"; echo "date=$(date -Is)"
  echo "partition=${SLURM_JOB_PARTITION:-}"; echo "gpus=${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}"
  echo "time_limit_end=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)"
  echo "results=$RESULTS"; echo "stages=$STAGES"; echo "shards=$SHARDS"
  echo "model_id=$MODEL_ID"; echo "model_name=$MODEL_NAME"; echo "model_revision=$MODEL_REVISION"; echo "extra_body=$EXTRA_BODY"
  echo "sampling_deterministic=$(sampling_args deterministic)"
  echo "client_python=$CLIENT_PYTHON ($("$CLIENT_PYTHON" --version 2>&1))"; echo "client_timeout=$CLIENT_TIMEOUT"
  echo "bundle=$CHROMFIG_VLM_BUNDLE bundle_id=$(head -n1 "$PROV/bundle_id.txt") sha256(manifest)=$(sha256sum "$CHROMFIG_VLM_BUNDLE/manifest.json" | cut -d' ' -f1)"
} > "$PROV/run_info.txt"
(cd "$KIT_DIR" && sha256sum ./*.py ./*.sh ./*.slurm ./*.template ./*.env ./*.lock prompts/* 2>/dev/null) > "$PROV/kit_sha256.txt"
nvidia-smi > "$PROV/nvidia-smi_start.txt" 2>&1 || echo "nvidia-smi failed" >> "$PROV/nvidia-smi_start.txt"
for v in SLURM_JOB_ID SLURM_JOB_PARTITION SLURM_JOB_NODELIST SLURM_GPUS_ON_NODE CUDA_VISIBLE_DEVICES; do
  [[ -n "${!v+set}" ]] && echo "$v=${!v}"
done > "$PROV/env.txt"

log "job $JOB: stages '$STAGES', $SHARDS client shards, results in $RESULTS"
[[ "${#OPT_REFUSED[@]}" -gt 0 ]] && log "server option sets not tried (client max tokens other than $CLIENT_MAX_TOKENS): ${OPT_REFUSED[*]}"
log "server environment"
if ! server_env_setup "$PROV" >> "$PROV/server_env_build.log" 2>&1; then
  tail -n 20 "$PROV/server_env_build.log" >&2
  status "server environment FAILED (see $PROV/server_env_build.log)"; FINAL_RC=11; exit
fi
[[ "$STOP_REQUESTED" == 1 ]] && { status "stopped by signal before the server started"; FINAL_RC=143; exit; }
log "server environment ready: $(grep -E '^(vllm|torch) ' "$PROV/server_env.txt" | tr '\n' ' ')"

start_server "$PROV"; r=$?
if [[ "$r" == 143 ]]; then status "stopped by signal while the server was starting"; FINAL_RC=143; exit; fi
if [[ "$r" != 0 ]]; then status "NO SERVER OPTION SET STARTED (see $PROV/server_attempts.txt)"; FINAL_RC=12; exit; fi
RMAX="${SERVER_SET_MAX_TOKENS:-$READER_MAX_TOKENS}"
CMAX="${SERVER_SET_MAX_TOKENS:-$CHECKER_MAX_TOKENS}"
echo "server_option_set=$SERVER_SET_NAME reader_max_tokens=$RMAX checker_max_tokens=$CMAX" >> "$PROV/run_info.txt"

for st in $STAGES; do
  if [[ "$STOP_REQUESTED" == 1 ]]; then status "stopped by signal before stage $st; resubmit the same command to continue"; FINAL_RC=143; break; fi
  T0=$(date +%s)
  log "=== stage $st ==="
  run_stage "$st"; r=$?
  echo "stage_${st}_wall_s=$(( $(date +%s) - T0 )) rc=$r" >> "$PROV/run_info.txt"
  case "$r" in
    0) status "stage $st: done" ;;
    143) status "stage $st: STOPPED by signal (time limit); resubmit the same command to continue"; FINAL_RC=143; break ;;
    10) status "stage $st: SMOKE TEST FAILED; later stages not run (see $PROV/smoke_report.txt)"; FINAL_RC=10; break ;;
    7) status "stage $st: SERVER STOPPED ANSWERING during the stage; later stages not run (server log in $PROV); resubmit to continue"; FINAL_RC=7; break ;;
    *) status "stage $st: FAILED with code $r; later stages not run"; FINAL_RC="$r"; break ;;
  esac
done
[[ "$FINAL_RC" == 0 ]] && status "all stages done: $STAGES"
exit
