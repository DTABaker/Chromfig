# chromfig vision-model cross-check: the cluster job

This folder is the `job/` folder of a bundle written by `chromfig vlm bundle`. It runs a
vision-language model (vLLM server on one GPU, started inside the job on 127.0.0.1 only) over the
figures of the bundle and packs the answers for `chromfig vlm apply`. `<ROOT>` below is the
working folder on the cluster (the site file's `ROOT`).

## What the folder holds

- `job.slurm`: the Slurm script you submit (written by `chromfig vlm bundle --site FILE`), or
  `job.slurm.template` when the bundle was made without `--site`.
- `site.env`: the site's values (root folder, model id and revision, `HF_HOME`, shards, Pythons),
  written together with `job.slurm`.
- `run_stages.sh`: the job itself, three stages in one job:
  - `smoke`: reader and checker on the first few figures with an overlay, one request at a time;
    any refusal or invalid answer stops the job (exit code 10);
  - `reader`: the reader on every figure;
  - `checker`: the checker on every figure (figure crop, then overlay, and the summary without
    the pipeline's flag lines).
  All requests use temperature 0, seed 1234, images at most 1536 px on the long side and
  thinking switched off.
- `model_params.sh` (model, server option sets, sampling), `server_env.sh` (builds the vLLM
  environment on node-local disk from `vllm0191_cu129.lock`), `start_server.sh`.
- `vlm_client.py`, `merge_shards.py`, `smoke_report.py`, `job_records.py`: the client and its
  helpers (Python 3.9 or later, standard library only), and `prompts/`.

## Once per cluster

1. Create `<ROOT>/logs` (Slurm writes the job's output there).
2. Download the model snapshot into `HF_HOME` (default `<ROOT>/hf`) at exactly `MODEL_REVISION`;
   the job runs with the Hugging Face hub offline and never downloads the model.
3. Have a Python 3.10 or later for `SERVER_BASE_PYTHON`; it only creates the vLLM environment.
4. The compute node needs internet access for `pip` the first time the environment is built
   on a node (about 4 minutes, 11 GB on node-local disk); later jobs on that node reuse it.

## Each bundle

1. Copy the whole bundle folder to `<ROOT>/bundles/<bundle name>`, where `<bundle name>` is the
   name `chromfig vlm bundle` printed (`bundle_` and the first 12 characters of the bundle id).
2. If the bundle was made without `--site`, `job.slurm.template` is not filled in. Either run
   `chromfig vlm bundle --site FILE` again, or by hand: copy `job.slurm.template` to `job.slurm`,
   replace every `{{KEY}}` (`PARTITION`, `GPU_REQUEST`, `CPUS`, `MEMORY`, `NICE`, `TIME_LIMIT`,
   `ROOT`, `BUNDLE_NAME`), and write `site.env` with the lines

       : "${CHROMFIG_VLM_ROOT:=<ROOT>}"; export CHROMFIG_VLM_ROOT
       : "${MODEL_ID:=...}"; export MODEL_ID
       : "${MODEL_NAME:=...}"; export MODEL_NAME          (the same value as MODEL_ID)
       : "${MODEL_REVISION:=...}"; export MODEL_REVISION
       : "${HF_HOME:=<ROOT>/hf}"; export HF_HOME
       : "${SHARDS:=4}"; export SHARDS
       : "${SERVER_BASE_PYTHON:=...}"; export SERVER_BASE_PYTHON
       : "${CLIENT_PYTHON:=/usr/bin/python3}"; export CLIENT_PYTHON

   (`site.itiger.example` shows the values of the pilot cluster.) Without `site.env` the job
   stops with exit code 2 unless `CHROMFIG_VLM_ROOT` is set at submission.
3. Submit:

       sbatch <ROOT>/bundles/<bundle name>/job/job.slurm

4. Resubmit the same command until `results/provenance/<job id>/job_status.txt` (in the bundle
   folder) ends with `all stages done`. A resubmitted job skips finished stages and every figure
   that already has a valid answer. Slurm signals the job 5 minutes before its time limit; the job
   then stops, packs what it has and exits with 143.
5. Figures the job gave up on (no valid answer after two passes) are listed in
   `results/provenance/<job id>/missing_<mode>.txt`, one line per figure: the figure id, a tab,
   and the reason (the answer's status with its first validation or HTTP error, or
   `no answer file`). To retry them, delete `results/<mode>/UNIT_DONE` and resubmit; only figures
   without a valid answer are sent again.
6. Copy the newest `results/packed/answers_<job id>.tar.gz` back (it holds all answers so far)
   and run `chromfig vlm apply RUN_DIR answers_<job id>.tar.gz` on the run the bundle was made from.

## Exit codes

| code | meaning |
|---|---|
| 0 | all stages done |
| 143 | stopped by a signal (time limit); resubmit to continue |
| 10 | smoke test failed; see `smoke_report.txt` in the provenance folder |
| 11 | the server environment could not be built |
| 12 | no server option set started (the two `_ctx12k` fall-back sets of `model_params.sh` are not tried, see below) |
| 5 | the server refused the client's start-up probe |
| 6 | a client or the merge of the shard summaries failed |
| 7 | the server stopped answering during a stage; resubmit |
| 2 | configuration error (bundle, `site.env`, variables, `READER_MAX_TOKENS` or `CHECKER_MAX_TOKENS` other than 8192) |

Every answer is made with max tokens 8192. The answers go to the fixed folders `results/reader`
and `results/checker`, and a resubmitted job keeps every valid answer whatever output limit made
it, so answers with two limits would mix there. The job therefore does not try the option sets of
`model_params.sh` whose client max tokens is another value (the two `_ctx12k` fall-back sets,
5120); `timeline.txt` names them. If none of the other sets starts, the job exits with 12.

## What the packed provenance holds

`answers_<job id>.tar.gz` holds `reader/` and `checker/` (one answer record per figure, the run
summaries, the shard summaries and logs, `UNIT_DONE`) and `provenance/<job id>/` of every job so
far: `bundle_id.txt`, `prompt_versions.txt`, `bundle_manifest.json` (copy of the bundle's
manifest), `run_info.txt` (job id, node, date, model id and revision, sampling, client Python,
wall times, exit code), `job_status.txt`, `timeline.txt`, `units.txt`, `env.txt` (Slurm job id,
partition, node list, GPUs), `server_env.txt` and `server_pip_freeze.txt` (vLLM, torch and
transformers versions), `server_attempts.txt` and `server_choice.txt` (the server option set that
started), the server and client logs, `nvidia-smi_*.txt` (GPU), `smoke_report.txt` and
`timing.txt`, `requests.tsv` (one row per request: mode, figure id, attempt, prompt and completion
tokens, finish reason) and, when a unit ended with figures without a valid answer,
`missing_<mode>.txt`.

Before packing, the root folder is replaced by `<root>`, and the user name (and the Slurm user and
account names) by `<user>` where it is a whole folder name in a path (`/name/`), in the text files
of the provenance, so the archive does not carry the user name in its paths. Files that are copies
of the bundle or have a fixed format are left unchanged, because `chromfig vlm apply` needs them as
the bundle made them: `bundle_manifest.json`, `bundle_id.txt`, `prompt_versions.txt`,
`kit_sha256.txt`, `requests.tsv` and `missing_<mode>.txt`.
