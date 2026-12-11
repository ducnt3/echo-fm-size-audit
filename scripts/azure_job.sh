#!/usr/bin/env bash
# Run the PanEcho audit as a run-to-completion Container Apps Job on serverless A100 (West US 3).
# Usage: scripts/azure_job.sh upload|create|start|status|logs|fetch|delete
#   RUN_NAME (default panecho-v1), N_SHARDS (default 40), PARALLEL (default 2), EXTRA_ARGS ("" or "--limit 20"),
#   DATASET (dynamic or pediatric; selects the SAS file and file list)
# Cost guard: Job replicas stop when no shard is left or at REPLICA_TIMEOUT seconds; the job has no
# minReplicas and bills only while replicas run. Never convert this into a Container App.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; creds="$here/../credentials"
RG=rg-gpu-check; ENV=cae-gpu-check; JOB=${JOB:-echo-audit-job}
RUN_NAME=${RUN_NAME:-panecho-v1}; N_SHARDS=${N_SHARDS:-40}; PARALLEL=${PARALLEL:-2}
REPLICA_TIMEOUT=${REPLICA_TIMEOUT:-14400}; EXTRA_ARGS=${EXTRA_ARGS:-}; DATASET=${DATASET:-dynamic}
case "$DATASET" in dynamic) filelist="$here/data/FileList.csv";; pediatric) filelist="$here/data/pediatric/FileList.csv";; *) echo "bad DATASET"; exit 1;; esac
IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
runs_sas="$(cat "$creds/echo-audit-runs-container-sas-url.txt")"
blob() { local b="${runs_sas%%\?*}" q="${runs_sas#*\?}"; echo "$b/$1?$q"; }

case "${1:-}" in
  upload)  # code bundle + file list (labels stay private to the run container)
    tar -C "$here" -czf /tmp/echo-audit-code.tgz src/echo_audit
    curl -sSf -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @/tmp/echo-audit-code.tgz "$(blob code/echo-audit-code.tgz)" >/dev/null
    curl -sSf -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @"$filelist" "$(blob code/FileList.csv)" >/dev/null
    curl -sSf -X PUT -H "x-ms-blob-type: BlockBlob" --data-binary @"$here/scripts/job_boot.sh" "$(blob code/job_boot.sh)" >/dev/null
    echo "uploaded code bundle and $DATASET FileList" ;;
  create)
    boot='cd /tmp/work; python - <<PY
import os, urllib.request
b, q = os.environ["RUNS_SAS_URL"].split("?", 1)
for n in ("code/echo-audit-code.tgz", "code/FileList.csv", "code/job_boot.sh"):
    urllib.request.urlretrieve(f"{b}/{n}?{q}", n.split("/")[-1])
PY
tar xzf echo-audit-code.tgz; bash job_boot.sh'
    # Created from YAML because az's --command/--args parser rejects a "-c" argument.
    envid=$(az containerapp env show -n "$ENV" -g "$RG" --query id -o tsv)
    y=$(mktemp -t echo-audit-job).yaml; trap 'rm -f "$y"' EXIT
    BOOT="mkdir -p /tmp/work && $boot" ENVID="$envid" ECHONET_SAS="$(cat "$creds/echonet-$DATASET-sas-url.txt")" DATASET="$DATASET" RUNS_SAS="$runs_sas" \
    JOB="$JOB" IMAGE="$IMAGE" RUN_NAME="$RUN_NAME" N_SHARDS="$N_SHARDS" PARALLEL="$PARALLEL" \
    REPLICA_TIMEOUT="$REPLICA_TIMEOUT" EXTRA_ARGS="$EXTRA_ARGS" RUNNER="${RUNNER:-echo_audit.run_panecho}" EXTRA_PIP="${EXTRA_PIP:-}" EXTRA_SETUP="${EXTRA_SETUP:-}" PROFILE="${PROFILE:-gpu-a100}" CPU="${CPU:-24}" MEM="${MEM:-220Gi}" python3 - > "$y" <<'PY'
import json, os
e = os.environ
job = {
  "location": "westus3",
  "properties": {
    "environmentId": e["ENVID"], "workloadProfileName": e.get("PROFILE", "gpu-a100"),
    "configuration": {
      "triggerType": "Manual", "replicaTimeout": int(e["REPLICA_TIMEOUT"]), "replicaRetryLimit": 1,
      "manualTriggerConfig": {"parallelism": int(e["PARALLEL"]), "replicaCompletionCount": int(e["PARALLEL"])},
      "secrets": [{"name": "echonet-sas", "value": e["ECHONET_SAS"]}, {"name": "runs-sas", "value": e["RUNS_SAS"]}],
    },
    "template": {"containers": [{
      "name": e["JOB"], "image": e["IMAGE"], "command": ["/bin/bash", "-c", e["BOOT"]],
      "resources": {"cpu": float(e.get("CPU", 24)), "memory": e.get("MEM", "220Gi")},
      "env": [{"name": "ECHONET_SAS_URL", "secretRef": "echonet-sas"}, {"name": "RUNS_SAS_URL", "secretRef": "runs-sas"},
              {"name": "RUN_NAME", "value": e["RUN_NAME"]}, {"name": "DATASET", "value": e["DATASET"]}, {"name": "N_SHARDS", "value": e["N_SHARDS"]},
              {"name": "EXTRA_ARGS", "value": e["EXTRA_ARGS"]}, {"name": "RUNNER", "value": e["RUNNER"]},
              {"name": "EXTRA_PIP", "value": e["EXTRA_PIP"]}, {"name": "EXTRA_SETUP", "value": e["EXTRA_SETUP"]}],
    }]},
  },
}
print(json.dumps(job))  # JSON is valid YAML
PY
    az containerapp job create -n "$JOB" -g "$RG" --yaml "$y" -o none
    echo "created $JOB ($RUN_NAME, $N_SHARDS shards, parallelism $PARALLEL)" ;;
  start) az containerapp job start -n "$JOB" -g "$RG" --query name -o tsv ;;
  status) az containerapp job execution list -n "$JOB" -g "$RG" \
            --query "[].{name:name,status:properties.status,start:properties.startTime,end:properties.endTime}" -o table ;;
  logs) az containerapp job logs show -n "$JOB" -g "$RG" --container "$JOB" --follow false 2>/dev/null | tail -40 ;;
  fetch)
    mkdir -p "$here/results/runs/$RUN_NAME"
    b="${runs_sas%%\?*}"; q="${runs_sas#*\?}"
    curl -sSf "$b?restype=container&comp=list&prefix=$RUN_NAME/shard-&$q" | grep -o '<Name>[^<]*</Name>' | sed 's/<[^>]*>//g' |
      while read -r n; do f="$here/results/runs/$n"; [ -f "$f" ] || curl -sSf -o "$f" "$b/$n?$q"; done
    ls "$here/results/runs/$RUN_NAME" | wc -l ;;
  delete) az containerapp job delete -n "$JOB" -g "$RG" --yes -o none && echo "deleted $JOB" ;;
  *) sed -n '2,6p' "$0"; exit 1 ;;
esac
