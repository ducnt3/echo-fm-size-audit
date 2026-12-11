#!/usr/bin/env bash
# Runs inside the Azure Container Apps job replica (cwd $WORK = /tmp/work, code bundle already unpacked;
# the GPU profile runs as a non-root user, so nothing may write outside /tmp or use apt).
# Container Apps keeps no console logs in this environment, so the whole boot log is uploaded to
# <runs container>/<RUN_NAME>/logs/<replica>.log when the replica exits, success or failure.
set -euo pipefail
exec > >(tee /tmp/work/boot.log) 2>&1
upload_log() {
  python - <<'PY' || true
import os, urllib.request as u
b, q = os.environ["RUNS_SAS_URL"].split("?", 1)
r = os.environ.get("CONTAINER_APP_REPLICA_NAME", "local")
req = u.Request(f"{b}/{os.environ['RUN_NAME']}/logs/{r}.log?{q}", data=open("/tmp/work/boot.log", "rb").read(),
                method="PUT", headers={"x-ms-blob-type": "BlockBlob"})
u.urlopen(req, timeout=60)
PY
}
trap upload_log EXIT
echo "boot $(date -u +%FT%TZ) runner=${RUNNER:-echo_audit.run_panecho}"
pip install -q timm==1.0.15 opencv-python-headless==4.10.0.84 pandas==2.2.3 ${EXTRA_PIP:-}
python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
eval "${EXTRA_SETUP:-}"
PYTHONPATH=src python -m echo_audit.azure_job_worker
