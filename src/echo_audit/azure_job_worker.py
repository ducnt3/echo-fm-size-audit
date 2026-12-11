"""Container Apps Job worker: claim shards through blob locks, run them, upload the results.

Every replica of the job runs this loop. A shard is claimed by creating `<run>/locks/shard-XXX`
with If-None-Match: * (atomic; a 409/412 means another replica owns it). A shard whose result blob
already exists is skipped, so re-running the job resumes. Environment:
  ECHONET_SAS_URL  dataset container SAS (secret)
  RUNS_SAS_URL     output container SAS (secret)
  RUN_NAME         e.g. panecho-v1
  N_SHARDS         e.g. 40
  EXTRA_ARGS       optional extra arguments for the runner (e.g. "--limit 20")
  RUNNER           runner module, default echo_audit.run_panecho (echo_audit.run_adapters for the other models)
"""

import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


def blob_url(sas_url: str, name: str) -> str:
    base, q = sas_url.split("?", 1)
    return f"{base}/{name}?{q}"


def put(url: str, data: bytes, if_none_match: bool = False) -> bool:
    headers = {"x-ms-blob-type": "BlockBlob", "Content-Length": str(len(data))}
    if if_none_match:
        headers["If-None-Match"] = "*"
    try:
        urllib.request.urlopen(urllib.request.Request(url, data=data, method="PUT", headers=headers), timeout=600)
        return True
    except urllib.error.HTTPError as e:
        if if_none_match and e.code in (409, 412):
            return False
        raise


def exists(url: str) -> bool:
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def main() -> None:
    runs, run, n = os.environ["RUNS_SAS_URL"], os.environ["RUN_NAME"], int(os.environ["N_SHARDS"])
    extra = os.environ.get("EXTRA_ARGS", "").split()
    out = Path("/tmp/out")
    replica = os.environ.get("CONTAINER_APP_REPLICA_NAME", "local")
    for shard in range(n):
        name = f"shard-{shard:03d}-of-{n:03d}.npz"
        if exists(blob_url(runs, f"{run}/{name}")):
            continue
        if not put(blob_url(runs, f"{run}/locks/{name}"), replica.encode(), if_none_match=True):
            continue
        cmd = [sys.executable, "-m", os.environ.get("RUNNER", "echo_audit.run_panecho"), "--filelist", "FileList.csv", "--out", str(out),
               "--shard", str(shard), "--n-shards", str(n), *extra]
        subprocess.run(cmd, check=True)
        put(blob_url(runs, f"{run}/{name}"), (out / name).read_bytes())
        print(f"uploaded {name}", flush=True)
    print("no shards left", flush=True)


if __name__ == "__main__":
    main()
