"""Fetch one EchoNet video by file name, for either dataset, behind a personal SAS URL.

EchoNet-Dynamic is one zip in Blob Storage (read member by member with HTTP ranges); EchoNet-Pediatric is a
container of individual AVI files (A4C view used here). DATASET selects the layout: "dynamic" (default) or
"pediatric". The SAS URL is a secret under the Research Use Agreement and is never printed.
"""

import os
import tempfile
import time
import urllib.request

import cv2

from echo_audit.remote_zip import RemoteZip

PEDIATRIC_PREFIX = "pediatric_echo_avi/pediatric_echo_avi/A4C/Videos"


class VideoSource:
    def __init__(self, sas: str, dataset: str | None = None, retries: int = 5):
        self.dataset = dataset or os.environ.get("DATASET", "dynamic")
        self.base, self.query = sas.split("?", 1)
        self.retries = retries
        if self.dataset == "dynamic":
            self.zip = RemoteZip(f"{self.base}/EchoNet-Dynamic.zip?{self.query}")
        elif self.dataset != "pediatric":
            raise ValueError(f"unknown dataset {self.dataset}")

    def read(self, file_name: str) -> bytes:
        if self.dataset == "dynamic":
            return self.zip.read(f"EchoNet-Dynamic/Videos/{file_name}.avi")
        url = f"{self.base}/{PEDIATRIC_PREFIX}/{file_name}?{self.query}"
        for attempt in range(self.retries):
            try:
                return urllib.request.urlopen(url, timeout=60).read()
            except Exception:  # transient network errors: back off and retry
                if attempt == self.retries - 1:
                    raise
                time.sleep(2**attempt)


def fps_of(avi: bytes) -> float:
    """Frame rate from the AVI header, for datasets whose file list has no FPS column."""
    with tempfile.NamedTemporaryFile(suffix=".avi") as f:
        f.write(avi)
        f.flush()
        return float(cv2.VideoCapture(f.name).get(cv2.CAP_PROP_FPS))
