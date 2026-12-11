"""Read single members of the EchoNet-Dynamic zip over HTTP range requests.

The dataset is one 7 GB zip in Azure Blob Storage behind a personal SAS URL. Reading members on
demand avoids storing the archive: each run fetches the central directory once, then one range per
video. The SAS URL is a secret under the Research Use Agreement: it is read from an environment
variable or file and never logged.
"""

import struct
import time
import urllib.request
import zlib


class RemoteZip:
    def __init__(self, url: str, retries: int = 5):
        self.url = url
        self.retries = retries
        self.size = int(self._head()["Content-Length"])
        self.members = self._index()

    def _open(self, req):
        for attempt in range(self.retries):
            try:
                return urllib.request.urlopen(req, timeout=60)
            except Exception:  # transient network errors: back off and retry
                if attempt == self.retries - 1:
                    raise
                time.sleep(2**attempt)

    def _head(self):
        return self._open(urllib.request.Request(self.url, method="HEAD")).headers

    def _range(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        return self._open(req).read()

    def _index(self) -> dict[str, tuple[int, int, int]]:
        """Map member name -> (local header offset, compressed size, compression method)."""
        tail = self._range(max(0, self.size - 65536), self.size - 1)
        i = tail.rfind(b"PK\x06\x07")  # zip64 end-of-central-directory locator
        if i >= 0:
            off = struct.unpack("<Q", tail[i + 8 : i + 16])[0]
            cd_size, cd_off = struct.unpack("<QQ", self._range(off, off + 55)[40:56])
        else:
            j = tail.rfind(b"PK\x05\x06")
            cd_size, cd_off = struct.unpack("<II", tail[j + 12 : j + 20])
        cd = self._range(cd_off, cd_off + cd_size - 1)
        out, p = {}, 0
        while cd[p : p + 4] == b"PK\x01\x02":
            meth = struct.unpack("<H", cd[p + 10 : p + 12])[0]
            csz, usz = struct.unpack("<II", cd[p + 20 : p + 28])
            nl, el, cl = struct.unpack("<HHH", cd[p + 28 : p + 34])
            lho = struct.unpack("<I", cd[p + 42 : p + 46])[0]
            name = cd[p + 46 : p + 46 + nl].decode()
            extra = cd[p + 46 + nl : p + 46 + nl + el]
            if 0xFFFFFFFF in (csz, usz, lho):  # zip64 extended fields, in fixed order
                k = 0
                while k < len(extra):
                    hid, hl = struct.unpack("<HH", extra[k : k + 4])
                    if hid == 1:
                        vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[k + 4 : k + 4 + hl // 8 * 8]))
                        if usz == 0xFFFFFFFF:
                            usz = vals.pop(0)
                        if csz == 0xFFFFFFFF:
                            csz = vals.pop(0)
                        if lho == 0xFFFFFFFF:
                            lho = vals.pop(0)
                    k += 4 + hl
            out[name] = (lho, csz, meth)
            p += 46 + nl + el + cl
        return out

    def read(self, name: str) -> bytes:
        lho, csz, meth = self.members[name]
        nl, el = struct.unpack("<HH", self._range(lho + 26, lho + 29))
        start = lho + 30 + nl + el
        data = self._range(start, start + csz - 1)
        return zlib.decompress(data, -15) if meth == 8 else data
