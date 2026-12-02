"""Read parts of a remote EMIT netCDF4/HDF5 granule with HTTP byte-range requests (PI rule 2026-11-04: no whole-granule downloads).
The LP DAAC URL is resolved through Earthdata Login (credentials from ~/.netrc, never printed) to its signed data URL; h5py then reads
through a file-like object that fetches fixed-size blocks on demand and caches them.
Each block request is streamed and accepted only if the server answers 206 with the exact Content-Range and length asked for; a
server that ignores the range is rejected before more than the block size is read (review Codex-D1 M4). Counters: bytes_read
(accepted payload), bytes_attempted (all bytes received, including the probe and rejected attempts), n_requests (issued),
n_failures. These are measured consumed bytes on this side, not a server-side transfer log.
"""
import io, netrc, os, re, time
import requests

URS = 'urs.earthdata.nasa.gov'
BLOCK = 1 << 20
TRIES = 6


class _Session(requests.Session):
    def __init__(self):
        super().__init__()
        login, _, pw = netrc.netrc(os.path.expanduser('~/.netrc')).authenticators(URS)
        self.auth = (login, pw)

    def rebuild_auth(self, prepared, response):          # keep auth only for the Earthdata Login host
        if 'Authorization' in prepared.headers and requests.utils.urlparse(prepared.url).hostname != URS:
            del prepared.headers['Authorization']


_S = None


def session():
    global _S
    if _S is None:
        _S = _Session()
    return _S


class RangeError(IOError):
    pass


class RemoteFile(io.RawIOBase):
    def __init__(self, url, block=BLOCK):
        self.block, self.pos, self.cache = block, 0, {}
        self.bytes_read = self.bytes_attempted = self.n_requests = self.n_failures = 0
        self.url, self.size, self.etag = url, None, None
        a, b, body, hdr = self._ranged(url, 0, 0, resolve=True)
        self.size = int(re.match(r'bytes 0-0/(\d+)$', hdr['Content-Range']).group(1))
        self.etag = hdr.get('ETag')

    def _ranged(self, url, a, b, resolve=False):
        """GET bytes a..b (inclusive); return (a, b, payload, headers). Retries transient failures; rejects non-ranged answers."""
        want = b - a + 1
        for k in range(TRIES):
            try:
                self.n_requests += 1                      # counted when issued, whether or not it succeeds
                r = session().get(url, headers={'Range': f'bytes={a}-{b}'}, allow_redirects=True, timeout=120, stream=True)
                if r.status_code != 206:
                    r.close(); raise RangeError(f'status {r.status_code}')
                cr = r.headers.get('Content-Range', '')
                m = re.match(r'bytes (\d+)-(\d+)/(\d+)$', cr)
                if not m or int(m.group(1)) != a or int(m.group(2)) != b or (self.size and int(m.group(3)) != self.size):
                    r.close(); raise RangeError(f'Content-Range {cr!r} for {a}-{b}')
                if self.etag and r.headers.get('ETag') not in (None, self.etag):
                    r.close(); raise RangeError('object changed between reads')
                buf = bytearray()
                for c in r.iter_content(65536):
                    self.bytes_attempted += len(c)
                    if len(buf) + len(c) > want:          # more than asked for: reject before keeping it
                        buf += c[:want - len(buf) + 1]; break
                    buf += c
                r.close()
                if len(buf) != want:
                    raise RangeError(f'got {len(buf)} bytes for {want}')
                if resolve:
                    self.url = r.url                       # signed data URL after the login redirects
                return a, b, bytes(buf), r.headers
            except (requests.RequestException, RangeError):
                self.n_failures += 1
                if k == TRIES - 1:
                    raise
                time.sleep(5 * (k + 1))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _blk(self, i):
        if i not in self.cache:
            a = i * self.block; b = min(self.size, a + self.block) - 1
            _, _, data, _ = self._ranged(self.url, a, b)
            self.cache[i] = data; self.bytes_read += len(data)
        return self.cache[i]

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out, p = bytearray(), self.pos
        while len(out) < n:
            i = p // self.block; o = p - i * self.block
            chunk = self._blk(i)[o:o + n - len(out)]
            if not chunk:
                raise RangeError(f'no progress at byte {p}')
            out += chunk; p += len(chunk)
        buf[:n] = out; self.pos += n
        return n
