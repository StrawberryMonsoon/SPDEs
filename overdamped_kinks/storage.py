"""One shared output budget. All writes are staged and atomically replaced."""
from contextlib import contextmanager
from pathlib import Path
from io import BytesIO
import json
import os
import shutil
import numpy as np

POP = np.dtype([("t", "<f8"), ("N", "<i4"), ("P", "<i4"), ("S", "<i4"),
                ("U", "<i4"), ("phi2", "<f8"), ("C_xi", "<f8")])
TRACE = np.dtype([("t", "<f8"), ("id", "<i8"), ("sign", "i1"), ("x", "<f8"),
                  ("unwrapped", "<f8"), ("partner", "<i8"), ("state", "U1")])
LIVE = np.dtype([("cell", "<i8"), ("id", "<i8"), ("sign", "i1"), ("x", "<f8"),
                 ("unwrapped", "<f8"), ("birth", "<f8"), ("partner", "<i8"),
                 ("state", "U8")])
SAFETY = 128_000_000


def to_json(data):
    def scalar(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    return json.dumps(data, default=scalar, allow_nan=False, indent=2, sort_keys=True)


def footprint(path):
    st = path.stat()
    return max(st.st_size, getattr(st, 'st_blocks', 0)*512)


class Budget:
    def __init__(self, root, gb):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.cap = int(gb*1e9)
        self.refresh()

    def refresh(self):
        self.used = sum(footprint(p) for p in self.root.rglob('*') if p.is_file())

    def require(self, size):
        if self.used + size > self.cap:
            raise OSError("Output budget reached. Last complete checkpoint is safe. "
                          "Archive finished jobs outside the results folder before resuming.")
        if shutil.disk_usage(self.root).free < size + SAFETY:
            raise OSError("Low free disk space. Make space and rerun the same command.")

    def write(self, path, data):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Output must stay inside the chosen results folder")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        if tmp.exists():
            self.used -= footprint(tmp)
            tmp.unlink()
        self.require(len(data)+16384)
        old = footprint(path) if path.exists() else 0
        try:
            with tmp.open('wb') as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            new = footprint(tmp)
            if self.used+new > self.cap:
                raise OSError("Result would exceed the output budget")
            os.replace(tmp, path)
            self.used += new-old
        finally:
            tmp.unlink(missing_ok=True)

    def json(self, path, data):
        self.write(path, (to_json(data)+'\n').encode())

    def arrays(self, path, **data):
        buf = BytesIO()
        np.savez(buf, **data)
        self.write(path, buf.getvalue())


@contextmanager
def locked(root):
    """Prevent two writers from sharing a storage budget on macOS/Linux/Windows."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.writer.lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is writing in this results folder.") from exc
        yield


def estimate(c):
    """Both starts. Allow space for format headers, probes, plots and rotating saves."""
    from settings import MAX_TRACK_ROWS
    population = round(c.max_measure/c.track)*POP.itemsize*2
    blocks = round((c.max_warm+c.max_measure)/c.block)
    overhead = 2*blocks*50000 + 2*MAX_TRACK_ROWS*TRACE.itemsize + 3*2*c.n*10 + 8_000_000
    return population, population + overhead
