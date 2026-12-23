import os
import re

_RUN_RE = re.compile(rb"(.)\1+", re.DOTALL)
_SINGLE_TABLE = {i: chr(i) + "1" for i in range(256)}


def encode_hybrid(line):
    parts = []
    append = parts.append
    pos = 0
    for m in _RUN_RE.finditer(line):
        s = m.start()
        if s > pos:
            append(line[pos:s].decode("latin1").translate(_SINGLE_TABLE).encode("latin1"))
        append(line[s:s + 1] + str(m.end() - s).encode())
        pos = m.end()
    n = len(line)
    if pos < n:
        append(line[pos:].decode("latin1").translate(_SINGLE_TABLE).encode("latin1"))
    return b"".join(parts)


def encode_numpy(line, np):
    a = np.frombuffer(line, dtype=np.uint8)
    n = a.size
    if n == 0:
        return b""

    idx = np.flatnonzero(a[1:] != a[:-1]) + 1
    nruns = idx.size + 1
    starts = np.empty(nruns, dtype=np.int64)
    starts[0] = 0
    starts[1:] = idx
    ends = np.empty(nruns, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1] = n
    counts = ends - starts
    chars = a[starts]

    max_count = int(counts.max())
    if max_count < 10:
        out = np.empty(nruns * 2, dtype=np.uint8)
        out[0::2] = chars
        out[1::2] = counts.astype(np.uint8) + 48
        return out.tobytes()

    digits = np.ones(nruns, dtype=np.int64)
    p = 10
    while p <= max_count:
        digits[counts >= p] += 1
        p *= 10

    widths = digits + 1
    total = int(widths.sum())
    out = np.empty(total, dtype=np.uint8)
    out_starts = np.empty(nruns, dtype=np.int64)
    out_starts[0] = 0
    if nruns > 1:
        np.cumsum(widths[:-1], out=out_starts[1:])
    out[out_starts] = chars

    rem = counts.copy()
    off = out_starts + digits
    for _ in range(int(digits.max())):
        mask = rem > 0
        r = rem[mask]
        out[off[mask]] = (r % 10 + 48).astype(np.uint8)
        rem[mask] = r // 10
        off[mask] -= 1

    return out.tobytes()


def encode_line(line, np):
    if np is not None and len(line) > 3500000:
        return encode_numpy(line, np)
    return encode_hybrid(line)


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    data = data.rstrip(b"\r\n")

    lines = []
    for raw in data.split(b"\n"):
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        lines.append(raw)

    np = None
    for line in lines:
        if len(line) > 3500000:
            try:
                import numpy as np  # noqa: F811
            except Exception:
                np = None
            break

    encoded = [encode_line(line, np) for line in lines]
    payload = b"\n".join(encoded) + b"\n"

    os.makedirs("/output", exist_ok=True)
    out_name = os.path.splitext(name)[0] + ".out"
    with open("/output/" + out_name, "wb") as f:
        f.write(payload)


main()
