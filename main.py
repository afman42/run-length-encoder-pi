import os
import re

_RUN_RE = re.compile(rb"(.)\1+", re.DOTALL)
_SINGLE_TABLE = {i: chr(i) + "1" for i in range(256)}
_COUNT_BYTES = [str(i).encode() for i in range(1, 257)]


def encode_hybrid(line):
    finditer = _RUN_RE.finditer
    table = _SINGLE_TABLE
    count_bytes = _COUNT_BYTES
    parts = []
    append = parts.append
    pos = 0
    end = len(line)
    for m in finditer(line):
        s = m.start()
        if s > pos:
            append(line[pos:s].decode("latin1").translate(table).encode("latin1"))
        e = m.end()
        run = e - s
        append(line[s:s + 1] + (count_bytes[run - 1] if run <= 256 else str(run).encode()))
        pos = e
    if pos < end:
        append(line[pos:].decode("latin1").translate(table).encode("latin1"))
    return b"".join(parts)


def encode_numpy(line, np):
    a = np.frombuffer(line, dtype=np.uint8)
    n = a.size
    if n == 0:
        return b""

    idx = np.flatnonzero(a[1:] != a[:-1])
    idx += 1
    nruns = idx.size + 1
    starts = np.empty(nruns, dtype=np.int64)
    starts[0] = 0
    starts[1:] = idx
    counts = np.empty(nruns, dtype=np.int64)
    if nruns > 1:
        np.subtract(idx, starts[:-1], out=counts[:-1])
    counts[-1] = n - starts[-1]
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
    out = np.empty(total + 1, dtype=np.uint8)
    out_starts = np.empty(nruns, dtype=np.int64)
    out_starts[0] = 0
    if nruns > 1:
        np.cumsum(widths[:-1], out=out_starts[1:])
    out[out_starts] = chars

    rem = counts
    off = out_starts + digits
    for _ in range(int(digits.max())):
        out[np.where(rem > 0, off, total)] = (rem % 10 + 48).astype(np.uint8)
        rem = rem // 10
        off -= 1

    return out[:total].tobytes()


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

    if max(map(len, lines)) > 3500000:
        try:
            import numpy as np
        except Exception:
            np = None
    else:
        np = None

    encoded = [encode_line(line, np) for line in lines]
    payload = b"\n".join(encoded) + b"\n"

    os.makedirs("/output", exist_ok=True)
    out_name = os.path.splitext(name)[0] + ".out"
    with open("/output/" + out_name, "wb") as f:
        f.write(payload)


main()
