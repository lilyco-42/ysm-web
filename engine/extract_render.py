"""Extract renders/turnaround.png bytes from a YSM ZIP provided on stdin."""
from __future__ import annotations

import io
import sys
import zipfile


def main():
    raw = sys.stdin.buffer.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for name in zf.namelist():
            if name.endswith("renders/turnaround.png"):
                sys.stdout.buffer.write(zf.read(name))
                return
    raise SystemExit("turnaround.png not found in ZIP")


if __name__ == "__main__":
    main()
