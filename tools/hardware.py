"""hardware.py : the four cards of CUDA_VISIBLE_DEVICES, the links between them, the disks and the port. It only looks and changes nothing."""
from __future__ import annotations

import csv
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path


def ask(*words: str) -> str:
    try:
        return re.sub(r"\x1b\[[0-9;]*m", "", subprocess.run(["nvidia-smi", *words], capture_output=True, text=True, check=True).stdout)
    except FileNotFoundError:
        raise SystemExit("nvidia-smi is missing. Install the NVIDIA driver.") from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"nvidia-smi failed: {(error.stderr or error.stdout).strip()[:300]}") from None


def cards() -> list[int]:
    rows = [[w.strip() for w in row] for row in csv.reader(ask("--query-gpu=index,uuid,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits").splitlines())]
    wanted = [w for w in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if w]
    if len(set(wanted)) != 4 or len(wanted) != 4:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to four different cards, for example 0,1,2,3.")
    known = {key: row for row in rows for key in (row[0], row[1])}
    if any(w not in known for w in wanted):
        raise SystemExit("A card of CUDA_VISIBLE_DEVICES is not there. See nvidia-smi -L.")
    chosen = [known[w] for w in wanted]
    for index, _, name, total, used, driver in chosen:
        if "V100" not in name or int(total) < 32000:
            raise SystemExit(f"Card {index} is a {name} with {total} MiB. This build needs Tesla V100 cards with 32 GB.")
        if int(used) > 100:
            raise SystemExit(f"Card {index} is in use ({used} MiB). Nothing was stopped.")
        if int(driver.split(".")[0]) < 525:
            raise SystemExit(f"Driver {driver} is too old for the CUDA 12 runtime. Use 525 or newer; we use 580.")
    return [int(row[0]) for row in chosen]


def mesh(order: list[int]) -> None:
    rows = [line.split() for line in ask("topo", "-m").splitlines() if line.strip()]
    columns = [w for w in rows[0] if re.fullmatch(r"GPU\d+", w)]
    links = {row[0]: dict(zip(columns, row[1:])) for row in rows[1:] if row[0] in columns}
    for a in order:
        for b in order:
            if a != b and not links.get(f"GPU{a}", {}).get(f"GPU{b}", "").startswith("NV"):
                raise SystemExit(f"Cards {a} and {b} have no NVLink between them. The kernels store straight into the other three cards. See nvidia-smi topo -m.")


def room() -> None:
    port = int(os.environ.get("PORT", "18047"))
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit(f"Port {port} is taken. Set PORT to a free one.") from None
    for name, need, what in (("MODEL_DIR", 66, "the model"), ("PACK_DIR", 66, "the packed weights")):
        folder = Path(os.environ[name])
        if any(folder.rglob("*.safetensors")) or any(folder.rglob("*.1cw")):
            continue
        at = next(p for p in (folder, *folder.parents) if p.exists())
        free = shutil.disk_usage(at).free // 10**9
        if free < need:
            raise SystemExit(f"{folder} needs {need} GB for {what} and has {free}. Set {name} to a folder on another disk.")
    memory = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")) // 2**20
    if memory < 32:
        raise SystemExit(f"{memory} GiB of memory are free. The server wants 32.")


if __name__ == "__main__":
    chosen = cards()
    mesh(chosen)
    room()
    print(f"Cards {', '.join(map(str, chosen))}: four idle V100s with 32 GB, each linked to the other three. Disk, memory and port are fine.")
