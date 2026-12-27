#!/usr/bin/env python3
"""Processor test of a header, then the same test on copies broken on purpose; each of those must fail.

host_break.py TEST.cpp HEADER BREAKS OUT_DIR   (from the repository's root)
HEADER is relative to csrc/sm70. BREAKS holds one `from ==> to` a line, each replaced once.
"""
import pathlib
import shutil
import subprocess
import sys

test, header, breaks, out = sys.argv[1:]
root = pathlib.Path("csrc/sm70")
out = pathlib.Path(out)


def run(name, include):
    exe = out / name
    subprocess.run(["g++", "-O2", "-std=c++20", "-I", include, "-I", root, test, "-o", exe], check=True)
    done = subprocess.run([exe], capture_output=True, text=True)
    return done.returncode, done.stdout.strip().splitlines()


out.mkdir(parents=True, exist_ok=True)
code, lines = run("good", root)
print("\n".join(lines[-4:]))
fine = code == 0
source = (root / header).read_text()
for i, line in enumerate(l for l in pathlib.Path(breaks).read_text().splitlines() if l):
    old, new = line.split(" ==> ")
    if old not in source:
        sys.exit(f"not in {header}: {old}")
    copy = out / f"broken{i}"
    shutil.rmtree(copy, ignore_errors=True)
    # The whole folder, so that the headers beside it are found from the copy.
    shutil.copytree((root / header).parent, (copy / header).parent, ignore=shutil.ignore_patterns("*.cu"))
    (copy / header).write_text(source.replace(old, new, 1))
    code, lines = run(f"broken{i}.exe", copy)
    fine &= code != 0
    print(f"broken {i} {'found' if code else 'NOT FOUND'}: {old} -> {new}")
print("ALL AS EXPECTED" if fine else "WRONG")
sys.exit(not fine)
