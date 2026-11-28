#!/usr/bin/env python3
"""Compare rebuilt tables with the reference copies.  Usage: python check_tables.py OUT REFERENCE"""
import os, sys

out, ref = sys.argv[1], sys.argv[2]
same, different, missing = [], [], []
for name in sorted(os.listdir(ref)):
    if not name.endswith(".tex"):
        continue
    p = os.path.join(out, name)
    if not os.path.exists(p):
        missing.append(name)
    elif open(p).read() == open(os.path.join(ref, name)).read():
        same.append(name)
    else:
        different.append(name)
print(f"{len(same)} tables identical, {len(different)} different, {len(missing)} not built")
for label, names in (("different", different), ("not built", missing)):
    for n in names:
        print(f"  {label}: {n}")
sys.exit(1 if different or missing else 0)
