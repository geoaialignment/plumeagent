"""Rebuild the original repository layout from this package so that every script runs with its own repo-relative paths.

Usage: python make_layout.py <empty target directory>
LAYOUT.csv maps each package file to the path it had in the study repository (matched by content hash).
Afterwards run the commands in README.md from the target directory with PYTHONPATH=src.
"""
import csv, os, shutil, sys
P = os.path.dirname(os.path.abspath(__file__))
T = os.path.abspath(sys.argv[1])
n = 0
for row in csv.DictReader(open(os.path.join(P, 'LAYOUT.csv'), newline='')):
    dst = os.path.join(T, row['original_repo_path'])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.join(P, row['package_path']), dst); n += 1
print(n, 'files written to', T)
