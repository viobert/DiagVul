#!/usr/bin/env python3
"""Build only committed source in a clean temporary directory, then inspect the wheel."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from check_release import scan
from check_wheel import check
from smoke_install import smoke


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='A new output directory; existing paths are rejected')
    args = parser.parse_args()
    root = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel']).decode().strip())
    if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=normal']).strip():
        raise RuntimeError('Commit or remove unreviewed work before building a release')
    if scan(root):
        raise RuntimeError('Release index scan failed; run tools/check_release.py for locations')
    tracked = set(subprocess.check_output(['git', '-C', str(root), 'ls-files']).decode().splitlines())
    ignored_source = [p.relative_to(root).as_posix() for p in (root / 'src/diagvul').rglob('*.py')
                      if '__pycache__' not in p.parts and p.relative_to(root).as_posix() not in tracked]
    if ignored_source:
        raise RuntimeError(f'Unreviewed or ignored Python source remains: {ignored_source}')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='diagvul-release-') as temporary:
        work = Path(temporary)
        archive = work / 'source.tar'
        subprocess.run(['git', '-C', str(root), 'archive', '--format=tar', '-o', str(archive), 'HEAD'], check=True)
        checkout = work / 'source'
        checkout.mkdir()
        with tarfile.open(archive) as bundle:
            bundle.extractall(checkout, filter='data')
        epoch = subprocess.check_output(['git', '-C', str(root), 'show', '-s', '--format=%ct', 'HEAD']).decode().strip()
        subprocess.run([sys.executable, '-m', 'pip', 'wheel', '.', '--no-deps', '--no-build-isolation', '-w', str(output)],
                       cwd=checkout, env={**os.environ, 'SOURCE_DATE_EPOCH': epoch}, check=True)
        wheels = list(output.glob('*.whl'))
        if len(wheels) != 1:
            raise RuntimeError('Expected exactly one wheel')
        findings = check(wheels[0], root)
        if findings:
            for name, category in findings:
                print(f'{name}: {category}', file=sys.stderr)
            raise RuntimeError('Built artifact failed review; do not distribute')
        installed = work / 'installed'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target', str(installed), str(wheels[0])], check=True)
        smoke(installed)
        print(f'Verified wheel: {wheels[0]}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
