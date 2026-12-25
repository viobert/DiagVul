#!/usr/bin/env python3
"""Exercise installed entry points outside a source checkout without network or GPUs."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

COMMANDS = ('data', 'annotate', 'collect', 'infer', 'prepare-training', 'prepare-prompts',
            'train', 'model', 'evaluate-binary', 'evaluate-structured', 'evaluate-structured-fixed')
COLLECTION_COMMANDS = ('rollup', 'audit-acquisition', 'audit-candidates', 'review')


def smoke(site: Path) -> None:
    with tempfile.TemporaryDirectory(prefix='diagvul-smoke-') as working:
        env = {**os.environ, 'PYTHONPATH': str(site.resolve())}
        for command in (None, *COMMANDS, *(f'collect {name}' for name in COLLECTION_COMMANDS)):
            arguments = [sys.executable, '-m', 'diagvul']
            if command:
                arguments.extend(command.split())
            result = subprocess.run([*arguments, '--help'], cwd=working, env=env,
                                    capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise RuntimeError(f'Installed entry failed: {command or "root"}\n{result.stderr}')
        # Help alone never reaches the source inventory that broke candidate builds.
        result = subprocess.run(
            [sys.executable, '-c',
             'from importlib.metadata import distribution; '
             'entries = {e.name: e.value for e in distribution("diagvul").entry_points '
             'if e.group == "console_scripts"}; '
             'assert entries == {"diagvul": "diagvul.entry:main"}, entries; '
             'from diagvul.collection.candidate_build.pipeline import candidate_build_implementation_sha256; '
             'digest = candidate_build_implementation_sha256(); '
             'assert len(digest) == 64 and int(digest, 16) >= 0'],
            cwd=working, env=env, capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            raise RuntimeError(f'Installed command/source contract failed:\n{result.stderr}')
        print(f'Installed CLI smoke: {len(COMMANDS) + len(COLLECTION_COMMANDS) + 1} entry points '
              'with one console command and candidate source inventory passed.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', required=True, type=Path)
    smoke(parser.parse_args().site)

if __name__ == '__main__':
    main()
