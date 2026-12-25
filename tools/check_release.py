#!/usr/bin/env python3
"""Scan Git's indexed files without printing sensitive matched content."""
from __future__ import annotations
import argparse
from pathlib import Path, PurePosixPath
import re
import posixpath
import subprocess
import sys

PATTERNS = {
    'personal_absolute_path': re.compile(r'/(?:home|Users)/[a-zA-Z0-9_.-]+/'),
    'private_network_address': re.compile(r'(?<![\d.])(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?![\d.])'),
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'credential_token': re.compile(r'\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b'),
    'url_credentials': re.compile(r'https?://[^/\s:@]+:[^/\s@]+@'),
    'email_address': re.compile(r'\b[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
}
# Reserved documentation addresses are deliberately public synthetic examples.
PUBLIC_EMAILS = {'diagvul@users.noreply.github.com'}
BLOCKED_COMPONENTS = {'.ssh', 'env', 'private', 'checkpoints', 'node_modules', '__pycache__'}
BLOCKED_SUFFIXES = {'.pem', '.key', '.p12', '.pfx', '.arrow', '.parquet', '.safetensors', '.pt', '.pyc'}


def scan(root: Path) -> list[tuple[str, int, str]]:
    indexed = subprocess.check_output(['git', '-C', str(root), 'ls-files', '--stage', '-z'])
    indexed_names = {entry.split('\t', 1)[1] for entry in indexed.decode().split('\0') if entry}
    problems: list[tuple[str, int, str]] = []
    for entry in indexed.decode().split('\0'):
        if not entry:
            continue
        metadata, name = entry.split('\t', 1)
        mode, oid, stage = metadata.split()
        path = PurePosixPath(name)
        if stage != '0':
            problems.append((name, 0, 'unmerged_index'))
            continue
        if (set(path.parts) & BLOCKED_COMPONENTS or path.suffix in BLOCKED_SUFFIXES
                or '.local.' in path.name or path.name.startswith('.env')):
            problems.append((name, 0, 'private_or_generated_file'))
        content = subprocess.check_output(['git', '-C', str(root), 'cat-file', 'blob', oid])
        if mode == '120000':
            link = content.decode('utf-8')
            target_name = posixpath.normpath(posixpath.join(str(path.parent), link))
            if PurePosixPath(link).is_absolute() or target_name == '..' or target_name.startswith('../'):
                problems.append((name, 0, 'unsafe_symlink_target'))
            elif set(PurePosixPath(target_name).parts) & BLOCKED_COMPONENTS:
                problems.append((name, 0, 'private_symlink_target'))
            elif target_name not in indexed_names and not any(n.startswith(target_name + '/') for n in indexed_names):
                problems.append((name, 0, 'untracked_symlink_target'))
            continue
        if len(content) > 2 * 1024 * 1024:
            problems.append((name, 0, 'oversized_file'))
        try:
            lines = content.decode('utf-8').splitlines()
        except UnicodeDecodeError:
            problems.append((name, 0, 'unreviewed_binary_file'))
            continue
        for number, line in enumerate(lines, 1):
            for category, pattern in PATTERNS.items():
                matches = list(pattern.finditer(line))
                if category == 'email_address':
                    matches = [m for m in matches if m.group() not in PUBLIC_EMAILS
                               and not m.group().endswith(('@example.com', '@example.org', '@example.invalid'))
                               and not (name.startswith('tests/') and m.group() == 'user' + '@github.com')]
                if matches:
                    problems.append((name, number, category))
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    problems = scan(args.root.resolve())
    for name, line, category in problems:
        print(f'{name}:{line}: {category}')
    print(f'Release index scan: {len(problems)} finding(s).')
    return int(bool(problems))

if __name__ == '__main__':
    raise SystemExit(main())
