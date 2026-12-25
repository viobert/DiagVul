#!/usr/bin/env python3
"""Check a wheel's contents against the reviewed Git commit, without echoing secrets."""
from __future__ import annotations
import argparse
from pathlib import Path, PurePosixPath
import subprocess
import zipfile
from check_release import PATTERNS, PUBLIC_EMAILS


def check(wheel: Path, root: Path) -> list[tuple[str, str]]:
    findings = []
    tracked = set(subprocess.check_output(['git', '-C', str(root), 'ls-tree', '-r', '--name-only', 'HEAD']).decode().splitlines())
    with zipfile.ZipFile(wheel) as archive:
        members = set(archive.namelist())
        for source_name in tracked:
            if source_name.startswith('src/diagvul/') and (source_name.endswith('.py')
                    or source_name.startswith('src/diagvul/resources/')):
                if source_name.removeprefix('src/') not in members:
                    findings.append((source_name, 'required_source_missing_from_wheel'))
        for item in archive.infolist():
            name = item.filename
            path = PurePosixPath(name)
            if item.is_dir():
                continue
            if path.is_absolute() or '..' in path.parts or (item.external_attr >> 16) & 0o170000 == 0o120000:
                findings.append((name, 'unsafe_archive_member'))
                continue
            content = archive.read(name)
            if name.startswith('diagvul/'):
                source_name = 'src/' + name
                if source_name not in tracked:
                    findings.append((name, 'not_in_reviewed_source_commit'))
                elif content != subprocess.check_output(['git', '-C', str(root), 'show', 'HEAD:' + source_name]):
                    findings.append((name, 'source_content_differs_from_commit'))
            elif '.dist-info/' not in name:
                findings.append((name, 'unexpected_top_level_member'))
            try:
                text = content.decode('utf-8')
            except UnicodeDecodeError:
                findings.append((name, 'unreviewed_binary_member'))
                continue
            for category, pattern in PATTERNS.items():
                hits = list(pattern.finditer(text))
                if category == 'email_address':
                    hits = [m for m in hits if m.group() not in PUBLIC_EMAILS
                            and not m.group().endswith(('@example.org', '@example.com', '@example.invalid'))]
                if hits:
                    findings.append((name, category))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    findings = check(args.wheel, args.root)
    for name, category in findings:
        print(f'{name}: {category}')
    print(f'Wheel review: {len(findings)} finding(s).')
    return int(bool(findings))

if __name__ == '__main__':
    raise SystemExit(main())
