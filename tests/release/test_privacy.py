import importlib.util
from pathlib import Path
import subprocess

spec = importlib.util.spec_from_file_location('release_gate', Path(__file__).resolve().parents[2] / 'tools/check_release.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_scans_index_not_worktree_and_reports_category_only(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    bad = '/' + 'home/' + 'example/private/data'
    path = tmp_path / 'config.txt'
    path.write_text(bad)
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'config.txt'], check=True)
    path.write_text('clean working tree does not erase indexed secret')
    findings = module.scan(tmp_path)
    assert findings == [('config.txt', 1, 'personal_absolute_path')]
    assert bad not in str(findings)


def test_rejects_links_to_untracked_private_files(tmp_path):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / 'env').mkdir()
    (tmp_path / 'env/.env').write_text('private fixture')
    (tmp_path / 'config').symlink_to('env/.env')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'config'], check=True)
    assert module.scan(tmp_path) == [('config', 0, 'private_symlink_target')]
