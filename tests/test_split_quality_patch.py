import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagvul.split import quality_patch

from datasets import Dataset, DatasetDict

from diagvul.split.quality_patch import artifact, build, select_exclusions
from diagvul.split.validation import dataset_counts


class QualityPatchTest(unittest.TestCase):
    def setUp(self):
        self.source = DatasetDict({
            split: Dataset.from_list([{'id': index, 'source_id': f'source/{index}',
                'code': 'void f() {}', 'label': split == 'train', 'split': split}])
            for index, split in zip([91, 7, 300], ['train', 'valid', 'test'])})
        self.entry = {'id': 91, 'source_id': 'source/91', 'split': 'train', 'label': True,
                      'code_sha256': hashlib.sha256(b'void f() {}').hexdigest()}

    def test_identity_checks_fail_closed(self):
        self.assertEqual(select_exclusions(self.source, [self.entry]), {91})
        for field, wrong in [('id', 92), ('source_id', 'other/91'), ('split', 'test'),
                             ('label', False), ('code_sha256', '0' * 64)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                select_exclusions(self.source, [{**self.entry, field: wrong}])
        with self.assertRaises(ValueError):
            select_exclusions(self.source, [self.entry, self.entry])

    def test_active_artifact_ignores_unreferenced_cache_and_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'dataset'
            self.source.save_to_disk(str(root))
            expected = artifact(root)
            cache = root / 'test/cache-unreferenced.arrow'
            cache.write_bytes(b'unreferenced cache')
            self.assertEqual(artifact(root), expected)
            shard = next((root / 'train').glob('data-*.arrow'))
            original = shard.read_bytes()
            target = Path(directory) / 'target.arrow'
            target.write_bytes(original)
            shard.unlink()
            shard.symlink_to(target)
            with self.assertRaises(ValueError):
                artifact(root)

    def test_build_never_overwrites_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = root / 'keep.txt'
            marker.write_text('preserve')
            with self.assertRaises(FileExistsError):
                build(root / 'missing', root, root / 'missing.json', contract_sha256='0' * 64)
            self.assertEqual(marker.read_text(), 'preserve')

    def test_build_preserves_parent_and_unchanged_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current, candidate = root / 'release_v2', root / '.quality_candidate'
            rows = self.source['train'].to_list()
            rows.append({**rows[0], 'id': 92, 'source_id': 'source/92'})
            self.source['train'] = Dataset.from_list(rows)
            self.source.save_to_disk(str(current))
            identity = artifact(current)[0]
            (current / 'summary.json').write_text(json.dumps({'output': dataset_counts(self.source)}))
            (current / 'change_ledger.jsonl').write_text('')
            (current / 'release_manifest.json').write_text(json.dumps({
                'status': 'complete', 'output_dataset_artifact': identity,
                'artifacts_sha256': {name: hashlib.sha256((current / name).read_bytes()).hexdigest()
                                     for name in ['summary.json', 'change_ledger.jsonl']}}))
            contract = root / 'contract.json'
            contract.write_text(json.dumps({'schema_version': 'diagvul.release_quality_exclusions.v1',
                'release_version': 'release_v2.1', 'parent_dataset_sha256': identity['sha256'],
                'parent_rows': 4, 'exclusions': [self.entry]}))
            before = {str(p.relative_to(current)): p.read_bytes()
                      for p in current.rglob('*') if p.is_file()}
            summary = build(current, candidate, contract,
                            contract_sha256=hashlib.sha256(contract.read_bytes()).hexdigest())
            self.assertEqual(summary['output']['rows'], 3)
            self.assertEqual(summary['output']['dataset'], str(candidate.resolve()))
            self.assertFalse(summary['policy']['stable_read_path'])
            self.assertEqual(summary['validation']['unchanged_splits_byte_identical'], ['valid', 'test'])
            self.assertEqual(before, {str(p.relative_to(current)): p.read_bytes()
                                      for p in current.rglob('*') if p.is_file()})
            self.assertEqual(json.loads((candidate / 'release_manifest.json').read_text())['status'], 'complete')
            with self.assertRaises(ValueError):
                build(current, current / 'nested', contract, contract_sha256='0' * 64)
            self.assertFalse((current / 'nested').exists())



    def prepare_parent(self, root):
        current, output = root / 'release_v2', root / 'release_v21'
        self.source['train'] = Dataset.from_list([
            *self.source['train'].to_list(),
            {**self.source['train'][0], 'id': 92, 'source_id': 'source/92'},
        ])
        self.source.save_to_disk(str(current))
        identity = artifact(current)[0]
        (current / 'summary.json').write_text(json.dumps({'output': dataset_counts(self.source)}))
        (current / 'change_ledger.jsonl').write_text('')
        (current / 'release_manifest.json').write_text(json.dumps({
            'status': 'complete', 'output_dataset_artifact': identity,
            'artifacts_sha256': {name: quality_patch.sha(current / name)
                                 for name in ('summary.json', 'change_ledger.jsonl')}}))
        contract = root / 'contract.json'
        contract.write_text(json.dumps({'schema_version': 'diagvul.release_quality_exclusions.v1',
            'release_version': 'release_v2.1', 'parent_dataset_sha256': identity['sha256'],
            'parent_rows': 4, 'exclusions': [self.entry]}))
        return current, output, contract

    def test_wrong_contract_and_parent_counts_fail_before_any_output(self):
        with tempfile.TemporaryDirectory() as directory:
            current, output, contract = self.prepare_parent(Path(directory))
            with self.assertRaisesRegex(ValueError, 'contract SHA-256'):
                build(current, output, contract, contract_sha256='0' * 64)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + '.staging').exists())
            config = json.loads(contract.read_text())
            config['parent_rows'] += 1
            contract.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Parent count'):
                build(current, output, contract, contract_sha256=quality_patch.sha(contract))
            self.assertFalse(output.exists())

    def test_roundtrip_failure_leaves_only_incomplete_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            current, output, contract = self.prepare_parent(Path(directory))
            before = {p.relative_to(current): p.read_bytes() for p in current.rglob('*') if p.is_file()}
            with patch.object(quality_patch, 'validate_round_trip', side_effect=ValueError('Injected roundtrip failure')):
                with self.assertRaisesRegex(ValueError, 'Injected roundtrip'):
                    build(current, output, contract, contract_sha256=quality_patch.sha(contract))
            self.assertFalse(output.exists())
            stage = output.with_name(output.name + '.staging')
            self.assertTrue(stage.exists())
            self.assertFalse((stage / 'release_manifest.json').exists())
            self.assertEqual(before, {p.relative_to(current): p.read_bytes() for p in current.rglob('*') if p.is_file()})

    def test_parent_metadata_drift_blocks_complete_manifest_and_final(self):
        with tempfile.TemporaryDirectory() as directory:
            current, output, contract = self.prepare_parent(Path(directory))
            validate = quality_patch.validate_round_trip
            def mutate_parent(**kwargs):
                validate(**kwargs)
                path = current / 'release_manifest.json'
                path.write_text(path.read_text() + '\n')
            with patch.object(quality_patch, 'validate_round_trip', side_effect=mutate_parent):
                with self.assertRaisesRegex(ValueError, 'Parent manifest changed'):
                    build(current, output, contract, contract_sha256=quality_patch.sha(contract))
            self.assertFalse(output.exists())
            self.assertFalse((output.with_name(output.name + '.staging') / 'release_manifest.json').exists())

    def test_destination_race_does_not_overwrite_foreign_output(self):
        with tempfile.TemporaryDirectory() as directory:
            current, output, contract = self.prepare_parent(Path(directory))
            install = quality_patch._install_no_replace
            def competing_writer(source, destination):
                destination.mkdir()
                (destination / 'owner.txt').write_text('another operation')
                install(source, destination)
            with patch.object(quality_patch, '_install_no_replace', side_effect=competing_writer):
                with self.assertRaises(FileExistsError):
                    build(current, output, contract, contract_sha256=quality_patch.sha(contract))
            self.assertEqual([p.name for p in output.iterdir()], ['owner.txt'])
            self.assertEqual((output / 'owner.txt').read_text(), 'another operation')

    def test_required_parent_metadata_must_be_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            current, output, contract = self.prepare_parent(Path(directory))
            path = current / 'release_manifest.json'
            manifest = json.loads(path.read_text())
            del manifest['artifacts_sha256']['change_ledger.jsonl']
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'required provenance'):
                build(current, output, contract, contract_sha256=quality_patch.sha(contract))
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
