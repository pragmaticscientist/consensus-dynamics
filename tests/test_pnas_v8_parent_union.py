"""Recovered parent manifests preserve actual attempt definitions and coverage."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from consensus_dynamics import pnas_individual_v8 as v8, pnas_v8_controls as controls
from tests.test_pnas_v8_controls import _scripted_parent


class ParentUnionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        games = [_scripted_parent(replicate=i) for i in (1, 2)]
        self.definitions = [dict(tasks=[game['task'] for game in games]),
                            dict(tasks=[games[1]['task']], recovery=True)]
        self.refs = []
        self.selections = {}
        for index, definition in enumerate(self.definitions):
            path = self.root / f'definition-{index}.json'
            path.write_text(json.dumps(definition))
            self.refs.append(dict(path=str(path), sha256=controls.file_sha256(path)))
            self.selections[path] = dict(family='scripted-parents', protocol_design=v8.PARENT_DESIGN,
                task_ids=[task['task_id'] for task in definition['tasks']])
        inputs = []
        for index, game in enumerate(games):
            game['definition_sha256'] = controls.fingerprint(self.definitions[index])
            path = self.root / f'game-{index}.json'
            path.write_text(json.dumps(game))
            inputs.append(dict(game['task'], path=str(path), sha256=controls.file_sha256(path),
                protocol_design=v8.PARENT_DESIGN,
                source_definition_path=self.refs[index]['path'],
                source_definition_sha256=self.refs[index]['sha256']))
        self.manifest = dict(campaign_family=v8.CAMPAIGN_FAMILY, prompt_version='v8',
            objective='individual', kind='scripted-parents', status='complete',
            source_definitions=self.refs, inputs=inputs)
        self.path = self.root / 'manifest.json'

    def read(self, manifest=None):
        self.path.write_text(json.dumps(manifest or self.manifest))
        # This test isolates union provenance; existing native tests exercise the
        # saved-schedule recomputation. Real union preflight repeats it unmocked.
        with patch.object(controls, 'validated_saved_schedule', side_effect=lambda path: self.selections[path]):
            return controls.read_parent_manifest(self.path, expected_kind='scripted-parents',
                                                 expected_design=v8.PARENT_DESIGN)

    def test_original_plus_recovery_is_complete_without_duplicate_observations(self):
        _, rows = self.read()
        self.assertEqual(set(rows), {'support-01/rep-01', 'support-01/rep-02'})
        self.assertEqual(rows['support-01/rep-02']['meta']['source_definition_path'], self.refs[1]['path'])

    def test_recovery_cannot_be_relabelled_as_original(self):
        bad = copy.deepcopy(self.manifest)
        bad['inputs'][1].update(source_definition_path=self.refs[0]['path'],
                                source_definition_sha256=self.refs[0]['sha256'])
        with self.assertRaisesRegex(ValueError, 'actual source definition/task'):
            self.read(bad)

    def test_missing_cell_remains_missing(self):
        bad = copy.deepcopy(self.manifest)
        bad['inputs'].pop()
        with self.assertRaisesRegex(ValueError, 'exact validated scheduled task IDs'):
            self.read(bad)

    def test_definition_byte_tampering_is_rejected(self):
        Path(self.refs[1]['path']).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'source path/hash'):
            self.read()

    def test_task_binding_is_checked_even_with_updated_artifact_hash(self):
        bad = copy.deepcopy(self.manifest)
        row = bad['inputs'][1]
        path = Path(row['path'])
        game = json.loads(path.read_text())
        game['task']['seed'] += 1
        path.write_text(json.dumps(game))
        row['sha256'] = controls.file_sha256(path)
        with self.assertRaisesRegex(ValueError, 'actual source definition/task'):
            self.read(bad)

    def test_duplicate_valid_cell_is_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad['inputs'].append(copy.deepcopy(bad['inputs'][1]))
        with self.assertRaisesRegex(ValueError, 'unique'):
            self.read(bad)
