"""Verify frozen data lineage and reuse notebook split assignments."""
import hashlib
import json
import numpy as np
import pandas as pd
from .config import load_config, project_paths
from .feature_engineering import build_features, INPUT_COLS


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_manifest(config, gold):
    m = read_json(gold / 'manifest.json')
    for key in ('source_sha256', 'schema_version', 'feature_version', 'target'):
        if m[key] != config['dataset'][key]:
            raise ValueError(f'Manifest mismatch: {key}')
    if m['baseline_features'] != INPUT_COLS or set(m['features']) & {'ID', m['target'], *m['excluded_demographics']}:
        raise ValueError('Invalid feature manifest')
    return m


def load_table(gold, manifest, name):
    path = gold / f'{name}.parquet'
    spec = manifest['artifacts'][path.name]
    if sha(path) != spec['sha256']:
        raise ValueError(f'Checksum mismatch: {name}')
    frame = pd.read_parquet(path)
    if len(frame) != spec['rows'] or list(frame.columns) != spec['columns']:
        raise ValueError(f'Schema mismatch: {name}')
    return frame


def verify_feature_parity(config, paths, manifest):
    d = config['dataset']
    silver = paths['interim'] / f"uci{d['uci_id']}_{d['source_sha256']}_schema_{d['schema_version']}.parquet"
    if sha(silver) != manifest['silver_file_sha256']:
        raise ValueError('Silver checksum mismatch')
    raw = pd.read_parquet(silver).set_index('ID', verify_integrity=True)
    assignments = load_table(paths['gold'], manifest, 'split_assignments')
    if not assignments.ID.is_unique or set(assignments.ID) != set(raw.index) or set(assignments.split) != {'train','validation','test'}:
        raise ValueError('Invalid split coverage')
    for name in ('train','validation','test'):
        part = assignments.loc[assignments.split == name].sort_values('row')
        if not np.array_equal(part.row, np.arange(len(part))):
            raise ValueError('Invalid row ordering')
        source = raw.loc[part.ID].reset_index(drop=True)
        expected = load_table(paths['gold'], manifest, name)
        actual = build_features(source).assign(**{manifest['target']: source[manifest['target']].astype(int)})
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-10, atol=1e-10)
        print(f'{name}: feature parity verified ({len(actual)} rows)')


if __name__ == '__main__':
    c = load_config(); p = project_paths(c)
    verify_feature_parity(c, p, load_manifest(c, p['gold']))
