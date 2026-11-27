"""Read-only cohort relation checks against a hash-bound packaged release snapshot."""
import hashlib
import json
from importlib.resources import files
from itertools import combinations

CAVEAT = 'absence of a recorded edge is not proof of independence'


def check_independence(datasets: list[str]) -> dict:
    """Preserve recorded units; neither infer identity nor grant dataset admission."""
    if not isinstance(datasets, list) or any(not isinstance(x, str) or not x for x in datasets):
        raise ValueError('datasets must be a list of nonempty identifiers')
    resource = files('pca_research_agent').joinpath('independence_data')
    raw = resource.joinpath('independence.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != resource.joinpath('independence.sha256').read_text().strip():
        raise ValueError('Independence snapshot sha256 mismatch')
    snapshot = json.loads(raw)
    resolved = []
    for original in datasets:
        identifier = original
        for prefix in ('cbioportal:', 'gdc_biotab:'):
            identifier = identifier.removeprefix(prefix)
        identifier = snapshot['aliases'].get(identifier, identifier)
        if identifier not in snapshot['known_ids'] and ':' in identifier:
            # v9 Q02: hosts wrote "geo:GSE70768"; a namespace prefix must not hide a known ID.
            bare = identifier.split(':', 1)[1].strip()
            identifier = snapshot['aliases'].get(bare, bare) if bare else identifier
        resolved.append({'input': original, 'dataset_id': identifier,
                         'status': ('KNOWN_TO_RELEASE' if identifier in snapshot['known_ids']
                                    else 'UNKNOWN_TO_RELEASE')})
    pairs = []
    for left, right in combinations(resolved, 2):
        matches = [edge for edge in snapshot['edges'] if
                   {edge['left_dataset_id'], edge['right_dataset_id']} ==
                   {left['dataset_id'], right['dataset_id']}]
        base = {'datasets': [left['input'], right['input']]}
        if matches:
            pairs.extend({**base, **edge, 'verdict': 'NOT_INDEPENDENT'} for edge in matches)
            continue
        unknown = 'UNKNOWN_TO_RELEASE' in (left['status'], right['status'])
        same = not unknown and left['dataset_id'] == right['dataset_id']
        status = ('UNKNOWN_TO_RELEASE' if unknown else
                  'NOT_INDEPENDENT' if same else 'NO_RECORDED_OVERLAP')
        pairs.append({**base, 'verdict': status,
                      'relation_type': 'SAME_DATASET_IDENTIFIER' if same else status,
                      'identity_level': 'NA_NOT_ESTABLISHED',
                      'shared_patients_n': 'NA_NOT_ESTABLISHED',
                      'shared_specimens_n': 'NA_NOT_ESTABLISHED',
                      'shared_sample_records_n': 'NA_NOT_ESTABLISHED',
                      'decision': None, 'required_action': None,
                      'evidence_source_url': None, 'checked_at': None,
                      'caveat': CAVEAT})
    # An unknown identifier was never checked, so it cannot report "no recorded overlap".
    verdict = ('NOT_INDEPENDENT' if any(p['verdict'] == 'NOT_INDEPENDENT' for p in pairs)
               else 'UNKNOWN_TO_RELEASE' if any(p['verdict'] == 'UNKNOWN_TO_RELEASE' for p in pairs)
               else 'NO_RECORDED_OVERLAP')
    return {'verdict': verdict, 'caveat': CAVEAT, 'datasets': resolved, 'pairs': pairs,
            'release_version': snapshot['release_version'],
            'release_manifest_sha256': snapshot['release_manifest_sha256'],
            'snapshot_sha256': digest}
