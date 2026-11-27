import copy
from pathlib import Path

from .storage import digest

POLICY = 'angular_section_delivery_v1'
FIELDS = {'bin', 'samples', 'radius_quantiles', 'status', 'failed', 'warnings', 'error',
    'uncertainty', 'id', 'metric_id', 'measurement_id', 'defect_id', 'evidence'}


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(state):
    value = state.spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Angular section delivery requires its exact frozen binding')
    return True


def records(node, parent):
    from .diagnostic_evidence_delivery import numeric
    if (not isinstance(parent, dict) or not numeric(parent.get('y_native'))
            or type(parent.get('intersection_samples')) is not int
            or parent['intersection_samples'] < 0 or not isinstance(node, list) or not node):
        return False
    identities = set()
    for row in node:
        if (not isinstance(row, dict) or set(row) - FIELDS or not {'bin', 'samples', 'radius_quantiles'} <= set(row)
                or type(row['bin']) is not int or row['bin'] < 0 or row['bin'] in identities
                or type(row['samples']) is not int or row['samples'] < 0
                or not isinstance(row['radius_quantiles'], list)
                or not all(numeric(value) for value in row['radius_quantiles'])):
            return False
        identities.add(row['bin'])
    return True


def project(node, parent, pointer, pinned, measurements, index):
    if not records(node, parent):
        return None
    retained = []
    for offset, row in enumerate(node):
        location = pointer + '/' + str(offset)
        referenced = any(ref == location or ref.startswith(location + '/') for ref in pinned)
        named = any(row.get(key) in measurements for key in ('id', 'metric_id', 'measurement_id', 'defect_id'))
        flagged = (row['samples'] == 0 or row.get('failed') is True
            or row.get('status') not in (None, 'pass', 'passed', 'clear', 'verified_clear', 'ok')
            or any(row.get(key) for key in ('warnings', 'error', 'uncertainty', 'defect_id')))
        if referenced or named or flagged:
            retained.append(dict(offset=offset, record=copy.deepcopy(row)))
    return dict(index, structure='angular_bins_v1', record_fields=sorted(set().union(*(set(row) for row in node))),
        retained_records=retained, zero_sample_count=sum(row['samples'] == 0 for row in node),
        unexpanded_count=len(node) - len(retained),
        interpretation='Zero samples and unexpanded records are not automatic geometry failures or passes. '
            'Section-wide measurements remain in the parent; exact rows retain their original order and values.')
