import copy

from common import object_hash


def relocate(value, source, destination):
    if isinstance(value, dict):
        return {key: relocate(item, source, destination) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, source, destination) for item in value]
    if isinstance(value, str) and value.startswith(str(source) + '/'):
        return str(destination) + value[len(str(source)):]
    return value


def migrate(data, source, destination, ancestor_data, ancestor, summarizer=None):
    originals = {row['id']: row for row in ancestor_data['diagnostics']}
    repairs, bindings = {}, []
    for row in data['diagnostics']:
        if row['status'] == 'running':
            raise ValueError('Unfinished diagnostic cannot be migrated')
        canonical = row['findings']
        if object_hash(row['findings']) != row['result_hash']:
            original = originals.get(row['id'])
            if (not original or object_hash(original['findings']) != original['result_hash']
                    or relocate(original, ancestor, source) != row):
                raise ValueError('Diagnostic differs by more than verified source path relocation')
            canonical = original['findings']
            bindings.append(dict(id=row['id'], source_run=str(ancestor), result_hash=row['result_hash'],
                original_findings_retained=True, numerical_values_changed=False,
                observed_relocated_hash=object_hash(row['findings'])))
        repairs[row['result_hash']] = (row['id'], row['findings'], canonical)

    def visit(value):
        if isinstance(value, dict):
            result = {key: visit(child) for key, child in value.items() if key != 'findings'}
            if 'findings' in value:
                findings = value['findings']
                checksum = value.get('result_hash')
                if checksum:
                    if object_hash(findings) != checksum:
                        repair = repairs.get(checksum)
                        if repair is None or value.get('id') != repair[0]:
                            raise ValueError('Unverified diagnostic finding or reference')
                        if findings == repair[1]:
                            findings = repair[2]
                        elif summarizer and findings == summarizer(repair[1]):
                            findings = summarizer(repair[2])
                        else:
                            raise ValueError('Unverified diagnostic finding or reference')
                    result['findings'] = copy.deepcopy(findings)
                else:
                    result['findings'] = visit(findings)
            return result
        if isinstance(value, list):
            return [visit(child) for child in value]
        return relocate(value, source, destination)

    migrated = visit(data)
    if any(object_hash(row['findings']) != row['result_hash'] for row in migrated['diagnostics']):
        raise ValueError('Migrated diagnostic is not source-bound')
    return migrated, bindings
