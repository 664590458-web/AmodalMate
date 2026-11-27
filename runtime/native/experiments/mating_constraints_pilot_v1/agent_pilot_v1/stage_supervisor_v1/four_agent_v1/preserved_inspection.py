from common import OUTPUTS, STAGES, read, verify


def collision_source(backend, stage, previous):
    if stage != 'solid' or not previous or previous['status'] != 'rejected':
        return None
    root = backend.root(previous)
    failure_path = root / 'failure.json'
    if not failure_path.is_file():
        return None
    failure = read(failure_path)
    if failure.get('error_type') != 'RuntimeError' or failure.get('reason') != 'Final output already exists':
        return None
    dependencies = {key: backend.state.data['current'][key] for key in STAGES[:STAGES.index(stage)]}
    if previous['dependencies'] != dependencies:
        return None
    verify(root, previous['files'])
    for upstream, identity in dependencies.items():
        current = backend.state.latest(upstream)
        if not current or current['id'] != identity or current['status'] != 'accepted':
            return None
        verify(backend.root(current), current['files'])
        for name, checksum in current['files'].items():
            if name.startswith(tuple('outputs/' + folder + '/' for folder in OUTPUTS[upstream])):
                if previous['files'].get(name) != checksum:
                    return None
    for source in reversed(backend.state.data['attempts']):
        if source['id'] == previous['id'] or source['stage'] != stage:
            continue
        if source['status'] not in ('rejected', 'accepted') or source['dependencies'] != dependencies:
            continue
        source_root = backend.root(source)
        result_path = source_root / 'worker_result.json'
        if not result_path.is_file() or read(result_path).get('completed') is not True:
            continue
        verify(source_root, source['files'])
        prefixes = tuple('outputs/' + folder + '/' for folder in OUTPUTS[stage])
        outputs = {name: checksum for name, checksum in source['files'].items() if name.startswith(prefixes)}
        preserved = {name: checksum for name, checksum in previous['files'].items() if name.startswith(prefixes)}
        if 'outputs/solid_repair_final/raw.npz' not in outputs or outputs != preserved:
            continue
        if any(source['files'].get(name) != checksum for name, checksum in previous['files'].items()
               if name.startswith('inputs/') or (name.startswith('outputs/') and not name.startswith(prefixes))):
            continue
        return source
    return None
