from dataclasses import dataclass
from pathlib import Path

from .storage import digest, object_hash, read, save, verify_files


def contained_file(root, relative):
    root = Path(root).resolve()
    candidate = root / relative
    if candidate.is_symlink() or not candidate.resolve().is_relative_to(root):
        raise ValueError('Artifact reference escapes its bound root: ' + str(relative))
    return candidate


def verify_artifacts(root, hashes):
    for relative, expected in hashes.items():
        if digest(contained_file(root, relative)) != expected:
            raise ValueError('Frozen artifact changed: ' + relative)


def referenced_sources(spec, source_root, authorized_sources=None):
    references = {}
    owners = {}
    for policy, value in spec.items():
        if not isinstance(value, dict) or not isinstance(value.get('sources'), dict):
            continue
        for name, checksum in value['sources'].items():
            if Path(name).is_absolute() and not Path(name).resolve().is_relative_to(Path(source_root).resolve()):
                if (authorized_sources or {}).get(name) != checksum:
                    raise ValueError('External source is not in the frozen release: ' + name)
                path = name
            else:
                path = str(contained_file(source_root, name))
            if path in references and references[path] != checksum:
                raise ValueError('Contradictory frozen policy binding: ' + name)
            references[path] = checksum
            owners.setdefault(path, []).append(policy)
    return references, owners


@dataclass(frozen=True)
class RunContract:
    record: dict
    anchor: str

    @classmethod
    def from_legacy(cls, directory, source_root, *, expected_spec, expected_release, verify_memory):
        directory = Path(directory)
        if digest(directory / 'spec.json') != expected_spec or digest(directory / 'release.json') != expected_release:
            raise ValueError('Run changed after migration authorization')
        spec, state, release = (read(directory / name) for name in ('spec.json', 'state.json', 'release.json'))
        if object_hash(spec) != state['spec_hash']:
            raise ValueError('Frozen run specification changed')
        references, owners = referenced_sources(spec, source_root, release['files'])
        for path, checksum in references.items():
            if release['files'].get(path) != checksum:
                raise ValueError('Policy source missing from frozen release: ' + path)
        record = dict(version='resolved_run_contract_v1', directory=str(directory.resolve()),
            source_root=str(Path(source_root).resolve()), spec_sha256=expected_spec, release_sha256=expected_release,
            spec_hash=state['spec_hash'], inputs_sha256=digest(directory / 'inputs.json'),
            sources=release['files'], source_owners=owners, role_catalogs=release['role_catalogs'],
            memory_snapshot=state.get('memory_snapshot'), policies=spec)
        contract = cls(record, object_hash(record))
        contract.verify(verify_memory=verify_memory)
        return contract

    @classmethod
    def load(cls, path, expected_hash):
        record = read(path)
        if object_hash(record) != expected_hash:
            raise ValueError('Resolved contract does not match its release anchor')
        return cls(record, expected_hash)

    def save(self, path):
        if object_hash(self.record) != self.anchor:
            raise ValueError('Resolved contract mutated')
        save(path, self.record)

    def verify(self, *, verify_memory):
        if object_hash(self.record) != self.anchor:
            raise ValueError('Resolved contract mutated')
        directory = Path(self.record['directory'])
        for name, field in (('spec.json', 'spec_sha256'), ('release.json', 'release_sha256'),
                ('inputs.json', 'inputs_sha256')):
            if digest(directory / name) != self.record[field]:
                raise ValueError('Bound run file changed: ' + name)
        state = read(directory / 'state.json')
        if state['spec_hash'] != self.record['spec_hash'] or state.get('memory_snapshot') != self.record['memory_snapshot']:
            raise ValueError('State no longer matches its frozen contract')
        verify_files(self.record['sources'])
        inputs = read(directory / 'inputs.json')
        for side in ('A', 'B'):
            verify_artifacts(directory / ('input_' + side), inputs[side])
        for role, checksum in self.record['role_catalogs'].items():
            if digest(contained_file(directory / 'memory', role + '/catalog.json')) != checksum:
                raise ValueError('Frozen role catalog changed: ' + role)
        verify_memory(directory / 'memory', state.get('memory_snapshot'))
        return self.record['policies']
