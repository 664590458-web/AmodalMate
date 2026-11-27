import copy
from pathlib import Path

from common import ROLES, digest, object_hash, save
from knowledge.schema import reference
from memory_store import RoleMemory


OMIT = {'source', 'code_path', 'evidence', 'validation_session', 'program_relative',
    'case_ids', 'failures', 'failure_records', 'validation_receipts', 'original_record',
    'backfill', 'source_reference', 'evidence_reference'}


class PortableMemory(RoleMemory):
    def detail(self, identity, case_offset=0):
        if type(case_offset) is not int or case_offset < 0 or case_offset % 5:
            raise ValueError('Case offset must be a nonnegative multiple of five')
        entry = self.lookup(identity)
        result = {key: copy.deepcopy(value) for key, value in entry.items() if key not in OMIT}
        result.update(ref=reference(entry), content_hash=object_hash(entry),
            records_read=1, experience_records_read=1, case_records_read=0,
            total_cases=len(entry.get('case_ids', [])), next_case_offset=None,
            evidence_summary=dict(recorded_cases=len(entry.get('case_ids', [])),
                recorded_failures=len(entry.get('failures', [])),
                validation_level=entry.get('maturity'),
                limitation=entry.get('validation_limitation',
                    'Historical validation is scope-limited, not proof for the current case.')),
            old_case_workspace_required=False, reuse_requires_current_evidence=True)
        library = self.structured()
        if library and entry.get('program_relative'):
            program = library.path(entry['program_relative'])
            code = program.read_text()
            if object_hash(code) != entry['program_hash']:
                raise ValueError('Archived method implementation changed')
            geometry_example = self.role == 'mm' and entry.get('evidence', {}).get('geometry_reasoning') is True
            if entry.get('case_specific') and not geometry_example:
                result['code_withheld'] = 'Re-derive historical case constants from current evidence; do not replay them.'
            else:
                result['code'] = code[:16000]
                if geometry_example:
                    result['code_usage'] = 'Unverified geometric example; use only current visible A and independent checks.'
        elif entry.get('code_path'):
            result['code_withheld'] = 'No library-local program is available; historical workspace access is not required.'
        return result


def export_library(root, destination):
    root, destination = Path(root), Path(destination)
    result = dict(schema='portable_role_memory_v1', roles={}, old_case_workspace_required=False)
    for role in ROLES:
        memory = PortableMemory(root, role)
        library = memory.structured()
        if library:
            entries = [library.record(row['ref'], role) for row in library.index()['entries'].values()
                if row['owner'] == role]
        elif (root / role / 'catalog.json').exists():
            entries = memory.entries()
        else:
            entries = []
        methods = []
        for entry in entries:
            method = memory.detail(reference(entry))
            if library and entry.get('program_relative'):
                source = library.path(entry['program_relative'])
                code = source.read_text()
                if object_hash(code) != entry['program_hash']:
                    raise ValueError('Program checksum mismatch')
                target = destination / role / 'programs' / (digest(source) + '.py')
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_text() != code:
                    raise ValueError('Portable program changed')
                if not target.exists():
                    target.write_text(code)
                method['archived_program'] = str(target.relative_to(destination / role))
                method['archived_program_is_not_execution_authorization'] = True
            methods.append(method)
        save(destination / role / 'methods.json', dict(owner=role, methods=methods,
            case_workspace_required=False, cross_role_read_allowed=False))
        result['roles'][role] = len(methods)
    save(destination / 'manifest.json', result)
    return result
