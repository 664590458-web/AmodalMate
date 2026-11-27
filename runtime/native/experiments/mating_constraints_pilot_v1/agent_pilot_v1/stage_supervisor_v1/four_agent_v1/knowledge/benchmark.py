import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import ROLES, read, save
from knowledge.store import Library, initialize
from memory_store import RoleMemory


def all_results(memory, stage, symptoms, attachment, evidence):
    rows, offset, pages = [], 0, 0
    while True:
        result = memory.query(stage, symptoms, attachment, evidence, offset)
        rows += result['methods']
        pages += 1
        if result['next_offset'] is None:
            return rows, pages
        offset = result['next_offset']


def main():
    queries = []
    for name in ('ball_regression_v3', 'corner_case_v8'):
        run = ROOT / 'runs' / name
        state, spec = read(run / 'state.json'), read(run / 'spec.json')
        for row in state['retrievals']:
            if row.get('symptoms') and row.get('role') == 'assembly':
                queries.append(dict(run=name, symptoms=row['symptoms'], attachment=spec['attachment_type'],
                    stage='repair', stage_note='Explicit repair-stage replay, not reconstruction of the historical scheduler'))
    queries.extend([
        dict(run='fixture', symptoms=['internal_shell'], attachment='orthogonal_corner_frame_plate', owner='trellis', stage='cleanup', expected='shell_selection_v1'),
        dict(run='fixture', symptoms=['float32_intrusion'], attachment='round_bore_shaft', owner='assembly', stage='repair', expected='precision_export_v1'),
        dict(run='fixture', symptoms=['unknown_unclassified_xyz'], attachment='round_bore_shaft', owner='assembly', stage='repair'),
    ])
    results = []
    with tempfile.TemporaryDirectory(prefix='memory_replay_', dir=ROOT) as directory:
        base = Path(directory)
        for name in ('legacy', 'indexed'):
            for role in ROLES:
                shutil.copytree(ROOT / 'memory' / role, base / name / role,
                    ignore=shutil.ignore_patterns('queries', 'retrieval_usage.json'))
        initialize(base / 'indexed')
        for number, query in enumerate(queries):
            owner = query.get('owner', 'assembly')
            old = RoleMemory(base / 'legacy', owner)
            new = RoleMemory(base / 'indexed', owner)
            args = (query['stage'], query['symptoms'], query['attachment'], 'replay_' + str(number))
            previous, pages = all_results(old, *args)
            current, _ = all_results(new, *args)
            previous_ids, current_ids = {row['id'] for row in previous}, {row['id'] for row in current}
            lost = previous_ids - current_ids
            if lost:
                raise AssertionError('Lost legacy relevant matches: ' + str(lost))
            first = new.query(*args)
            cached = new.query(*args)
            if query.get('expected') and query['expected'] not in [row['id'] for row in first['methods']]:
                raise AssertionError('Known lesson missing from first page')
            results.append(dict(query=query, previous_ids=sorted(previous_ids), current_ids=sorted(current_ids),
                lost_legacy_matches=sorted(lost), legacy_records_scanned_on_cold_pages=len(old.entries()) * pages,
                indexed_experience_records_read_during_query=first['records_read'], repeated_query_cached=cached['cached'],
                legacy_first_page_characters=len(json.dumps(previous[:5], ensure_ascii=False)),
                indexed_first_page_characters=len(json.dumps(first['methods'], ensure_ascii=False))))
        library = Library(base / 'indexed')
        route = library.query('global', 'assembly', ['internal_shell'], 'orthogonal_corner_frame_plate', 'cross_stage', routing=True)
        ref = next(row['ref'] for row in route['methods'] if row['ref']['id'] == 'shell_selection_v1')
        direct = RoleMemory(base / 'indexed', 'trellis').detail(ref)
        handoff = dict(candidate=ref, global_confirmation_required=True, target_full_library_searches=0,
            target_experience_records_read=direct['experience_records_read'], target_case_records_read=len(direct['case_evidence']))
    report = dict(mode='Offline retrieval replay and synthetic handoff, not a live agent/token benchmark',
        queries=results, direct_handoff=handoff, all_legacy_relevant_matches_retained=True,
        all_repeated_queries_cached=all(row['repeated_query_cached'] for row in results),
        legacy_records_scanned=sum(row['legacy_records_scanned_on_cold_pages'] for row in results),
        indexed_query_records_read=sum(row['indexed_experience_records_read_during_query'] for row in results),
        Astra_calls=0, GPU_calls=0, initialization_full_scan_excluded=True,
        limitation='Index files and one-time compilation still read data. Summary lengths include added references and may increase; no token or total runtime saving is claimed.')
    save(ROOT / 'reports/memory_structure_v1/retrieval_replay.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'queries'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
