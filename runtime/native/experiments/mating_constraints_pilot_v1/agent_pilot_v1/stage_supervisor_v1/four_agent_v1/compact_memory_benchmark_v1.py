import argparse
import json
from pathlib import Path
import tempfile

from common import HERE, OWNERS, object_hash, read
from method_memory_store_v1 import MethodLibrary
from compact_memory_store_v1 import Library, atomic_json


class OldIndexReplay(MethodLibrary):
    def __init__(self, directory, index):
        self.directory = Path(directory)
        self.replay_index = index

    def index(self):
        return self.replay_index

    def revision(self):
        return object_hash(self.replay_index)


def replay(old_root, new_root, batch):
    source = MethodLibrary(old_root)
    target = Library(new_root)
    rows, queries = [], 0
    with tempfile.TemporaryDirectory(prefix='memory-replay-', dir=HERE / 'reports') as temporary:
        baseline = OldIndexReplay(temporary, source.index())
        for item in read(Path(batch) / 'queue.json')['cases']:
            directory = HERE / 'runs' / item['run_name']
            state, spec = read(directory / 'state.json'), read(directory / 'spec.json')
            for transaction in state['transactions']:
                if transaction.get('action') not in ('retrieve_methods', 'lookup_issue') or 'cached' not in transaction.get('result', {}):
                    continue
                queries += 1
                arguments, result = transaction['arguments'], transaction['result']
                routing = transaction['action'] == 'lookup_issue'
                owner = transaction['role']
                stages = [arguments.get('observed_stage')] if routing else [stage for stage, role in OWNERS.items() if role == owner]
                if not stages:
                    stages = [None]
                logged_stages = [set(row['stages']) for row in result['methods'] if row.get('stages')]
                if not routing and logged_stages:
                    supported = set.intersection(*logged_stages)
                    stages = [stage for stage in stages if stage in supported] or stages
                for stage in stages:
                    parameters = dict(owner=owner, stage=stage, symptoms=arguments['symptoms'],
                        attachment_type=spec['attachment_type'], evidence_hash=result['evidence_hash'],
                        offset=arguments.get('offset', 0), routing=routing, conceptual=arguments.get('conceptual', False))
                    old = baseline.query(**parameters)
                    new = target.query(**parameters)
                    repeated = target.query(**parameters)
                    if old['methods'] != new['methods'] or old['total_relevant'] != new['total_relevant'] or old['next_offset'] != new['next_offset']:
                        raise AssertionError('Retrieval changed: ' + str((item['run_name'], transaction['id'], stage)))
                    if new != repeated or repeated['cached'] or repeated['records_read']:
                        raise AssertionError('Repeated index query changed or read method bodies')
                    rows.append(dict(run=item['run_name'], transaction=transaction['id'], stage=stage,
                        ordering_identical=True, returned=[row.get('id', row.get('ref', {}).get('id')) for row in new['methods']],
                        method_records_read=new['records_read'], index_candidates_scored=new['index_candidates_scored'],
                        before_summary_characters=len(json.dumps(old['methods'], ensure_ascii=False)),
                        after_summary_characters=len(json.dumps(new['methods'], ensure_ascii=False))))
    if list(Path(new_root).rglob('cache')):
        raise AssertionError('Unexpected persistent query cache')
    return dict(logged_queries=queries, compared_contexts=len(rows), all_rankings_identical=True,
        repeated_queries_identical=True, method_body_reads=0, persistent_query_cache_files=0,
        stage_reconstruction='Use logged returned-stage intersections; replay all compatible stages when ambiguous.',
        corpus='Same current effective master before/after migration, not unavailable historical intermediate run libraries.',
        exclusions='No historical feedback is imported; current-evidence exclusion behavior is separately tested.',
        token_savings_measured=False, generated_samples=0, details=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--old', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.old, args.new, args.batch)
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'details'}, ensure_ascii=False, indent=2))
