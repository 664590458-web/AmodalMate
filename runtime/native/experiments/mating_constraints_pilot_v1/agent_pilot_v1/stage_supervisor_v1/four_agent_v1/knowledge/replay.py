import json
from pathlib import Path

from lookup import relevance

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'runs/ball_regression_v3/state.json'
    state = json.loads(source.read_text())
    queries = [row for row in state['retrievals'] if row['role'] == 'assembly' and
        any('undersized_socket_radius' == symptom or 'thin_backing_perforation' == symptom for symptom in row['symptoms'])]
    entries = json.loads((ROOT / 'memory/assembly/catalog.json').read_text())['methods']
    records = []
    for query in queries:
        results = []
        for entry in entries:
            if 'repair' not in entry.get('stages', []) or entry.get('attachment_type') not in (None, 'spherical_socket_ball'):
                continue
            if entry.get('operation') in ('bore', 'precision', 'scaled_precision', 'localize_missing', 'localize_existing'):
                continue
            score, reason = relevance(query['symptoms'], entry)
            if score:
                results.append(dict(id=entry['id'], score=score, explanation=reason, case_specific=entry.get('case_specific', False)))
        results.sort(key=lambda row: (-row['score'], row['id']))
        records.append(dict(symptoms=query['symptoms'], original_exact_tag_hits=query['methods'],
            structured_lexical_results=results, stage='repair'))
    report = dict(source_query_run=str(source.parent), mode='offline retrieval replay only; not live Astra reuse or a token-efficiency benchmark',
        problem='Free-form symptom tags did not match exact catalog labels, causing known lessons to be missed.',
        queries=records, no_API_calls=True, no_prediction_or_geometry_changes=True)
    (ROOT / 'reports/retrieval_replay.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
