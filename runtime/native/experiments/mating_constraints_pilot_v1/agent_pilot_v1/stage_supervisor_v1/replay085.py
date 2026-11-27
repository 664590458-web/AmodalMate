import argparse
import shutil

from backend import Backend
from controller import initialize
from paths import OLD, ROOT, digest, manifest, save, verify


def main(name):
    source=OLD/'cases/case_085/outputs/mm'
    before=manifest(source)
    engine=initialize('case_085',name)
    backend=Backend(engine)
    attempt=engine.begin('mm','default',{})
    root=backend.prepare(attempt)
    shutil.copytree(source,root/'outputs/mm')
    backend.finish(attempt,True)
    inspection=engine.inspect('mm')
    result=engine.review('mm',inspection['inspection_token'],
        dict(body_consistency=True,target_intent=False),['blind_recess','target_intent'],
        'Offline expected-review replay, not a fresh Astra assessment: upper target has a gray apparent bottom; the explicit through-hole request is not visibly satisfied.')
    retrieval=engine.retrieve(result['issue']['id'])
    blocked=False
    try:
        engine.begin('trellis','default',{})
    except ValueError:
        blocked=True
    engine.authorize_resolution('mm',result['issue']['id'],'default')
    engine.plan_rework(result['issue']['id'],'default',None,
        dict(prompt='Gray mechanical part with an open circular through-hole in the upper central region; show the white background through the opening, not a gray bottom. Same shape and viewpoint.'),
        'The reviewed upper opening has an apparent gray bottom despite the original through-hole wording',
        ['evidence.actual_prompt','evidence.white_pixels_are_not_proof_of_a_through_hole'],
        'Clarify open-background appearance and absence of a bottom; keep B sizes out and visible pixels locked','target_intent')
    verify(source,before)
    report=dict(kind='offline_real_artifact_expected_review_replay',case='case_085',
        MM_numeric_pass=inspection['receipt']['hard_pass'],semantic_review_pass=result['passed'],
        trellis_blocked=blocked,memory_queried=True,retrieved_method_ids=[row['id'] for row in retrieval['methods']],
        allowed_next_action='One targeted MM prompt revision in a NEW version, then review; no seed-only reroll, no automatic endless retry',
        source_hashes_unchanged=True,source_files=len(before),API_calls=0,MM_generations=0,TRELLIS_generations=0,
        actual_prompt=(source/'prompt.txt').read_text(),source_image_sha256=digest(source/'A_completed.png'))
    save(engine.directory/'replay_result.json',report)
    print(engine.directory/'replay_result.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',required=True)
    main(parser.parse_args().run_name)
