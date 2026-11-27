import gc
import argparse

import numpy as np

from common import CASES, OLD, ROOT, digest, geometry, guard, read, save


def diagnostic(case):
    root=ROOT/'cases'/case
    attempt=root/'attempts/attempt_01'
    if case == 'case_034':
        report=read(attempt/'work/local_ray_diagnostic.json')
        reference={name:value['hits_mm'] for name,value in report['stages'].items()}
    else:
        report=read(attempt/'work/local_interval_audit.json')
        reference=report['rays_mm']
    evidence=read(root/'input/evidence.json')
    proposal=next(row for row in evidence['proposals'] if row['id']==report['proposal_id'])
    axis=np.asarray(proposal['axis']); origin=np.asarray(proposal['origin_mm'])
    horizontal=np.cross(axis,[1.,0.,0.] if case=='case_034' else [0.,0.,1.])
    horizontal/=np.linalg.norm(horizontal)
    vertical=np.cross(axis,horizontal)
    frame=np.column_stack([horizontal,vertical,axis])
    method=geometry()
    results={}
    for stage in ('decoded','native','standard','solid'):
        mesh=method.load_mesh(root/'input'/(stage+'.npz'),evidence['source_to_mm'])
        projected=((mesh.vertices-origin)@frame)[mesh.faces,:2]
        lower,upper=projected.min(1),projected.max(1)
        del projected
        counts=[]; mismatches=[]; all_hits=[]
        for index,offset in enumerate(report['offsets_mm']):
            offset=np.asarray(offset)
            selected=((offset>=lower-1e-7)&(offset<=upper+1e-7)).all(1)
            hits=method.ray_hits(mesh.vertices,mesh.faces[selected],origin+frame[:,:2]@offset,axis)
            if case=='case_085':
                low,high=proposal['allowed_segment_mm']
                hits=hits[(hits>=low)&(hits<=high)]
            expected=np.asarray(reference[stage][index])
            match=len(hits)==len(expected) and np.allclose(hits,expected,rtol=0,atol=1e-5)
            if not match:
                mismatches.append(dict(ray=index,agent_hits_mm=expected.tolist(),trusted_hits_mm=hits.tolist()))
            counts.append(len(hits));all_hits.append(hits.tolist())
        results[stage]=dict(rays=len(counts),count_histogram={str(value):counts.count(value) for value in sorted(set(counts))},
                           identical_rays=len(counts)-len(mismatches),mismatches=mismatches,hits_mm=all_hits)
        print(case,stage,results[stage]['identical_rays'],'/65',flush=True)
        del mesh,lower,upper
        gc.collect()
    output=dict(case_id=case,proposal_id=report['proposal_id'],stages=results,GT_used=False,B_used=False,
                independent_checker='unchanged repair_bore.ray_hits; tolerance1e-5mm',
                diagnostic_only=True,geometric_repair_validated=False)
    if case=='case_085':
        eligible=[]; unresolved=[]
        for index,hits in enumerate(results['solid']['hits_mm']):
            if len(hits)<=2:
                continue
            early=[results[stage]['hits_mm'][index] for stage in ('decoded','native','standard')]
            gaps=[hits[position+1]-hits[position] for position in range(1,len(hits)-1,2)]
            (eligible if all(len(row)==2 for row in early) and gaps and max(gaps)<=2*evidence['pitch_mm'] else unresolved).append(index)
        output.update(thin_gap_eligible_rays=eligible,unresolved_rays=unresolved,
                      eligibility_is_diagnostic_not_edit_authorization=True)
    save(ROOT/'checks'/(case+'_independent_diagnostic.json'),output)


def hashes():
    manifests={}
    for case in ('case_034','case_077','case_085'):
        root=OLD/'cases'/case
        manifests.update({str(root/name):checksum for name,checksum in read(root/'frozen_prediction.json')['files'].items()})
    for release in ('agent_release.json','generation_release.json','all_predictions_frozen.json'):
        manifests.update(read(OLD/release)['files'])
    for case in CASES:
        freeze=read(ROOT/'cases'/case/'input_freeze.json')
        manifests.update(freeze['source_files']);manifests.update(freeze['files'])
    mismatches=[name for name,expected in manifests.items() if digest(name)!=expected]
    save(ROOT/'checks/hash_audit.json',dict(checked=len(manifests),mismatches=mismatches,all_unchanged=not mismatches))
    print('HASH_AUDIT',len(manifests),'mismatches',len(mismatches),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--hashes-only',action='store_true')
    arguments=parser.parse_args()
    guard(arguments.hashes_only)
    if arguments.hashes_only:
        hashes()
    else:
        for case in CASES:
            diagnostic(case)
