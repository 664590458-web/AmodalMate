import numpy as np
import trimesh

from common import ROOT, digest, read, save
import construct


def main():
    root=ROOT/'checks/construct_integration'
    case=root/'case_synthetic'
    attempt=case/'attempts/attempt_00'
    (attempt/'work').mkdir(parents=True,exist_ok=False)
    mesh=trimesh.creation.box(extents=[10.,10.,2.])
    source=attempt/'work/repaired.npz'
    np.savez(source,vertices=mesh.vertices,faces=mesh.faces)
    candidate=dict(id='proposal_00',origin_mm=[0.,0.,0.],axis=[0.,0.,1.],support_radius_mm=2.,
                   wall_segment_mm=[-.96,.96],edit_segment_mm=[-1.04,1.04],source_to_mm=1.,
                   mesh_source=str(source),GT_used=False,B_used_for_location=False,local_support_verified=True,
                   support_fraction=1.,observation_error=0.,missing_bore_hypothesis=True)
    save(attempt/'validation.json',dict(status='local_support_passed_exploratory',candidate=candidate))
    save(case/'input_freeze.json',dict(source_files={str(source):digest(source)}))
    original=root/'synthetic_B_inputs'
    inputs=original/'cases/case_synthetic/inputs'
    inputs.mkdir(parents=True)
    shaft=trimesh.creation.cylinder(radius=.5,height=4.,sections=256)
    shaft.export(inputs/'B_full.ply')
    save(inputs/'B_fit.json',dict(origin_mm=[0.,0.,0.],axis=[0.,0.,1.],radius_mm=.5,
                                endpoints_mm=[[0.,0.,-2.],[0.,0.,2.]]))
    construct.OLD=original
    construct.main(attempt)
    result=read(attempt/'assembly/result.json')
    assert result['static_pass'], result
    assert 0 < result['evaluations_count'] <= 312
    assert result['B_unchanged']
    save(root/'check.json',dict(passed=True,synthetic_only=True,agent_generated_repair=False,
                              checks=['bounded_drill','unchanged_full_B_search','GLB_reload'],result=result))


if __name__=='__main__':
    main()
