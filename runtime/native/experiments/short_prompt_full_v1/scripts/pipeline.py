"""Original solid repair step. The stage worker supplies ROOT and configure for this attempt."""
import hashlib
import json
import os


ROOT = None


def configure():
    raise RuntimeError("Run solid repair through the configured stage worker")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(data)
    return checksum.hexdigest()


def repair():
    configure()
    import numpy as np
    import trimesh
    import manifold3d
    from interfaces import topology

    source = ROOT / 'outputs/official_geometry_standard/G4/raw.npz'
    arrays = np.load(source)
    mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False)
    candidate = manifold3d.Manifold(manifold3d.Mesh64(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.uint64)))
    report = {'input_topology': topology(mesh), 'manifold_status': str(candidate.status())}
    save(ROOT / 'reports/repair_decision.json', report)
    if candidate.status() == manifold3d.Error.NoError and mesh.is_volume:
        output = ROOT / 'outputs/solid_repair_final'
        output.mkdir(exist_ok=False)
        converted = candidate.to_mesh64()
        mesh = trimesh.Trimesh(converted.vert_properties[:, :3], converted.tri_verts, process=False)
        assert mesh.is_volume and np.all(mesh.area_faces > 0)
        np.savez_compressed(output / 'raw.npz', vertices=mesh.vertices, faces=mesh.faces)
        scale = read(ROOT / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
        model = mesh.copy()
        model.apply_scale(scale * .001)
        model.export(ROOT / 'models/A_solid_repaired_final.glb')
        save(output / 'repair.json', {'method': 'direct canonical valid Manifold64 after official cleanup; no voxelization',
             'after': topology(mesh), 'fixed_scale_mm_per_model_unit': scale,
             'pitch_mm': 0., 'source_sha256': digest(source)})
        print('Direct manifold accepted; no voxel repair needed.', flush=True)
    else:
        import repair_solid_v2
        repair_solid_v2.main()
        os.environ['SOLID_VERSION'] = 'solid_repair_v2'
        import finalize_solid_repair
        finalize_solid_repair.main()
