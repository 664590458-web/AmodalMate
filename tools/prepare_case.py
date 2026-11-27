"""Prepare the 15918 example from j1.0.0. No model, network or API is needed."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'configs/example_case.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    # The experiment hashes this exact serialization, including the absence of a trailing newline.
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def verify_inputs(inputs, case):
    if inputs.is_symlink() or {p.name for p in inputs.iterdir()} != {'input_A', 'input_B'}:
        raise ValueError('Expected only input_A and input_B')
    for side, expected in case['input_sha256'].items():
        folder = inputs / f'input_{side}'
        if folder.is_symlink() or not folder.is_dir() or any(
            p.is_symlink() or not p.is_file() for p in folder.iterdir()
        ):
            raise ValueError(f'Unexpected input tree: {side}')
        actual = {p.name: digest(p) for p in folder.iterdir()}
        if actual != expected:
            names = actual.keys() | expected.keys()
            changed = sorted(name for name in names if actual.get(name) != expected.get(name))
            raise ValueError('Input differs from the research case: ' + ', '.join(changed))


def prepare(data, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    case = json.loads(EXAMPLE.read_text())
    for name, checksum in case['source_sha256'].items():
        if not (data / name).is_file() or digest(data / name) != checksum:
            raise ValueError('Missing or different j1.0.0 source: ' + name)
    os.environ.setdefault('NUMBA_CACHE_DIR', str(output.parent.resolve() / 'numba-cache'))
    import numpy as np
    import trimesh
    from PIL import Image
    from observation import GEOMETRY as geometry, camera, irregular_mask, precise_ply

    doc = json.loads((data / (case["id"] + ".json")).read_text())

    def mesh(side):
        verts, faces, _ = geometry.load_obj(data / (doc["body_" + side] + ".obj"))
        verts *= 10.0
        return trimesh.Trimesh(
            verts - (verts.min(0) + verts.max(0)) / 2, faces, process=False
        )

    moving, fixed = mesh("one"), mesh("two")
    view = camera(geometry, [moving])
    image, ids, _ = geometry.render(
        moving.vertices, moving.faces, view, color=(85, 155, 225)
    )
    mask, _ = irregular_mask(ids >= 0)
    observed = image.copy()
    observed[mask] = 165
    visible = image.copy()
    visible[mask] = 255
    y, x = np.where(mask)
    bounds = [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
    crop = [0, 0, 640, 640]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        a = stage / "input_A"
        b = stage / "input_B"
        a.mkdir(parents=True)
        b.mkdir()
        for name, img in [
            ("A_occluded", observed),
            ("A_visible_white", visible),
            ("A_visible_mask", ((ids >= 0) & ~mask).astype(np.uint8) * 255),
            ("occluder_mask", mask.astype(np.uint8) * 255),
        ]:
            Image.fromarray(img).save(a / (name + ".png"))
        (a / "prompt.txt").write_text(
            "Complete the occluded part of A using its visible structure.\n"
        )
        write_json(
            a / "camera.json",
            dict(span_mm=view["span_mm"], resolution=640, projection="orthographic"),
        )
        write_json(
            a / "observation.json",
            dict(
                sample_id=case["case_id"],
                fixed_crop_xyxy=crop,
                occluder_bbox_xyxy=bounds,
                GT_pose_exported=False,
                interface_intent="Complete the occluded portion; the MM agent chooses its own short prompt.",
                occluder_shape="single_irregular_foreground_silhouette",
                occluder_mask_is_authoritative=True,
            ),
        )
        write_json(a / "trellis_crop_override.json", dict(fixed_crop_xyxy=crop))
        precise_ply(fixed.vertices, fixed.faces, b / "B_full.ply")
        write_json(
            b / "B_reference.json",
            dict(
                units="mm",
                mutable=False,
                role="complete_mating_part",
                exact_source_geometry_known=True,
                GT_pose_given=False,
                contact_face_given=False,
            ),
        )
        verify_inputs(stage, case)
        stage.rename(output)
    print("Verified eight A and two B files.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Local j1.0.0/joint directory')
    parser.add_argument('--output', required=True, type=Path, help='New output directory')
    args = parser.parse_args()
    try:
        prepare(args.data, args.output)
    except (ValueError, OSError) as error:
        parser.exit(2, f'{error}\n')
