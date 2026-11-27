import os
from pathlib import Path
import tempfile

from common import HERE, digest, read, save


def probe():
    from stability_runtime_bootstrap_v1 import cold_probe
    from PIL import Image
    from unattended_execution_v1 import process_identity
    from unattended_measurements_v1 import vector_angle_degrees
    checks = dict(geometry=cold_probe(), process_identity=bool(process_identity(os.getpid())),
        opposite_normals=abs(vector_angle_degrees([1., 0., 0.], [-1., 0., 0.]) - 180.) < 1e-10)
    (HERE / 'cache').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE / 'cache', prefix='unattended_probe_') as temporary:
        directory = Path(temporary)
        image = directory / 'probe.png'
        Image.new('RGB', (8, 8), (50, 100, 150)).save(image)
        save(directory / 'receipt.json', dict(image_sha256=digest(image)))
        with Image.open(image) as decoded:
            checks['image_decode_and_receipt'] = decoded.size == (8, 8) and digest(image) == read(directory / 'receipt.json')['image_sha256']
        program = ('import sys,json\nfrom shapely.geometry import Polygon\nfrom pathlib import Path\nsys.path.insert(0,"/input")\n'
            'from v1_measurements import vector_angle_degrees\n'
            'Path("/work/measurements.json").write_text(json.dumps({"angle":vector_angle_degrees([1,0,0],[-1,0,0]),'
            '"polygon_area":Polygon([(0,0),(2,0),(2,1),(0,1)]).area}))\n')
        inputs = directory / 'inputs'
        inputs.mkdir()
        import shutil
        shutil.copyfile(HERE / 'unattended_measurements_v1.py', inputs / 'v1_measurements.py')
        from acceptance_timeout_recovery_v1 import execute_once
        result = execute_once(program, inputs, directory / 'sandbox', seconds=20)
        checks['actual_acceptance_sandbox'] = result['status'] == 'executed' and read(directory / 'sandbox/work/measurements.json')['angle'] == 180.
        checks['sandbox_shapely'] = result['status'] == 'executed' and read(directory / 'sandbox/work/measurements.json')['polygon_area'] == 2.
    passed = all(value.get('passed', False) if isinstance(value, dict) else value for value in checks.values())
    return dict(passed=passed, checks=checks, GPU_used=False, model_requests=0,
        scope='CPU dependencies, actual isolated numeric program, image decode, atomic JSON and process identity')
