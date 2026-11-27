from pathlib import Path

from .layout import CHECKOUT
from .storage import digest, read, verify_files


ASSETS = CHECKOUT / 'work/dependencies/matplotlib-3.10.9-diagnostic-v1'
IMPORTS = ('matplotlib', 'mpl_toolkits', 'pylab', 'contourpy', 'cycler', 'fontTools',
    'kiwisolver', 'pyparsing', 'dateutil', 'six')
COMPONENTS = ('matplotlib', 'mpl_toolkits', 'pylab.py', 'contourpy', 'cycler', 'fontTools',
    'kiwisolver', 'pyparsing', 'dateutil', 'six.py')
PROBE = '''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
figure, axis = plt.subplots()
axis.plot([0., 1., 2.], [1., 0., 1.], label='retained ray depths')
axis.set_xlabel('sample')
axis.legend()
figure.savefig('/work/plot.png')
plt.close(figure)
with Image.open('/work/plot.png') as image:
    assert image.format == 'PNG' and min(image.size) > 0
'''


def binding():
    return dict(implementation_sha256=digest(Path(__file__)),
        manifest_sha256=digest(ASSETS / 'manifest.json'))


def verify_assets():
    if ASSETS.is_symlink() or ASSETS.resolve() != ASSETS:
        raise ValueError('Plotting dependency root must not be redirected')
    manifest = read(ASSETS / 'manifest.json')
    files = manifest['files']
    for name in files:
        path = ASSETS / name
        if (Path(name).is_absolute() or '..' in Path(name).parts or not Path(name).parts
                or Path(name).parts[0] not in COMPONENTS or path.is_symlink()
                or not path.resolve().is_relative_to(ASSETS)):
            raise ValueError('Plotting dependency leaves its pinned package')
    paths = list(ASSETS.rglob('*'))
    if (any(path.is_symlink() for path in paths)
            or {str(path.relative_to(ASSETS)) for path in paths if path.is_file()} != set(files) | {'manifest.json'}
            or any(not (ASSETS / name).exists() for name in COMPONENTS)):
        raise ValueError('Plotting dependency file set changed')
    verify_files({str(ASSETS / name): checksum for name, checksum in files.items()})


def mounts(command):
    if any('/numeric/' + name in command for name in COMPONENTS):
        raise ValueError('Plotting dependency mount conflicts with the original sandbox')
    result = []
    for name in COMPONENTS:
        result.extend(['--ro-bind', str(ASSETS / name), '/numeric/' + name])
    return result + ['--setenv', 'MPLBACKEND', 'Agg', '--setenv', 'MPLCONFIGDIR', '/work']
