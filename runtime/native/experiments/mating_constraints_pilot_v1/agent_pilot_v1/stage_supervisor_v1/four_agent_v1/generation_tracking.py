from pathlib import Path
import shutil

from common import copy_tree, digest, manifest, read, safe, save, verify


def prepare_tracking(root, stage, accepted_mm=None):
    root = safe(root)
    target = root / 'outputs/roi_tracking_v1'
    old_manifest = target / 'manifest.json'
    previous = digest(old_manifest) if old_manifest.exists() else None
    source = None
    if stage == 'trellis':
        if accepted_mm is None:
            raise ValueError('TRELLIS requires accepted MM provenance')
        accepted_mm = Path(accepted_mm)
        expected = manifest(accepted_mm / 'outputs/mm')
        if not expected:
            raise ValueError('Accepted MM artifacts missing')
        verify(root / 'outputs/mm', expected)
        source = accepted_mm / 'outputs/roi_tracking_v1'
        if (source / 'manifest.json').exists():
            document = read(source / 'manifest.json')
            for relative, checksum in document['sources'].items():
                if not relative.startswith(('inputs/', 'outputs/mm/')):
                    raise ValueError('Accepted MM tracking contains downstream source: ' + relative)
                candidate = (root / relative).resolve()
                if not candidate.is_relative_to(root) or digest(candidate) != checksum:
                    raise ValueError('Accepted upstream tracking source changed: ' + relative)
        elif source.exists():
            raise ValueError('Partial accepted tracking directory')
    elif stage != 'mm':
        raise ValueError('Tracking preparation is generator-only')
    if target.is_symlink():
        raise ValueError('Tracking directory must not be a symlink')
    if target.exists():
        shutil.rmtree(target)
    if source is not None and source.exists():
        copy_tree(source, target)
    record = dict(stage=stage, previous_manifest_sha256=previous,
        restored_manifest_sha256=digest(old_manifest) if old_manifest.exists() else None,
        accepted_MM_root=None if accepted_mm is None else str(accepted_mm),
        scope='Current attempt tracking only; upstream images, frozen attempts and their tracking are unchanged',
        legacy_hash_checks_enabled=True, downstream_bindings_invalidated=True)
    if stage == 'trellis' and (accepted_mm / 'outputs/mm/geometry_prior/result.json').exists():
        prior = read(accepted_mm / 'outputs/mm/geometry_prior/result.json')
        record['upstream_image_processing'] = dict(prior=prior['prior'], selected=prior['selected'],
            current_image_sha256=digest(root / 'outputs/mm/A_completed.png'),
            original_MM_image_sha256=prior['source']['image_sha256'],
            native_image_role='Preserved historical MM generation, not the geometrically corrected image',
            hidden_shape_recovery_proven=False)
    save(root / 'generation_tracking_preparation.json', record)
    return record
