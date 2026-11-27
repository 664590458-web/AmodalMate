import math
import os
from pathlib import Path

from common import digest, read

ALLOWED = {'mm': {'seed', 'steps', 'prompt'},
    'trellis': {'seed', 'sparse_steps', 'shape_steps', 'sparse_guidance', 'shape_guidance'},
    'repair': {'repair_operation'}}


def validate_parameters(stage, operation, parameters):
    if operation == 'calibration_proposal':
        if stage != 'scale' or not isinstance(parameters, dict) or set(parameters) != {'proposal'}:
            raise ValueError('calibration_proposal is scale-only and requires exactly parameters:{proposal:...}')
        from scale_calibration_v1 import validate
        validate(parameters['proposal'])
        return
    if operation == 'geometry_prior':
        if stage != 'mm' or parameters not in ({'prior': 'affine_capsule_ring_v1'}, {'prior': 'agent_geometry_v1'}):
            raise ValueError('geometry_prior requires MM and one registered prior; no dimensions, thresholds or candidate selection overrides')
        return
    allowed = {'reference'} if operation == 'known' else ALLOWED.get(stage, set())
    unsupported = sorted(set(parameters) - allowed)
    if unsupported:
        raise ValueError('Unsupported parameter keys: ' + ', '.join(unsupported) +
            '. Allowed flat keys: ' + ', '.join(sorted(allowed)) +
            '. sparse_overrides/shape_overrides are output receipt fields, not request keys.')
    for name, value in parameters.items():
        if name in ('seed', 'steps', 'sparse_steps', 'shape_steps'):
            if type(value) is not int or value < 1:
                raise ValueError(name + ' must be a positive integer; seed is fixed to 42')
        if name in ('sparse_guidance', 'shape_guidance'):
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(name + ' must be a finite nonnegative number')
        if name == 'prompt' and (not isinstance(value, str) or not value.strip()):
            raise ValueError('prompt must be a nonempty string')


def stage_parameters(stage):
    result = dict(request_shape='execute_stage parameters is a flat object',
        allowed_keys=sorted(ALLOWED.get(stage, set())),
        rework='A previous attempt requires cause, evidence_ids, change, expected_check; no seed-only rerolls',
        no_acceptance_thresholds_or_units_configurable=True)
    if stage == 'mm':
        result['optional_cpu_operation'] = dict(operation='geometry_prior',
            parameters=dict(prior='affine_capsule_ring_v1'),
            requires='Enabled run, reviewed source MM, visible geometric evidence in targeted rework plan',
            generation=False, automatic_acceptance=False)
        result.update(defaults=dict(seed=42, steps=28),
            required_for_new_generation=['prompt'],
            prompt_policy='MM chooses a brief prompt from observed A; no input-file fallback. Imports and reinspection keep historical prompts.',
            types=dict(seed='integer, fixed 42', steps='positive integer; initial run fixed 28', prompt='nonempty string; short preferred, no hard word limit'))
    if stage == 'trellis':
        config_path = Path(os.environ['AMODAL_MATE_TRELLIS_DIR']) / 'official_pipeline.json'
        configuration = read(config_path)['args']
        sparse = configuration['sparse_structure_sampler']['params']
        shape = configuration['shape_slat_sampler']['params']
        result.update(defaults=dict(seed=42, sparse_steps=sparse['steps'], shape_steps=shape['steps'],
                sparse_guidance=sparse['guidance_strength'], shape_guidance=shape['guidance_strength']),
            types=dict(seed='integer, fixed 42', sparse_steps='positive integer', shape_steps='positive integer',
                sparse_guidance='finite number >= 0', shape_guidance='finite number >= 0'),
            bounds_note='No finite upper cap in this controller; do not infer useful quality from validity. Resource and no-progress protections remain.',
            routing=dict(sparse_steps='sparse sampler steps', sparse_guidance='sparse sampler guidance_strength',
                shape_steps='both 512 and 1024 shape sampler steps', shape_guidance='both shape sampler guidance_strength'),
            parameter_receipts='sparse_overrides and shape_overrides in generation.json are output mappings, NOT accepted input parameter names',
            effective_defaults_source_sha256=digest(config_path),
            fixed_sampler_parameters=dict(sparse=sparse, shape=shape), cascade='512_to_1024')
    if stage == 'scale':
        from scale_calibration_v1 import OPERATION, proposal_schema
        result['optional_calibration'] = dict(operation=OPERATION,
            parameters=dict(proposal=proposal_schema()), automatic_acceptance=False,
            source_binding='Current calibration binding in the role context',
            coordinate_convention='bbox-centered native A, then proper R, uniform scale, camera XY in mm',
            downstream='Uniform scale only; observation pose is discarded')
    return result
