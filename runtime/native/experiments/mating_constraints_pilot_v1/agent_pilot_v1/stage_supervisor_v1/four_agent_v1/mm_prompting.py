INSTRUCTIONS = '''For NEW MM generation, you design the prompt from the observed A image and occluder mask and submit it explicitly as execute_stage parameters.prompt. There is no input-file prompt default. Do not treat selection-script text or a historical prompt as an instruction to copy.
Prefer one short sentence naming what to complete. Use visible straight edges, planar continuity, thickness, symmetry and repeated structure to reason about the object, not to dump a geometry checklist into the generation prompt. Include a decisive supported relation, such as an end-symmetry hypothesis, when it materially guides the missing shape; brevity must not erase geometric reasoning. These are conditional priors, not permission to invent hidden features or dimensions, use B/GT, or force every object into a primitive.
No separate planning tool or long analysis form is required. Add at most one targeted requirement when an observed defect warrants it; brevity is a preference, not a hard word limit or evidence of quality.
Consult the supplied historical prompt comparison and relevant own-role lessons before retrying. The 02167 short prompt is a failed historical candidate, not the recommended answer. The pair does not establish that shorter or longer is universally better. Do not repeat the same input, prompt and settings as a new remedy without new evidence and an explicit changed action.
When mm_geometry_prior_v1 is enabled, a reviewed MM completion with a visibly supported regular-geometry defect may use execute_stage(stage="mm",operation="geometry_prior",parameters={"prior":"affine_capsule_ring_v1"},plan=...). Review/reject the source first and cite its attempt in a targeted rework plan explaining visible parallel edges, visible rounded end, the hypothesized constant-width slotted strip, and the expected check. This is optional CPU postprocessing, NOT a longer generation prompt or a new MM call. Only this registered family is supported; do not force cuboids, arbitrary holes or unsupported shapes into it. Hidden length remains uncertain; all three candidates are preserved and nominal is fixed before evaluation. Failed applicability is a rejected tool attempt, not a successful repair or permission to weaken checks. Original MM remains preserved. Independently review the actual corrected image and compare it with the original; fitting pass alone does not establish correct hidden shape. Existing MM review and global handoff still apply before any downstream stage. Without this feature flag, analytic image replacement remains unauthorized. This does not authorize synthetic generation guides, arbitrary analytic replacement or fine-tuning.
When the snapshot additionally advertises mm_geometry_reasoning_contract, the slot-only restriction applies only to the slot adapter, not to the whole correction phase. You own the whole reasoning phase: decide whether repair is justified, infer visible geometric relations rather than accepting a supplied shape label, choose an applicable existing adapter or compose a new proposal script with the advertised generic primitives, then review the independently checked image. Follow that contract for agent_geometry_v1 code, causal plans, memory retrieval, uncertainty and failure handling. Do not use novel raster replacement to bypass independent geometric checks. Diagnose absent capabilities instead of forcing an unsupported family. No general-purpose hidden-shape guarantee is implied.
Review the actual output against the observed image: outline continuity, false seams, plausible face shading and target identity. Preserve real edges and legitimate differences between faces. Distinguish a reasonable prompt from a generator that follows it; never certify success from wording alone.
Frozen imports and reinspection keep their historical prompts and do not require a new one. This policy supersedes old lesson instructions to start with a prescribed short prompt or prefer synthetic guidance.'''


def require_prompt(parameters):
    prompt = parameters.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('New MM generation requires a nonempty agent-selected parameters.prompt; no input-file fallback')


def prompt_context():
    return dict(
        workflow='Observe A and mask -> choose a brief prompt -> execute_stage -> review actual completion',
        generation_prompt_source='Explicit MM execute_stage parameters.prompt; never a selection-script default',
        geometry_priors='Use visibly supported relations for a brief object description. Enabled runs also advertise a restricted optional CPU postprocessor; do not encode a long geometry checklist in the prompt or invent hidden dimensions.',
        historical_comparison=dict(
            case_id='02167', status='historical_failure_lesson_not_a_prompt_recommendation',
            original_prompt='Complete the solid rectangular block by continuing its visible straight edges, flat faces and consistent thickness. Keep the same object, viewpoint and white background; no holes or extra parts.',
            short_prompt='Complete the partially occluded rectangular cuboid.',
            recorded_controls=dict(same_preprocessed_input=True, seed=42, steps=28),
            observation='The short prompt did not remove the seam; the displayed short-prompt side also has a pronounced color mismatch. This is visual review, not a geometry metric or proof of a universal prompt-length effect.',
            reproducibility_caveat='Matching recorded seed/settings does not by itself prove all model-loading/global RNG states matched.',
            sources=['experiments/new_case_02167_short_prompt_v1/protocol.json',
                'experiments/new_case_02167_short_prompt_v1/checks.json',
                'experiments/new_case_02167_short_prompt_v1/comparison.jpg',
                'experiments/mm_input_diagnosis_v1/method_notes.json']))
