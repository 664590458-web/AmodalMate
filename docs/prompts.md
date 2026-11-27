# Agents and prompts

The four roles share a controller, not a single prompt. [Original role instructions](../runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1/workflow_context_v1.py) define each role; [context construction](../runtime/core/pipeline_core/context.py) and [rule delivery](../runtime/core/pipeline_core/rule_delivery.py) select the evidence, rules and tools for the current decision.

| Role | Responsibility |
| --- | --- |
| MM | Chooses its own short completion prompt from observed A and the mask; reviews the generated image and preserves pixels outside the mask. See the [MM prompt builder](../runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1/mm_prompting.py). The example's prompt.txt is task intent, not a transcript. |
| TRELLIS | Compares mesh views with the accepted image, reviews cleanup and scale, and prepares the shape-preserving solid. |
| Assembly | Uses the handed-off A and immutable B to identify candidate relations, request necessary local repairs and evaluate a placement. |
| Global | Reviews handoffs, routes feedback and independently assesses the final assembly. It does not supply a ground-truth pose. |

See also: [stage ownership](../runtime/core/pipeline_core/schema.py), [tool actions](../runtime/core/pipeline_core/actions.py) and [final review instructions](../runtime/core/pipeline_core/assembly_display.py).
