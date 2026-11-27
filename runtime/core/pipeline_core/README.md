# Four-role controller

The bound entry point is `pipeline_core.entrypoint`. `runtime.py` starts the case controller; `execution_loop.py` and `action_dispatch.py` select and execute the current role's action. The MM, TRELLIS, assembly and global roles receive their evidence through `context.py` and `context_sections.py`. `worker_jobs.py` routes geometry work to the stage workers; final placement review is defined in `assembly_display.py`.

See the [installation instructions](../../../README.md#installation) for deployment prerequisites and the [prompt guide](../../../docs/prompts.md) for the native role definitions. An archived batch plan, qualification report or dispatch authorization from a different checkout is not an executable example.
