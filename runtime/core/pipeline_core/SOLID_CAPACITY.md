# Explicit solid capacity profile

`solid_capacity_64m_v1` is an opt-in, source-hash-bound resource profile. Bind it together with
the current `solid_workload_guard_v1` and a frozen core release. Unbound runs retain their original
24,000,000 active-cell guard and worker limits; historical frozen source is not overwritten.

The default solid executor receives a 64,000,000 active-cell guard and a 128 GiB process-tree RSS
limit instead of 32 GiB. The current candidate profile also gives native solid inspection
(`stage=solid`, `phase=inspect`, `operation=default|reinspect`) 128 GiB. Default solid execution
and these inspections receive a bounded 3600-second allowance, still capped by the remaining run
time and any caller timeout. Diagnostics, authored execution and other stages retain their limits.
Model choices, voxel pitch, GPU UUID, GPU memory limits, recovery counters, and acceptance
rules are unchanged. GPU 1 remains shared with the existing MM resident; GPU 3 retains TRELLIS.
This profile neither starts additional residents nor creates dummy GPU allocations or an exclusive
device reservation.

Before launching an expanded worker, and again after measuring voxel workload before extraction,
expanded runs require at least 160 GiB of available host memory and 40 GiB of free disk. This is an
admission margin, not a proven peak-use bound or a resource reservation. The parent process monitors
RSS, its bounded timeout, and a 10 GiB free-disk floor throughout expanded execution and inspection.
An over-limit result still stops without
automatic replay or a geometric rejection. Passing a resource guard is not geometry acceptance.

The memory limit above is **host RAM**, not GPU VRAM. Enlarging the available GPU allocation does
not enlarge the CPU inspector's RSS allowance or move its geometry algorithms to CUDA. No dummy
allocation, model eviction or GPU exclusivity request is made by this profile.

Worker dispatch persists attempt metadata (including `inspection_source_attempt`) before any
executor or child reads `state.json`. A previously resource-failed retained-output inspection can
be offered again only when the new profile increases the limit that actually failed. The original
default-execution source, failed job, current dependencies, mesh, GLB and scale must still verify.
The original validation delegate is reused, without generating geometry, synthesizing a completion
receipt, resetting recovery counters or accepting unseen geometry. Exhausting the same new limit
does not make another identical retry eligible. The recovery module hash is part of the profile.

This candidate does not migrate or start the paused batch. Existing frozen releases keep their
previous behavior. Enabling it requires a new frozen core and an explicit compatible binding of
the updated capacity, handoff and other changed source-bound policies at an idle boundary.

For the earlier paused ten-case batch, `reports/solid_capacity_20261107/prepare.py` recorded a migration with
all case statuses, completed reviews, historical requests, frozen memory, and the pause marker
preserved. It does not clear engineering or API failures and does not launch a case. The generated
`paused_dispatch_configuration.json` is configuration only; further execution needs a new operator
authorization and inspection of the preserved stop reasons. In particular, 10900 remains a recorded
capacity failure until a separately authorized new solid attempt succeeds.
