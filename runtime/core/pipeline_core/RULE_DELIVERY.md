# Audited system-rule delivery

`rule_delivery_v1` is opt-in for a newly frozen `full_current_v1` run. It runs in
`execution_loop` after the complete snapshot and advertised tools are assembled,
immediately before transport. Unbound runs use their existing messages unchanged.

The compiler changes only the system string, never user evidence, image bytes or
order, method bodies, retrievals, tool schemas, validators, role permissions, models,
geometry thresholds or resource limits. It makes no model or agent-tool calls.

## Catalogue and precedence

`rule_catalog.py` binds exact native source-file hashes. Changes are limited to:

- Whole identical registered contracts: retain one complete, last occurrence.
- Audited obsolete prose: use the already-effective rule and retain a literal
  witness in the same request. Examples include the 4 MiB diagnostic output limit,
  soft diagnostic coordination, current-only method updates, original-first rigid
  assembly, and advisory MM fit scores without weakening body review.
- Audited semantic overlap: retain all unique obligations and the registered
  surviving passages. This is a reviewed coverage mapping, not an automatic proof
  of equivalent model behavior.
- Explicitly inactive frozen case/profile/feature branches. Unknown selectors
  retain the branch. This is not a new role/stage evidence-selection policy.
- Repeated API syntax only when its action is actually advertised and its nested
  fields/types are covered by the delivered schema. Generic `object` schemas do not
  justify dropping detailed plan/approval prose. Behavioral explanations remain.

There is no arbitrary sentence/list truncation, runtime summarizer or global
string deduplicator. Unknown extra system text is retained. A changed source,
missing mandatory rule block, missing replacement witness, malformed tool schema,
unsupported mode or failed audit reconstruction stops before a model request with
`paused_rule_delivery`; it never silently falls back to a shortened request.

## Audit and activation

Bind `rule_delivery.binding()` under `spec['rule_delivery_v1']` **before** normal
spec/release freezing. Preserve the existing model, memory and diagnostic delivery
bindings. Do not edit the spec or release of an existing run.

Each transformed request writes `rule_delivery/<hash>.json` in its own run. The
audit contains original/replacement spans, coverage witnesses, frozen-branch
selectors, advertised-schema hashes, unchanged-evidence hash, and text sizes.
Reversing those registered edits reconstructs the original system text; this does
not establish semantic equivalence or actual token savings. Audits are not sent
to the model and require no extra detail-reading calls.

Use the independent candidate and offline results described in
`reports/rule_delivery_20261105/README.md`. No experiment is started by this change.
