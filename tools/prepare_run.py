"""Build one paused 15918 workspace from raw data, without API calls or GPU reservations."""
import argparse
import importlib
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

from run_single_case import ROOT, NATIVE, bootstrap_native, case_for
from prepare_case import EXAMPLE, prepare, verify_inputs
from prepare_memory import prepare as prepare_memory
from prepare_numeric_assets import prepare as prepare_assets
from pipeline_core import evaluation_memory, example_release
from pipeline_core.storage import digest, object_hash, read, save, verify_files, lock

POLICIES = """agent_quality angular_delivery assembly_display candidate_selection cleanup_visual diagnostic_delivery
 diagnostic_evidence_delivery engineering evidence_handoff interface_delivery numeric_policy numeric_sandbox pre_solid_guidance
 readonly_policy recovery_choice recovery_dispatch rule_delivery scale_scope solid_authored solid_capacity solid_preparation
 solid_use solid_workload staged_repair technical_continuation technical_revision trellis_use""".split()


def source_gate(data, sample, preview):
    """Selection only: check the original and exported B at the annotated transform. Never export that transform."""
    import numpy as np
    import trimesh
    import manifold3d
    from observation import GEOMETRY as g

    doc = read(data / (sample["id"] + ".json"))
    meshes = []
    centers = []
    for side in ("one", "two"):
        v, f, _ = g.load_obj(data / (doc["body_" + side] + ".obj"))
        v *= 10
        center = (v.min(0) + v.max(0)) / 2
        centers.append(center)
        meshes.append(trimesh.Trimesh(v - center, f, process=False))
    joint = doc["joints"][0]
    r1, o1 = g.transform(joint["geometry_or_origin_one"]["transform"])
    r2, o2 = g.transform(joint["geometry_or_origin_two"]["transform"])
    placed = meshes[0].copy()
    placed.vertices = placed.vertices @ (r2.T @ r1).T + (
        (centers[0] / 10 @ r1.T + o1 - o2) @ r2 * 10 - centers[1]
    )
    exported = trimesh.load(preview / "input_B/B_full.ply", force="mesh", process=False)
    if not np.array_equal(exported.vertices, meshes[1].vertices) or not np.array_equal(
        exported.faces, meshes[1].faces
    ):
        raise ValueError("B export changed")

    def solid(mesh):
        obj = manifold3d.Manifold(
            manifold3d.Mesh64(
                np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.uint64)
            )
        )
        if not mesh.is_volume or obj.status() != manifold3d.Error.NoError:
            raise ValueError("Source is not a closed solid")
        return obj

    a = solid(placed)
    volumes = [abs(float((a ^ solid(b)).volume())) for b in (meshes[1], exported)]
    if not all(0 <= v <= 1e-6 for v in volumes):
        raise ValueError("Source overlap exceeds original admission threshold")
    return dict(source_overlap_mm3=volumes[0], exported_overlap_mm3=volumes[1])


def build(args):
    os.umask(0o077)
    name = args.name
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*", name):
        raise ValueError("Use a new case name ending in _v1 (or a higher version)")
    mm = os.environ.get("AMODAL_MATE_MM_DEVICE", "")
    trellis = os.environ.get("AMODAL_MATE_TRELLIS_DEVICE", "")
    if not (re.fullmatch(r"0|[1-9][0-9]*", mm) and re.fullmatch(r"0|[1-9][0-9]*", trellis)):
        raise ValueError("Set MM and TRELLIS to NVIDIA device indices (they may be the same)")
    data = args.data.resolve(strict=True)
    sample = read(EXAMPLE)
    defaults = read(ROOT / "configs/example_defaults.json")
    if sample["id"] not in read(data / "train_test.json")["train"]:
        raise ValueError("Example is not in the official train split")
    run = NATIVE / "runs" / name
    batch = NATIVE / "batches" / name
    preview = NATIVE / "selection" / (name + "_preview")
    work = ROOT / "work/cases" / name
    for p in (run, batch, preview, work):
        if p.exists() or p.resolve() != p:
            raise FileExistsError("Refusing to replace or follow " + str(p))
    example_release.source_contract()
    bootstrap_native()
    prepare_assets(args.rtree_wheel)
    import compact_memory_runtime_v1 as memory, workflow_runtime_v1 as workflow, workflow_policy_v1 as policy, unattended_policy_v1 as unattended, fresh_evidence_runtime_v1 as fresh, key_delivery_v1 as delivery, active_time_v1 as clock
    from pipeline_core import (
        operator_policy,
        request_audit,
        numeric_sandbox,
        numeric_plotting,
    )
    from pipeline_core.contracts import RunContract
    from resource_budget import validate
    from run import initialize_approved

    limits = validate(defaults["resource_limits"])
    execution = unattended.settings(defaults["execution"])
    settings = policy.settings(defaults["workflow_scheduling"])
    numeric_sandbox.verify_assets({numeric_sandbox.POLICY: numeric_sandbox.binding()})
    numeric_plotting.verify_assets()
    work.mkdir(parents=True)
    prepare(data, preview)
    verify_inputs(preview, sample)
    audit = source_gate(data, sample, preview)
    prepare_memory(work / "start", args.initial_library, starter=args.starter)
    mem = read(work / "start/memory_policy.json")
    seed = mem[evaluation_memory.POLICY]
    evaluation_memory.verify_source(mem)
    proposal = dict(
        source_joint=sample["id"],
        proposed_case_id=sample["case_id"],
        attachment_type=sample["attachment_type"],
        A_source_side="one",
        source_precision_audit_required=False,
        analytic_source_gate_pass=True,
        source_audit=audit,
        prediction_input_hashes=sample["input_sha256"],
    )
    save(preview / "proposal.json", proposal)
    statement = "Local operator prepared one 15918 training case at the recorded limits; dispatch requires --send."
    row = dict(
        id="15918",
        source_joint=sample["id"],
        type=sample["attachment_type"],
        run_name=name,
        preview=str(preview),
        source_split="train",
        proposal_sha256=digest(preview / "proposal.json"),
    )
    scripts = {
        str(p): digest(p)
        for folder in (NATIVE, NATIVE / "ops")
        for p in folder.glob("*.py")
        if not p.name.startswith("test_")
    }
    plan = dict(
        version=unattended.POLICY,
        workflow="four_agent_v1",
        cases=[row],
        user_statement=statement,
        resource_limits=limits,
        execution=execution,
        scripts=scripts,
        policy=workflow.batch_binding(execution),
        sequential=True,
        keep_resident_after_batch=False,
        same_quality_parameters=True,
    )
    plan[policy.POLICY] = policy.binding(settings)
    plan[fresh.POLICY] = fresh.binding()
    save(batch / "plan.json", plan)
    ph = digest(batch / "plan.json")
    save(
        batch / "queue.json",
        dict(
            status="prepared",
            current=None,
            plan_sha256=ph,
            cases=[dict(run_name=name, status="pending", launches=0, resumes=0)],
        ),
    )
    save(batch / "queue_pause.json", dict(paused=True, source="new_reader_case"))
    workflow.verify_batch(batch)
    save(
        preview / "user_approval.json",
        dict(
            approved=True,
            user_statement=statement,
            proposal_sha256=row["proposal_sha256"],
            batch_plan_sha256=ph,
            user_viewed_exact_preview=False,
            resource_limits=limits,
        ),
    )

    def copy_seed(source, destination, *a, **kw):
        if Path(destination) != run / "memory" or a or kw:
            raise ValueError("Unexpected snapshot destination")
        return evaluation_memory.copy_initial_snapshot(seed, destination)

    with patch.object(
        memory, "MASTER", Path(seed["snapshot_root"]) / "base"
    ), patch.object(memory.storage, "snapshot_from", copy_seed), workflow.runtime_scope(
        settings
    ):
        workflow.initialize(
            initialize_approved,
            preview,
            trellis,
            name,
            resource_limits=limits,
            unattended_settings=execution,
        )
    spec = read(run / "spec.json")
    state = read(run / "state.json")
    release = read(run / "release.json")
    if state["transactions"] or state["attempts"] or spec["resource_limits"] != limits:
        raise ValueError("Initializer produced a used run")
    for mod in POLICIES:
        m = importlib.import_module("pipeline_core." + mod)
        spec[m.POLICY] = m.binding()
    spec.update(mem)
    spec.update(stage_observability_v1=True)
    spec[delivery.POLICY] = delivery.policy_binding(keep_debug=True)
    spec[operator_policy.POLICY] = operator_policy.binding(batch)
    spec[request_audit.POLICY] = request_audit.binding(
        ROOT / "work/reports" / name / "wire"
    )
    release["files"].update(
        {str(p): digest(p) for p in (ROOT / "runtime/core/pipeline_core").glob("*.py")}
    )
    solid = ROOT / "runtime/native/experiments/short_prompt_full_v1/scripts/pipeline.py"
    release["files"][str(solid)] = digest(solid)
    verify_files(release["files"])
    state["spec_hash"] = object_hash(spec)
    save(run / "release.json", release)
    save(run / "spec.json", spec)
    save(run / "state.json", state)
    if clock.path(run).exists():
        counter = read(clock.path(run))
        if counter["active"] or counter["sessions"] or counter["elapsed_seconds"]:
            raise ValueError("Cannot replace a used clock")
        save(clock.path(run), dict(counter, binding=clock.identity(run)))
    RunContract.from_legacy(
        run,
        NATIVE,
        expected_spec=digest(run / "spec.json"),
        expected_release=digest(run / "release.json"),
        verify_memory=memory.verify_snapshot,
    )
    guard = {
        str(preview / ("input_" + side) / n): h
        for side, files in sample["input_sha256"].items()
        for n, h in files.items()
    }
    guard[str(preview / "proposal.json")] = row["proposal_sha256"]
    guard[seed["manifest"]] = seed["manifest_sha256"]
    verify_files(guard)
    save(batch / "input_preflight.json", dict(passed=True, plan_sha256=ph, files=guard))
    case_for(batch)
    snap = example_release.stage(run, batch)
    save(batch / "reader_snapshot.json", dict(snapshot=snap.name))
    save(
        work / "task.json",
        dict(
            batch=str(batch),
            run=str(run),
            snapshot=snap.name,
            devices=dict(mm=mm, trellis=trellis),
            requests=0,
        ),
    )
    print("Prepared, paused, zero API calls. Batch:", batch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--name", default="example_15918_v1")
    p.add_argument("--rtree-wheel", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--starter", action="store_true")
    group.add_argument("--initial-library", type=Path)
    a = p.parse_args()
    try:
        with lock(ROOT / "work/prepare_run.lock"):
            build(a)
    except (ValueError, OSError, ImportError) as exc:
        p.exit(2, str(exc) + "\n")
