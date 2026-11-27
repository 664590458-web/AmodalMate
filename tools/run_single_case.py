"""Bind and launch one initialized training case. No historical batch or fallback release."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ["AMODAL_MATE_ROOT"] = str(ROOT)
sys.path.insert(0, str(ROOT / "runtime/core"))
from pipeline_core.layout import NATIVE
from pipeline_core.storage import digest, lock, read, save, verify_files


def package_files(directory):
    result = {}
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise ValueError("Linked file in core package: " + str(p))
        if p.is_file() and "__pycache__" not in p.parts:
            result[p.relative_to(directory).as_posix()] = digest(p)
    return result


def qualified_release(identity=None):
    from pipeline_core.qualification import stage_qualified
    from pipeline_core.binding import release_record

    audit = ROOT / "work/qualification"
    receipt = audit / "qualified_release.json"
    if identity is None and not receipt.exists():
        if not (audit / "regression.json").is_file():
            raise ValueError(
                "No qualified release for this checkout. Missing: "
                + str(audit / "regression.json")
            )
        # The native qualifier checks the suites, source inventory and restoration evidence.
        stage_qualified()
    if identity is None:
        issued = read(receipt)
        identity = issued["release"]
        if issued["release_root"] != str(ROOT / "work/releases/versions" / identity):
            raise ValueError("Release belongs to another checkout")
    if not re.fullmatch("[0-9a-f]{64}", identity):
        raise ValueError("Invalid qualified release ID")
    release = ROOT / "work/releases/versions" / identity
    if release.resolve() != release:
        raise ValueError("Release belongs to another checkout")
    manifest = release_record(release)
    verify_files(manifest["baseline_sources"])
    expected = {
        name.removeprefix("pipeline_core/"): sha
        for name, sha in manifest["files"].items()
        if name.startswith("pipeline_core/")
    }
    if not expected or any(
        package_files(p) != expected
        for p in (ROOT / "runtime/core/pipeline_core", release / "pipeline_core")
    ):
        raise ValueError("Frozen core and current checkout do not match")
    return release


def case_for(batch):
    from pipeline_core.batch import verify_batch
    from pipeline_core.evaluation_memory import verify_source
    from pipeline_core.boundary import assert_unused
    from pipeline_core import assembly_display, operator_policy

    if batch.parent != NATIVE / "batches" or batch.resolve() != batch:
        raise ValueError("Select a native batch in this checkout")
    plan = verify_batch(batch)
    if len(plan["cases"]) != 1 or not plan.get("user_statement"):
        raise ValueError("Expected one explicitly selected case")
    (row,) = plan["cases"]
    name = row["run_name"]
    if row.get("source_split") != "train" or not re.fullmatch(
        r"[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*", name
    ):
        raise ValueError("This launcher is for a single new training case")
    run = NATIVE / "runs" / name
    if run.resolve() != run:
        raise ValueError("Linked run directory")
    spec = read(run / "spec.json")
    guard = read(batch / "input_preflight.json")
    if guard.get("passed") is not True or guard["plan_sha256"] != digest(
        batch / "plan.json"
    ):
        raise ValueError("Input guard does not match this batch")
    verify_files(guard["files"])
    preview = Path(row["preview"])
    approval = read(preview / "user_approval.json")
    if not (
        preview.resolve() == preview
        and preview.parent == NATIVE / "selection"
        and row["proposal_sha256"]
        == digest(preview / "proposal.json")
        == approval["proposal_sha256"]
        and approval["approved"] is True
        and approval["batch_plan_sha256"] == digest(batch / "plan.json")
        and approval["resource_limits"]
        == spec["resource_limits"]
        == plan["resource_limits"]
        and read(preview / "proposal.json")["prediction_input_hashes"]
        == read(run / "inputs.json")
        and approval["user_statement"] == plan["user_statement"]
        and spec["GT_for_prediction"] is False
        and spec.get(operator_policy.POLICY) == operator_policy.binding(batch)
        and assembly_display.enabled(spec)
    ):
        raise ValueError(
            "Input approval, budget or final review does not match this case"
        )
    inventories = read(run / "inputs.json")
    if set(inventories) != {"A", "B"} or not all(inventories.values()):
        raise ValueError("Expected nonempty A and B input inventories")
    for side, files in inventories.items():
        folder = run / ("input_" + side)
        if (
            folder.is_symlink()
            or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
            or package_files(folder) != files
        ):
            raise ValueError("Run inputs differ from the approved preview")
    if verify_source(spec) is None:
        raise ValueError("Explicit starting memory required")
    q = read(batch / "queue.json")
    if (
        len(q["cases"]) != 1
        or q["cases"][0]["run_name"] != name
        or q["cases"][0]["status"] != "pending"
        or q.get("current")
        or q["cases"][0].get("launches")
        or not read(batch / "queue_pause.json")["paused"]
    ):
        raise ValueError("Expected an unstarted, paused, single-case queue")
    if not (run / "core_runtime/binding.json").exists():
        assert_unused(run)
    else:
        state = read(run / "state.json")
        if (
            state["status"] != "active"
            or state.get("attempts")
            or state.get("transactions")
            or any(state.get("histories", {}).values())
            or any(run.glob("agents/*/api_ledger.json"))
        ):
            raise ValueError("A previously used bound case cannot be restarted")
    return plan, run


def attach_workers(batch, run, devices):
    import active_time_v1 as clock
    import resident_pool_v1 as pool
    from pipeline_core import binding

    spec = read(run / "spec.json")
    if pool.host_record(pool.POOL)["devices"] != devices:
        raise ValueError("Resident host is not on the configured GPU pair")
    if pool.RUN_POLICY not in spec:
        if (run / binding.BINDING).exists():
            raise ValueError("Cannot change services after binding the release")
        old_clock = clock.load(run) if clock.path(run).exists() else None
        if old_clock and (
            old_clock["active"] or old_clock["sessions"] or old_clock["elapsed_seconds"]
        ):
            raise ValueError("Cannot change services on a used clock")
        grant = pool.authorize(batch)
        pool.health(batch)
        pool.bind_run(run, batch, grant["endpoints"], devices)
        if old_clock is not None:
            save(clock.path(run), dict(old_clock, binding=clock.identity(run)))
    elif (
        spec[pool.RUN_POLICY]["batch"] != str(batch)
        or spec[pool.RUN_POLICY]["devices"] != devices
        or spec[pool.RUN_POLICY]["endpoints"]
        != pool.host_record(pool.POOL)["endpoints"]
    ):
        raise ValueError("Existing service binding differs; not rebinding")
    return pool.health(batch)


def bind_case(batch, run, release, devices):
    import compact_memory_runtime_v1 as memory
    from pipeline_core import binding, evaluation_memory
    from pipeline_core.dependencies import verify_startup
    from pipeline_core import technical_continuation

    # Fail before binding workers or consuming the one-shot permit if the controller
    # interpreter lacks its HTTP transport. No connection is made by this import.
    try:
        from requests import Session
    except ImportError as exc:
        raise ValueError("Install the controller requirements in the launching interpreter") from exc
    attach_workers(batch, run, devices)
    if not (run / binding.BINDING).exists():
        expected = {
            str(run / p): digest(run / p) for p in (*binding.PROTECTED, "state.json")
        }
        binding.bind_unused(run, NATIVE, release, expected)
    binding.verify_runtime_binding(run, NATIVE, executing_root=release)
    evaluation_memory.prepare(run, memory)
    verify_startup(run, NATIVE)
    permit = batch / "single_case_authorization.json"
    plan = read(batch / "plan.json")
    record = dict(
        mode="canary",
        batch=str(batch),
        cases=[run.name],
        release=release.name,
        plan_sha256=digest(batch / "plan.json"),
        user_statement=plan["user_statement"],
        historical_rows={},
        **{technical_continuation.POLICY: technical_continuation.binding()},
    )
    if permit.exists():
        if read(permit) != record:
            raise ValueError("Existing permit differs; not overwriting")
    else:
        save(permit, record)
    return permit


def bound(mode, batch, release, permit):
    args = [
        sys.executable,
        "-B",
        "-m",
        "pipeline_core.entrypoint",
        mode,
        "--batch",
        str(batch),
        "--authorization",
        str(permit),
        "--execute-bound",
    ]
    if mode == "run":
        args.append("--send")
    return subprocess.run(
        args,
        cwd=release,
        env=dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                map(str, (release, NATIVE.parent, NATIVE.parents[1]))
            ),
            PYTHONDONTWRITEBYTECODE="1",
        ),
    ).returncode


def bootstrap_native():
    sys.path[:0] = list(
        map(
            str,
            (
                NATIVE,
                NATIVE / "ops",
                NATIVE / "selection",
                NATIVE / "vendor/controller_http",
                NATIVE.parent,
                NATIVE.parents[1],
            ),
        )
    )
    from stability_runtime_bootstrap_v1 import bootstrap

    bootstrap()


def case_outcome(run):
    from pipeline_core.queue import outcome

    return outcome(run)


def worker_environment():
    # A separate process, not the controller's environment with just one key removed.
    allowed = (
        "PATH",
        "HOME",
        "LANG",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "AMODAL_MATE_DATA_DIR",
        "AMODAL_MATE_MM_PYTHON",
        "AMODAL_MATE_TRELLIS_PYTHON",
        "FLUX_MODEL_PATH",
        "FLUX_CONTROLNET_PATH",
        "AMODAL_MATE_TRELLIS_DIR",
        "AMODAL_MATE_DINO_DIR",
    )
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env.update(
        AMODAL_MATE_ROOT=str(ROOT),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
    )
    return env


def serve_workers(devices, wait_seconds):
    import uuid
    import resident_pool_v1 as pool
    from ops.serial_batch_v1 import idle_devices, gpu_inventory

    env = worker_environment()
    for role in devices:
        python = Path(env["AMODAL_MATE_" + role.upper() + "_PYTHON"])
        if (
            not python.is_absolute()
            or not python.is_file()
            or not os.access(python, os.X_OK)
        ):
            raise ValueError("Invalid worker interpreter: " + role)
    binding = pool.binding(devices)
    eligible = {row["index"] for row in idle_devices(gpu_inventory())}
    if not set(devices.values()) <= eligible:
        raise ValueError("A selected GPU is unavailable or below the launch requirements")
    with pool.locked(pool.POOL, "launch"):
        if any(
            (pool.POOL / name).exists()
            for name in (
                "host.json",
                "launcher.json",
                "stop.json",
                "device_request.json",
            )
        ):
            raise ValueError(
                "Existing pool state: connect to a healthy pool or reconcile it before restarting"
            )
        if not (pool.POOL / "identity.json").exists():
            save(
                pool.POOL / "identity.json",
                dict(
                    pool_id=uuid.uuid4().hex, root=str(NATIVE), binding=binding
                ),
            )
        if pool.identity(pool.POOL)["binding"] != binding:
            raise ValueError("Pool identity belongs to a different device layout")
        host = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(NATIVE / "resident_pool_host_v1.py"),
                "--pool",
                str(pool.POOL),
                "--wait-seconds",
                str(wait_seconds),
            ],
            cwd=NATIVE,
            env=env,
        )
        # Don't release the native launch lock until the host has claimed this pool. Never
        # hold it while serving: the bound scheduler also takes this lock in pool.ensure().
        import time

        try:
            deadline = time.monotonic() + 20
            while not (pool.POOL / "host.json").exists() and host.poll() is None:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Resident host did not claim its pool")
                time.sleep(0.1)
        except BaseException:
            if host.poll() is None:
                host.terminate()
            host.wait()
            raise
    try:
        return host.wait()
    finally:
        if host.poll() is None:
            save(pool.POOL / "stop.json", {"reason": "foreground launcher exited"})
            try:
                host.wait(timeout=15)
            except subprocess.TimeoutExpired:
                host.terminate()
                host.wait()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "batch", type=Path, help="An initialized, paused native single-case batch"
    )
    cli.add_argument(
        "--release-id",
        help="Existing qualified release ID in this checkout (otherwise discover via qualification receipt)",
    )
    cli.add_argument('--trial-id', help='Case-bound local test snapshot, not a published release')
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--serve-workers",
        action="store_true",
        help="Start the configured GPU workers in the foreground; no API requests",
    )
    modes.add_argument(
        "--send", action="store_true", help="Run only after the bound preflight passes"
    )
    args = cli.parse_args(argv)
    batch = args.batch.absolute()
    if batch.is_file():
        receipt=batch
        if receipt.resolve()!=receipt or receipt.name!='task.json' or receipt.parent.parent!=ROOT/'work/cases':
            raise ValueError('Expected a task.json written by prepare_run.py')
        task=read(receipt); batch=Path(task['batch'])
        if batch!=NATIVE/'batches'/receipt.parent.name or task['snapshot']!=read(batch/'reader_snapshot.json')['snapshot']:
            raise ValueError('Task receipt belongs to another batch')
        for role in ('mm','trellis'):
            key='AMODAL_MATE_'+role.upper()+'_DEVICE'
            if os.environ.setdefault(key,task['devices'][role])!=task['devices'][role]:raise ValueError('GPU assignment differs from prepared task')
    bootstrap_native()
    plan, run = case_for(batch)
    receipt = batch / 'reader_snapshot.json'
    if receipt.is_file() and not (args.trial_id or args.release_id):
        from pipeline_core import example_release
        identity = read(receipt)['snapshot']
        if not re.fullmatch('[0-9a-f]{64}', identity): raise ValueError('Invalid reader snapshot ID')
        release = example_release.store() / identity
        record = example_release.verify(release, run)
        verify_files(record['baseline_sources'])
    elif args.trial_id:
        from pipeline_core import trial_release
        if args.release_id or not re.fullmatch('[0-9a-f]{64}', args.trial_id):
            raise ValueError('Specify one valid snapshot ID')
        release=trial_release.store()/args.trial_id
        record=trial_release.verify(release,run)
        if record['files'] != {'pipeline_core/'+k:v for k,v in package_files(ROOT/'runtime/core/pipeline_core').items()}:
            raise ValueError('Trial snapshot differs from current core')
        verify_files(record['baseline_sources'])
    else:
        release=qualified_release(args.release_id)
    devices = {
        r: os.environ["AMODAL_MATE_" + r.upper() + "_DEVICE"] for r in ("mm", "trellis")
    }
    if args.serve_workers:
        return serve_workers(devices, plan["execution"]["service_wait_seconds"])
    with lock(batch / "single_case_launch.lock"):
        if (batch / "single_case_started.json").exists():
            raise ValueError("A launch was already attempted")
        case_for(batch)
        permit = bind_case(batch, run, release, devices)
        rc = bound("preflight", batch, release, permit)
        if rc or not args.send:
            return rc
        from pipeline_core.provider import connection

        connection()  # validate controller configuration before consuming the one-shot launch
        with (batch / "single_case_started.json").open("x") as stream:
            json.dump(
                dict(
                    release=release.name,
                    case=run.name,
                    plan_sha256=digest(batch / "plan.json"),
                ),
                stream,
            )
        save(
            batch / "queue_pause.json", dict(paused=False, source="single_case_launch")
        )
        accepted = False
        try:
            rc = bound("run", batch, release, permit)
            result = case_outcome(run)
            print(
                json.dumps(
                    dict(
                        case=run.name,
                        completion=result.get("completion"),
                        status=result.get("status"),
                    )
                )
            )
            accepted = rc == 0 and result.get("completion") is True
            return 0 if accepted else (rc or 2)
        finally:
            if not accepted:
                save(
                    batch / "queue_pause.json",
                    dict(paused=True, source="single_case_incomplete"),
                )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Single case not started or incomplete: {exc}")
