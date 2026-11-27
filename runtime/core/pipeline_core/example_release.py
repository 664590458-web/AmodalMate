"""Relocatable source binding for the shipped training example, not a research batch release."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .layout import CHECKOUT, NATIVE
from .storage import digest, object_hash, read, save, verify_files

INVENTORY = CHECKOUT / "configs/reader_sources.json"
VERSION = "reader_example_15918_v1"


def store():
    return CHECKOUT / "work/example_snapshots/versions"


def source_contract():
    contract = read(INVENTORY)
    if contract["version"] != VERSION or not contract["files"]:
        raise ValueError("Unrecognized package inventory")
    for name, checksum in contract["files"].items():
        p = CHECKOUT / name
        if p.resolve() != p or not p.is_relative_to(CHECKOUT) or digest(p) != checksum:
            raise ValueError("Packaged source differs: " + name)
    return contract["files"]


def core_files(files):
    return {
        k.removeprefix("runtime/core/"): v
        for k, v in files.items()
        if k.startswith("runtime/core/pipeline_core/")
    }


def scope(run, batch):
    if (
        run.resolve() != run
        or batch.resolve() != batch
        or run.parent != NATIVE / "runs"
        or batch.parent != NATIVE / "batches"
        or batch.name != run.name
    ):
        raise ValueError("Unexpected single-case location")
    plan = read(batch / "plan.json")
    spec = read(run / "spec.json")
    sample = read(CHECKOUT / "configs/example_case.json")
    if (
        len(plan["cases"]) != 1
        or plan["cases"][0]["source_joint"] != sample["id"]
        or plan["cases"][0]["source_split"] != "train"
        or plan["cases"][0]["run_name"] != run.name
        or spec["case_id"] != sample["case_id"]
        or spec.get("imports") != {}
        or spec["GT_for_prediction"] is not False
        or read(run / "inputs.json") != sample["input_sha256"]
        or spec["resource_limits"] != plan["resource_limits"]
    ):
        raise ValueError("Reader snapshot covers only the fresh approved example")
    # These three fields are added by native resident_pool.bind_run after the service handshake.
    initial = {
        k: v
        for k, v in spec.items()
        if k
        not in (
            "serial_resident_v1",
            "shared_resident_pool_v1",
            "resident_mm_device_v1",
        )
    }
    return dict(
        run=str(run),
        batch=str(batch),
        spec=object_hash(initial),
        plan=digest(batch / "plan.json"),
        inputs=digest(run / "inputs.json"),
    )


def verify(path, run=None):
    path = Path(path)
    if path.resolve() != path or path.parent != store():
        raise ValueError("Unexpected reader snapshot store")
    record = read(path / "manifest.json")
    target = Path(record["scope"]["run"])
    batch = Path(record["scope"]["batch"])
    if (
        record["version"] != VERSION
        or record["publishable"] is not False
        or path.name != object_hash(record)
        or record["inventory"] != digest(INVENTORY)
        or (run is not None and Path(run) != target)
        or record["scope"] != scope(target, batch)
    ):
        raise ValueError("Reader snapshot or case scope changed")
    files = source_contract()
    expected = core_files(files)
    actual = {
        p.relative_to(path).as_posix()
        for p in (path / "pipeline_core").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if (
        expected != record["files"]
        or set(expected) != actual
        or any(p.is_symlink() for p in path.rglob("*"))
    ):
        raise ValueError("Frozen reader package differs from distributed source")
    verify_files({str(path / n): h for n, h in expected.items()})
    return record


def stage(run, batch):
    files = source_contract()
    core = core_files(files)
    store().mkdir(parents=True, exist_ok=True)
    record = dict(
        version=VERSION,
        publishable=False,
        scope=scope(run, batch),
        inventory=digest(INVENTORY),
        files=core,
        baseline_sources=read(run / "release.json")["files"],
    )
    verify_files(record["baseline_sources"])
    target = store() / object_hash(record)
    if not target.exists():
        with TemporaryDirectory(dir=store()) as tmp:
            payload = Path(tmp) / "snapshot"
            shutil.copytree(
                CHECKOUT / "runtime/core/pipeline_core",
                payload / "pipeline_core",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            verify_files({str(payload / n): h for n, h in core.items()})
            save(payload / "manifest.json", record)
            for p in payload.rglob("*"):
                if p.is_file():
                    p.chmod(0o444)
            payload.rename(target)
    verify(target, run)
    return target
