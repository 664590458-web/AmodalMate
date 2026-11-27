"""Provision the offline numeric sandbox from installed plotting packages and a pinned public Rtree wheel."""
import argparse
import json
from pathlib import Path
import shutil
import sysconfig
import tempfile
from zipfile import ZipFile

from prepare_case import ROOT, digest


def prepare(wheel):
    base = ROOT / "work/dependencies"
    base.mkdir(parents=True, exist_ok=True)
    for label, dirname in [
        ("spatial_index", "rtree-1.4.1-12de4578f1b3381a"),
        ("plotting", "matplotlib-3.10.9-diagnostic-v1"),
    ]:
        config = ROOT / "configs" / ("numeric_" + label + ".json")
        spec = json.loads(config.read_text())
        dest = base / dirname
        if dest.exists() or dest.is_symlink():
            if (
                dest.resolve() != dest
                or any(p.is_symlink() for p in dest.rglob("*"))
                or digest(dest / "manifest.json") != digest(config)
                or {
                    p.relative_to(dest).as_posix()
                    for p in dest.rglob("*")
                    if p.is_file()
                }
                != set(spec["files"]) | {"manifest.json"}
                or any(digest(dest / n) != h for n, h in spec["files"].items())
            ):
                raise ValueError("Existing numeric installation differs: " + dirname)
            continue
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp) / "package"
            stage.mkdir()
            archive = None
            try:
                if label == "spatial_index":
                    if wheel is None or digest(wheel) != spec["wheel_sha256"]:
                        raise ValueError(
                            "Supply the pinned Linux Rtree wheel via --rtree-wheel"
                        )
                    archive = ZipFile(wheel)
                for name, h in spec["files"].items():
                    p = stage / name
                    if p.resolve() != p or not p.is_relative_to(stage):
                        raise ValueError("Invalid dependency path")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    if archive:
                        with archive.open(name) as src, p.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
                    else:
                        shutil.copyfile(Path(sysconfig.get_path("purelib")) / name, p)
                    if digest(p) != h:
                        raise ValueError(
                            "Numeric dependency differs from pinned distribution: "
                            + name
                        )
            finally:
                if archive:
                    archive.close()
            shutil.copyfile(config, stage / "manifest.json")
            stage.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtree-wheel", type=Path)
    prepare(parser.parse_args().rtree_wheel)
