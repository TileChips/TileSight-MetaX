"""Portable, standard-library-only readers for the frozen C500 share bundle."""
from pathlib import Path, PurePosixPath
import gzip
import hashlib
import json
import shutil


SHARE = Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, relative):
    relative_path = PurePosixPath(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts or "\\" in relative:
        raise ValueError("unsafe relative path: " + relative)
    result = root.joinpath(*relative_path.parts)
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError("path escapes root: " + relative)
    return result


def read_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


class Bundle:
    def __init__(self, root=SHARE):
        self.root = Path(root).resolve()
        self.source = self.root / "TileSight_c500_20261030"
        self.routes = read_json(self.root / "cases/_replay/indexes/routes378.json")
        self.packages = read_json(self.root / "cases/_replay/indexes/packages.json")
        self.contents = read_json(self.root / "cases/_replay/indexes/content_index.json.gz")

    def select(self, version=None, cases=None):
        version = version or self.routes["default_version"]
        if version != "formal_current378":
            raise ValueError("unknown version")
        requested = set(cases or [])
        valid = {row["case"] for row in self.routes["routes"]}
        if requested - valid:
            raise ValueError("unknown/excluded case: " + ", ".join(sorted(requested - valid)))
        return [self.packages[row["formal_current"]] for row in self.routes["routes"] if not requested or row["case"] in requested]

    def package(self, summary):
        return read_json(safe_path(self.root, summary["package"]))

    def data(self, digest):
        record = self.contents[digest]
        relative = PurePosixPath(record["path"]).relative_to("cases")
        path = safe_path(self.root / "cases", relative.as_posix())
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing/unsafe content: " + digest)
        if record["encoding"] == "gzip":
            with gzip.open(path, "rb") as stream:
                data = stream.read()
        elif record["encoding"] == "raw":
            data = path.read_bytes()
        else:
            raise ValueError("unknown encoding")
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("content SHA256 mismatch: " + digest)
        return data

    def materialize(self, summary, destination):
        destination = Path(destination).resolve()
        if destination.is_relative_to(self.root) or self.root.is_relative_to(destination):
            raise ValueError("materialized package must be separate from bundle")
        if destination.exists():
            raise FileExistsError("fresh materialized directory required: " + str(destination))
        package = self.package(summary)
        destination.mkdir(parents=True)
        embedded = package.get("package_format") == "formal_current_embedded_runtime"
        if not embedded:
            runtime = safe_path(self.root, "frozen_ts/" + package["runtime_version"])
            shutil.copytree(runtime, destination / "code/TileSight", copy_function=shutil.copy2)
        for relative, digest in package["files"].items():
            target = safe_path(destination, relative)
            if not embedded and relative.startswith("code/TileSight/"):
                if sha(target) != digest:
                    raise ValueError("runtime file drift: " + relative)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if relative.startswith("code/ts/") and self.source.is_dir() and not self.source.is_symlink():
                source_file = safe_path(self.source, relative.removeprefix("code/ts/"))
                if source_file.is_file() and not source_file.is_symlink():
                    source_bytes = source_file.read_bytes()
                    if hashlib.sha256(source_bytes).hexdigest() == digest:
                        target.write_bytes(source_bytes)
                        continue
            target.write_bytes(self.data(digest))
        for freeze in ("input_freeze.json", "output_freeze.json"):
            expected = package["files"][freeze]
            if sha(destination / freeze) != expected:
                raise ValueError("freeze drift")
        if sha(destination / "input_freeze.json") != package["input_freeze_sha256"]:
            raise ValueError("input freeze external anchor mismatch")
        return package
