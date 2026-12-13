"""Versioned local tool installation. Also runs under python -I -S from a verified wheel."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

DATA = Path(__file__).resolve().parent / "release"
RELEASE = json.loads((DATA / "manifest.json").read_text())
ACTIONS = ("status", "install", "update", "repair", "uninstall")
SLOT = re.compile(r"vs-[a-f0-9]{32}")
SKILL = Path(".agents/skills") / RELEASE["blender"]["skill"]


def default_home():
    return Path(os.getenv("VIEWSCULPT_HOME") or Path.home() / ".local/share/viewsculpt")


def options(parser):
    parser.add_argument("--home", type=Path, default=default_home())
    parser.add_argument("--json", action="store_true")


def run(*command, cwd=None):
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=300,
            env={
                k: os.environ[k]
                for k in (
                    "HOME",
                    "PATH",
                    "TMPDIR",
                    "LANG",
                    "LC_ALL",
                    "HTTPS_PROXY",
                    "HTTP_PROXY",
                    "NO_PROXY",
                    "SSL_CERT_FILE",
                )
                if k in os.environ
            },
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{Path(command[0]).name} timed out") from exc
    if result.returncode:
        raise ValueError(
            f"{Path(command[0]).name} failed: {result.stderr.strip()[-400:]}"
        )
    return result.stdout


def download(url, path, digest):
    run("curl", "-q", "--proto", "=https", "-fsSL", "--retry", "2", url, "-o", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")


def npm(folder, lock):
    folder.mkdir()
    content = (DATA / lock).read_bytes()
    (folder / "package-lock.json").write_bytes(content)
    (folder / "package.json").write_text(
        json.dumps(json.loads(content)["packages"][""])
    )
    run(
        "npm",
        "ci",
        "--ignore-scripts",
        "--no-audit",
        "--no-fund",
        "--include=optional",
        cwd=folder,
    )


def prepare(slot):
    providers = slot / "providers"
    providers.mkdir()
    source = DATA if (DATA / SKILL).is_dir() else DATA.parents[2]
    for folder in (SKILL, Path("integrations")):
        shutil.copytree(
            source / folder,
            slot / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for script in (slot / "integrations").glob("*/*.sh"):
        script.chmod(0o755)
    sculta = providers / "sculta"
    spec = RELEASE["sculta"]
    npm(sculta, spec["lock"])
    download(spec["skill"], sculta / "SKILL.md", spec["sha256"])
    run(sculta / "node_modules/.bin/sculta", "version", cwd=sculta)
    spec = RELEASE["img2threejs"]
    three = providers / "three-export"
    npm(three, spec["lock"])
    run(
        "node",
        "-e",
        "require('three');require('playwright-core');require('esbuild').transformSync('let x=1')",
        cwd=three,
    )
    repo = providers / "img2threejs"
    repo.mkdir()
    archive = slot / "source.tgz"
    revision = spec["revision"]
    download(
        f"https://codeload.github.com/img2threejs/img2threejs/tar.gz/{revision}",
        archive,
        spec["sha256"],
    )
    run("tar", "-xzf", archive, "--strip-components=1", "-C", repo)
    archive.unlink()
    (repo / ".revision").write_text(revision + "\n")
    pins = {}
    for name in ("sculta", "img2threejs"):
        lock = DATA / RELEASE[name]["lock"]
        pins[name] = json.loads(lock.read_bytes())["packages"][""]["dependencies"]
    manifest = {**RELEASE, "packages": pins}
    (slot / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (slot / ".managed").write_text(slot.name)


def active(home):
    link = home / "current"
    if not link.is_symlink():
        if link.exists():
            raise ValueError("Refusing to replace an unmanaged current directory")
        return None
    name = os.readlink(link)
    if not SLOT.fullmatch(name) or (home / name).is_symlink():
        raise ValueError("Invalid ViewSculpt runtime pointer")
    return home / name


def version(slot):
    if slot:
        try:
            value = json.loads((slot / "manifest.json").read_text())["version"]
            if isinstance(value, str) and re.fullmatch(r"\d+\.\d+\.\d+", value):
                return value
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return None


def packages_match(slot, key, folder):
    if not slot:
        return False
    try:
        data = json.loads((slot / "manifest.json").read_bytes())
        pins = data["packages"][key]
        if (
            key == "img2threejs"
            and (slot / "providers/img2threejs/.revision").read_text().strip()
            != data[key]["revision"]
        ):
            return False
        if (
            key == "sculta"
            and hashlib.sha256(
                (slot / "providers/sculta/SKILL.md").read_bytes()
            ).hexdigest()
            != data[key]["sha256"]
        ):
            return False
        return (
            isinstance(pins, dict)
            and bool(pins)
            and all(
                re.fullmatch(r"[a-z0-9-]+", name)
                and json.loads((slot / folder / name / "package.json").read_bytes())[
                    "version"
                ]
                == pin
                for name, pin in pins.items()
            )
        )
    except (KeyError, TypeError, ValueError, OSError):
        return False


def components(slot):
    def files(*names):
        return bool(slot) and all(
            (slot / name).is_file() and (slot / name).stat().st_size for name in names
        )

    def state(ok, error):
        return {"ready": bool(ok), "message": "Ready" if ok else error}

    binary = (
        os.getenv("BLENDER_BIN")
        or shutil.which("blender")
        or "/Applications/Blender.app/Contents/MacOS/Blender"
    )
    blender = (
        Path(binary).is_absolute()
        and Path(binary).is_file()
        and os.access(binary, os.X_OK)
    )
    node = shutil.which("node")
    sculta = "providers/sculta/node_modules/"
    three = "providers/three-export/node_modules/"
    return {
        "blender": state(
            blender
            and files(
                SKILL / "SKILL.md",
                "integrations/blender/review.py",
                "integrations/blender/export.py",
            ),
            "Install Blender or set BLENDER_BIN."
            if not blender
            else "Install or repair ViewSculpt.",
        ),
        "sculta": state(
            node
            and files(
                "providers/sculta/SKILL.md",
                sculta + ".bin/sculta",
                sculta + "sculta-3d/wasm/sculta.wasm",
            )
            and packages_match(slot, "sculta", sculta)
            and os.access(slot / sculta / ".bin/sculta", os.X_OK),
            "Check Node.js and repair ViewSculpt.",
        ),
        "img2threejs": state(
            node
            and files(
                "providers/img2threejs/forge/next.py",
                "providers/img2threejs/SKILL.md",
                three + "three/build/three.module.js",
                three + "esbuild/lib/main.js",
                three + "playwright-core/package.json",
            )
            and packages_match(slot, "img2threejs", three),
            "Check Node.js and repair ViewSculpt.",
        ),
        "evaluator": state(
            (DATA.parent / "evaluation/observer.py").is_file()
            and shutil.which("swiftc"),
            "Check the evaluator wheel and Swift toolchain.",
        ),
    }


def status(home):
    slot = active(home)
    installed = version(slot)
    checks = components(slot)
    available = RELEASE["version"]
    return dict(
        schema=1,
        ok=True,
        installed=bool(installed),
        version=installed,
        availableVersion=available,
        updateAvailable=bool(
            installed
            and tuple(map(int, installed.split(".")))
            < tuple(map(int, available.split(".")))
        ),
        ready=bool(installed) and all(item["ready"] for item in checks.values()),
        components=checks,
    )


@contextmanager
def exclusive(home):
    if os.name != "posix":
        raise ValueError("Managed setup requires a POSIX host.")
    import fcntl

    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (home / ".viewsculpt.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("ViewSculpt setup already running") from exc
        yield


def remove_owned(slot):
    # Cleanup must not turn a successful atomic activation into a failed update.
    with suppress(OSError, UnicodeError):
        _remove(slot)


def _remove(slot):
    if (
        slot
        and not slot.is_symlink()
        and slot.is_dir()
        and (slot / ".managed").is_file()
        and (slot / ".managed").read_text() == slot.name
    ):
        shutil.rmtree(slot, ignore_errors=True)


def apply(home, action):
    if action == "status":
        return status(home)
    with exclusive(home):
        old = active(home)
        link = home / "current"
        if action == "uninstall":
            if old:
                link.unlink()
                remove_owned(old)
            return status(home)
        if action not in ("install", "repair", "update"):
            raise ValueError("Unknown setup action")
        before = status(home)
        if before["installed"]:
            if action == "install":
                return before
            if action == "update" and not before["updateAvailable"]:
                return before
            if (
                not before["updateAvailable"]
                and before["version"] != RELEASE["version"]
            ):
                raise ValueError(
                    "Use the installed release or a newer ViewSculpt wheel."
                )
        slot = home / ("vs-" + uuid.uuid4().hex)
        slot.mkdir(mode=0o700)
        try:
            prepare(slot)
            checks = components(slot)
            if (
                not all(checks[k]["ready"] for k in ("sculta", "img2threejs"))
                or not all(
                    (slot / file).is_file()
                    for file in (
                        SKILL / "SKILL.md",
                        "integrations/blender/review.py",
                        "integrations/blender/export.py",
                        "integrations/blender/compare.py",
                        "integrations/blender/visibility.py",
                        "integrations/sculta/export.sh",
                        "integrations/img2threejs/export.cjs",
                    )
                )
                or version(slot) != RELEASE["version"]
            ):
                raise ValueError("Incomplete release. Previous installation preserved.")
            with tempfile.TemporaryDirectory(dir=home) as tmp:
                candidate = Path(tmp) / "current"
                candidate.symlink_to(slot.name)
                os.replace(candidate, link)
        except BaseException:
            if active(home) != slot:
                shutil.rmtree(slot, ignore_errors=True)
            raise
        remove_owned(old)
        return status(home)


def execute(args):
    try:
        result = apply(args.home.expanduser().absolute(), args.action)
    except (ValueError, OSError, RuntimeError) as exc:
        result = dict(schema=1, ok=False, error=str(exc))
    print(json.dumps(result, indent=None if args.json else 2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=ACTIONS)
    options(parser)
    sys.exit(execute(parser.parse_args()))
