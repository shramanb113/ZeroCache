"""Fetches the matching ZeroCache release binary once, then runs it."""

import hashlib
import io
import os
import platform
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from . import __version__

REPO = "shramanb113/ZeroCache"

TARGETS = {
    ("linux", "x86_64"): ("x86_64-unknown-linux-musl", "tar.gz"),
    ("darwin", "arm64"): ("aarch64-apple-darwin", "tar.gz"),
    ("windows", "amd64"): ("x86_64-pc-windows-msvc", "zip"),
}


def fail(msg):
    print(f"zerocache-scan: {msg}", file=sys.stderr)
    raise SystemExit(1)


def cache_dir():
    if os.environ.get("ZEROCACHE_CACHE"):
        return Path(os.environ["ZEROCACHE_CACHE"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "zerocache"
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "zerocache"


def download(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as res:
            return res.read()
    except Exception as e:
        fail(f"could not download {url}: {e}")


def ensure_binary():
    if os.environ.get("ZEROCACHE_BIN"):
        return os.environ["ZEROCACHE_BIN"]
    key = (platform.system().lower(), platform.machine().lower())
    if key not in TARGETS:
        fail(
            f"no prebuilt binary for {key[0]} {key[1]}. "
            "Build it from source: cargo build --release -p zerocache-migrate"
        )
    triple, ext = TARGETS[key]
    name = f"zerocache-v{__version__}-{triple}"
    exe = "zerocache.exe" if os.name == "nt" else "zerocache"
    folder = cache_dir() / f"v{__version__}"
    bin_path = folder / name / exe
    if bin_path.exists():
        return str(bin_path)

    url = f"https://github.com/{REPO}/releases/download/v{__version__}/{name}.{ext}"
    print(f"zerocache-scan: downloading v{__version__} (first run only)", file=sys.stderr)
    archive = download(url)
    expected = download(url + ".sha256").decode().split()[0].lower()
    if hashlib.sha256(archive).hexdigest() != expected:
        fail("the download did not match its checksum, so it was not used")

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    # Pull out the one file we need by name, so an odd archive path can't write elsewhere.
    if ext == "zip":
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            data = z.read(f"{name}/{exe}")
    else:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as t:
            data = t.extractfile(f"{name}/{exe}").read()
    bin_path.write_bytes(data)
    if os.name != "nt":
        bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(bin_path)


def main():
    binary = ensure_binary()
    args = sys.argv[1:]
    # `zerocache-scan ./app` means a scan. `zerocache-scan migrate plan ...` runs any step.
    full = args if args[:1] == ["migrate"] else ["migrate", "scan", *args]
    return subprocess.call([binary, *full])
