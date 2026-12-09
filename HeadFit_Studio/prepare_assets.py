"""Install HeadFit runtime data from the private submission release."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
REPOSITORY = "entalopy/HeadFit-Studio-submission"
TAG = "v1.0.0"
ASSET = "HeadFit_Studio_Submission.zip"
LOCAL_ARCHIVE_NAMES = (ASSET, "HeadFit_Studio_제출용.zip")
RELEASE_URL = f"https://github.com/{REPOSITORY}/releases/tag/{TAG}"
API = f"https://api.github.com/repos/{REPOSITORY}"
SHA256 = "e85be573cde166779b863ad333b5d9ee6921d05f8139fdd884d6a1e9ba11802d"
SIZE = 1044389538


def github_token():
    if shutil.which("gh"):
        result = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    if shutil.which("git"):
        result = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if line.startswith("password="):
                    return line.split("=", 1)[1]
    raise ValueError("GitHub login was not found. Sign in with Git Credential Manager or run gh auth login.")


def github_request(url, token, accept, offset=0):
    request = Request(url, headers={"User-Agent": "HeadFit-Studio-Setup", "Accept": accept})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    # A redirect to GitHub's signed download URL does not need the credential.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urlopen(request, timeout=60)


def download_bundle(destination):
    token = github_token()
    try:
        with github_request(f"{API}/releases/tags/{TAG}", token, "application/vnd.github+json") as response:
            release = json.load(response)
        asset = next((item for item in release["assets"] if item["name"] == ASSET), None)
        if asset is None or asset["size"] != SIZE or asset["digest"] != f"sha256:{SHA256}":
            raise ValueError("The expected release asset was not found or has changed.")
        url = urlsplit(asset["url"])
        if url.scheme != "https" or url.netloc != "api.github.com" or not url.path.startswith(f"/repos/{REPOSITORY}/releases/assets/"):
            raise ValueError("Invalid GitHub release asset URL.")

        offset = destination.stat().st_size if destination.exists() else 0
        if offset == SIZE:
            return
        if offset > SIZE:
            offset = 0
        with github_request(url.geturl(), token, "application/octet-stream", offset) as response:
            if response.status == 206 and offset and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                mode = "ab"
            elif response.status == 200:
                mode, offset = "wb", 0
            else:
                raise ValueError("GitHub returned an unexpected download response.")
            print(f"Downloading {ASSET} ({SIZE / 1e9:.2f} GB)...", flush=True)
            next_report = offset + 64 * 1024 * 1024
            with destination.open(mode) as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    offset += len(chunk)
                    if offset >= next_report or offset == SIZE:
                        print(f"  {offset / 1e6:.0f} / {SIZE / 1e6:.0f} MB", flush=True)
                        next_report = offset + 64 * 1024 * 1024
    except HTTPError as error:
        if error.code in (401, 403, 404):
            raise ValueError(
                "The signed-in account needs access to the private HeadFit data repository. "
                "Accept the invitation, check your GitHub login and retry, or pass a downloaded ZIP with --archive."
            ) from None
        raise ValueError(f"GitHub download failed (HTTP {error.code}). Run Setup again to retry.") from None
    except URLError:
        raise ValueError("Could not connect to GitHub. Run Setup again to retry.") from None


def verify_archive(archive):
    if archive.stat().st_size != SIZE:
        raise ValueError("The download is incomplete. Run Setup again to resume.")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("The ZIP SHA-256 did not match the recorded release hash.")


def find_local_archive(explicit_path):
    if explicit_path is not None:
        return explicit_path.resolve(strict=True)
    for folder in (ROOT.parent, ROOT):
        for name in LOCAL_ARCHIVE_NAMES:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def destination_for(name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid asset path: {name}")
    destination = ROOT.joinpath(*relative.parts)
    if not destination.resolve().is_relative_to(ROOT):
        raise ValueError(f"Asset path leaves the project: {name}")
    return destination


def install(archive, missing):
    with ZipFile(archive) as zipped:
        for name, size in missing.items():
            member = zipped.getinfo(f"HeadFit_Studio/{name}")
            if member.file_size != size:
                raise ValueError(f"Unexpected archive member size: {name}")
            destination = destination_for(name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_name(destination.name + ".headfit-part")
            with zipped.open(member) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            partial.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use the verified ZIP already downloaded from the release.")
    args = parser.parse_args()
    resources = json.loads((ROOT / "release_assets.json").read_text(encoding="utf-8"))
    missing = {}
    for name, size in resources.items():
        path = destination_for(name)
        if not path.exists():
            missing[name] = size
        elif not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Move the existing file out of the project and rerun Setup: {name}")
    if not missing:
        print("HeadFit runtime data is ready.")
        return
    local_archive = find_local_archive(args.archive)
    if local_archive is None:
        cache = ROOT / ".headfit-cache" / (ASSET + ".part")
        cache.parent.mkdir(parents=True, exist_ok=True)
        download_bundle(cache)
        archive = cache
    else:
        archive = local_archive
        print(f"Using local ZIP: {archive.name}", flush=True)
    verify_archive(archive)
    install(archive, missing)
    if local_archive is None:
        cache.unlink()
    print(f"Installed {len(missing)} files, including examples, videos and models.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print(f"HeadFit data setup: {error}", flush=True)
        print(f"Bundle: {RELEASE_URL}", flush=True)
        raise SystemExit(1) from None
