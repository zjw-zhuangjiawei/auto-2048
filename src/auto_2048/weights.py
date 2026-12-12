"""The published weights: where `weights.bin` lives, and how to fetch it.

The network itself is Rust (`rust/src/network.rs`); this module only knows the
release that carries the file and the sanity check a download has to pass.
"""

import hashlib
import zlib
from pathlib import Path
from urllib.request import urlopen
from xml.etree.ElementTree import fromstring

import platformdirs

from auto_2048.config import APP

DEFAULT_WEIGHTS = Path(platformdirs.user_data_dir(APP)) / "weights.bin"
REPO = "zjw-zhuangjiawei/auto-2048"
ATOM = f"https://github.com/{REPO}/releases.atom"
TAG_LINK = "/releases/tag/"
ATOM_NS = "http://www.w3.org/2005/Atom"
# The weights live in their own tag namespace, so a new network does not need a
# code release: `weights-2026-12-12.1602` and its date order the releases.
WEIGHTS_TAG = "weights-"
# Twelve tables of 16^6 f32, the size `rust/src/network.rs` insists on.
WEIGHTS_BYTES = 12 * 16**6 * 4


def feed_tags(feed: bytes) -> list[str]:
    """The release tags an Atom feed lists, newest first."""
    entries = fromstring(feed)
    tags = []
    for link in entries.iter(f"{{{ATOM_NS}}}link"):
        href = link.get("href", "")
        if TAG_LINK in href:
            tags.append(href.split(TAG_LINK, 1)[1])
    return tags


def latest_tag() -> str:
    """The tag of the newest weights release, read from the releases feed.

    The REST API answers 403 for anyone sharing an IP with sixty other
    unauthenticated callers; the feed has no such limit and needs no token.
    """
    try:
        with urlopen(ATOM, timeout=60) as response:
            return newest_weights_tag(feed_tags(response.read()))
    except (OSError, ValueError) as exc:  # a malformed feed is a ValueError
        raise RuntimeError(f"could not read {ATOM}: {exc}") from exc


def newest_weights_tag(tags: list[str]) -> str:
    """The first `weights-*` tag, the feed being newest first."""
    found = [tag for tag in tags if tag.startswith(WEIGHTS_TAG)]
    if not found:
        raise RuntimeError(f"{REPO} has no {WEIGHTS_TAG}* release")
    return found[0]


def weights_url(tag: str | None = None) -> str:
    """The download URL of one weights release, the newest by default."""
    return f"https://github.com/{REPO}/releases/download/{tag or latest_tag()}/weights.bin"


def published_sha256(url: str) -> str | None:
    """The checksum a release publishes beside a file, when it publishes one."""
    try:
        with urlopen(url + ".sha256", timeout=60) as response:
            return response.read().split()[0].decode()
    except OSError, ValueError, IndexError:
        return None


def download(path: Path | None = None, url: str | None = None) -> int:
    """Fetch the published weights into `path`; returns the bytes written."""
    url = url or weights_url()
    target = Path(path or DEFAULT_WEIGHTS)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    except (OSError, ValueError) as exc:  # HTTPError and URLError are both OSErrors
        raise RuntimeError(f"could not download {url}: {exc}") from exc
    expected = published_sha256(url)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"{url} does not match the published sha256")
    try:
        raw = zlib.decompress(data)
    except zlib.error as exc:
        raise RuntimeError(f"{url} is not a weights file") from exc
    if len(raw) != WEIGHTS_BYTES:
        raise RuntimeError(f"{url} is not a weights file")
    staged = target.with_name(target.name + ".tmp")
    staged.write_bytes(data)
    staged.replace(target)  # a reader never sees half a file
    return len(data)
