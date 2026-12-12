"""The phone: which device to drive, and the adb calls the rest of the code makes.

The choice lives in `current` and in $ANDROID_SERIAL, so plain `adb` commands
in a shell agree with us and nothing else has to carry a serial around.
"""

import io
import logging
import os
import subprocess
import time
from dataclasses import dataclass

from PIL import Image

from auto_2048 import log

ADB = "adb"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Device:
    """One adb target; `state` is adb's own word: device, offline, unauthorized."""

    serial: str
    state: str
    model: str = ""

    @property
    def online(self) -> bool:
        """True when the device answers, as opposed to offline or unauthorized."""
        return self.state == "device"

    def __str__(self) -> str:
        return f"{self.serial} ({self.model})" if self.model else self.serial


# The device every call below goes to; set by use().
current: Device | None = None


def devices() -> list[Device]:
    """Every target adb knows about right now, offline ones included."""
    listed = _adb("devices", "-l").decode()
    found = []
    for line in listed.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 2:
            continue
        model = next((f.split(":", 1)[1] for f in fields if f.startswith("model:")), "")
        found.append(Device(fields[0], fields[1], model))
    return found


def connect(address: str) -> Device:
    """`adb connect host:port`, then hand back the device that answered."""
    try:
        _adb("connect", address)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(_failure_text(exc) or f"adb connect {address} failed") from exc
    for device in devices():
        if device.serial == address and device.online:
            return device
    raise RuntimeError(f"{address} did not come online")


def pair(address: str, code: str) -> None:
    """`adb pair host:port code`: the first-time half of wireless debugging.

    Pairing leaves a key behind; after it, `connect` works until the phone
    forgets the key.
    """
    try:
        _adb("pair", address, code)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(_failure_text(exc) or f"adb pair {address} failed") from exc


def use(serial: str | None = None) -> Device:
    """Choose the device to drive: the named one, $ANDROID_SERIAL, or the only one."""
    global current
    online = [device for device in devices() if device.online]
    wanted = serial or os.environ.get("ANDROID_SERIAL")
    if wanted:
        matches = [device for device in online if device.serial == wanted]
        if not matches:
            raise RuntimeError(f"{wanted} is not online; online: {_serials(online)}")
        chosen = matches[0]
    elif len(online) == 1:
        chosen = online[0]
    elif online:
        raise RuntimeError(f"several devices online, pick one: {_serials(online)}")
    else:
        raise RuntimeError("no device online: connect one with `adb connect host:port`")
    current = chosen
    os.environ["ANDROID_SERIAL"] = chosen.serial
    logger.info("device: %s", chosen)
    return chosen


def run(*args: str | int) -> bytes:
    """One adb command, on the chosen device."""
    if current is None:
        raise RuntimeError("no device chosen: call use() first")
    log.trace(logger, "adb %s", " ".join(map(str, args)))
    return subprocess.run([ADB, "-s", current.serial, *map(str, args)], capture_output=True, check=True).stdout


def shell(*args: str | int) -> str:
    """One shell command on the device, its output decoded."""
    return run("shell", *args).decode()


def screenshot() -> Image.Image:
    """The screen, as a fresh frame."""
    started = time.perf_counter()
    data = run("exec-out", "screencap", "-p")
    if not data:
        raise RuntimeError("adb screencap returned no data")
    image = Image.open(io.BytesIO(data)).convert("RGB")
    logger.debug("screenshot %dx%d in %.0f ms", image.width, image.height, _since(started))
    return image


def wake() -> None:
    """Turn the screen on and dismiss the lock screen."""
    shell("input", "keyevent", "KEYCODE_WAKEUP")
    shell("wm", "dismiss-keyguard")


def tap(x: int, y: int) -> None:
    """Click once at a screen pixel."""
    logger.debug("tap %d,%d", x, y)
    shell("input", "tap", x, y)


def swipe(start: tuple[int, int], end: tuple[int, int], duration_ms: int) -> None:
    """Drag from one pixel to another in `duration_ms`."""
    logger.debug("swipe %s -> %s in %d ms", start, end, duration_ms)
    shell("input", "swipe", *start, *end, duration_ms)


def _adb(*args: str) -> bytes:
    """Commands that concern adb itself, not a chosen device."""
    return subprocess.run([ADB, *args], capture_output=True, check=True).stdout


def _since(started: float) -> float:
    """Milliseconds since `started`, as a `perf_counter` reading."""
    return (time.perf_counter() - started) * 1000


def _serials(found: list[Device]) -> str:
    return ", ".join(device.serial for device in found) or "none"


def _failure_text(error: subprocess.CalledProcessError) -> str:
    """What adb printed about the failure."""
    return (error.stderr or error.stdout or b"").decode().strip()
