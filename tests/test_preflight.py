import importlib.util
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from fake_mid40 import FakeMid40, freePorts
from mobius.config import loadConfig
from mobius.sources import mid40

REPO_DIR = Path(__file__).resolve().parents[1]

# No sensors here. The sensor checks are run against the fake Mid-40 and made-up discovery
# results; what they print with a real sensor attached has not been seen.


def loadPreflight():
    spec = importlib.util.spec_from_file_location("preflight", REPO_DIR / "tools" / "preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lines(capsys):
    return [line for line in capsys.readouterr().out.splitlines() if line]


def makeConfig(tmp_path):
    config = loadConfig(localPath=None)
    config["recordingsDir"] = str(tmp_path / "recordings")
    return config


def testACheckThatThrowsBecomesAFailLine(capsys):
    pre = loadPreflight()
    report = pre.Report()

    def broken(report):
        raise OSError("adapter vanished")
    assert report.run("network", broken) is None
    assert lines(capsys) == ["FAIL  network: the check itself failed (OSError: adapter vanished)"]
    assert report.counts == {"PASS": 0, "WARN": 0, "FAIL": 1}


def testPythonPackagesAndConfig(capsys):
    pre = loadPreflight()
    report = pre.Report()
    pre.checkPython(report)
    pre.checkPackages(report)
    config = pre.checkConfig(report)
    out = lines(capsys)
    assert out[0].startswith("PASS  python: 3.") and out[1].split("  ")[1].startswith("venv:")
    assert any(line.startswith("PASS  numpy and opencv:") for line in out)
    assert any(line.split("  ")[1].startswith("depthai:") for line in out)
    assert out[-1].startswith("PASS  config: default.json") and "tracker" in config


def testRecordingsDir(tmp_path, monkeypatch, capsys):
    pre = loadPreflight()
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(name, raising=False)
    report = pre.Report()
    pre.checkRecordings(report, makeConfig(tmp_path))
    out = lines(capsys)
    assert out[0] == f"PASS  recordingsDir: {tmp_path / 'recordings'} is writable"
    assert "GB free there" in out[1] and out[2] == "PASS  OneDrive: recordingsDir is not in a OneDrive folder"
    assert list((tmp_path / "recordings").iterdir()) == []

    monkeypatch.setenv("OneDrive", str(tmp_path))
    pre.checkRecordings(report, makeConfig(tmp_path))
    assert lines(capsys)[2].startswith(f"WARN  OneDrive: {tmp_path / 'recordings'} is inside a OneDrive folder")
    monkeypatch.delenv("OneDrive")
    assert pre.inOneDrive(tmp_path / "OneDrive - School" / "MOBIUS" / "data")

    blocked = tmp_path / "a_file"
    blocked.write_text("x")
    pre.checkRecordings(report, {"recordingsDir": str(blocked / "recordings")})
    assert lines(capsys)[0].startswith("FAIL  recordingsDir:")

    monkeypatch.setattr(pre.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e9))
    pre.checkRecordings(report, makeConfig(tmp_path))
    assert lines(capsys)[1].startswith("FAIL  disk space: 1 GB free")


def testNetworkLines(tmp_path, monkeypatch, capsys):
    pre = loadPreflight()
    config = makeConfig(tmp_path)
    cases = [
        (["10.0.0.21", "169.254.1.10", "192.168.1.230"], [], ["PASS", "PASS", "PASS"]),
        (["10.0.0.21"], ["Ethernet"], ["PASS", "FAIL", "FAIL"]),
        (["169.254.190.140", "192.168.1.50"], [], ["PASS", "PASS", "WARN"]),
        ([], ["Ethernet"], ["FAIL", "FAIL", "FAIL"]),
    ]
    for addresses, unplugged, levels in cases:
        monkeypatch.setattr(pre, "localAddresses", lambda: (addresses, unplugged))
        pre.checkNetwork(pre.Report(), config, ["oakt", "oak4", "mid40"])
        out = lines(capsys)
        assert [line[:4] for line in out] == levels
        assert out[1].split("  ")[1].startswith("OAK network:") and out[2].split("  ")[1].startswith("Mid-40 network:")
    assert "Adapters with no cable or no link: Ethernet." in out[1] and "--hostIp" not in out[2]
    monkeypatch.setattr(pre, "localAddresses", lambda: (["192.168.1.50"], []))
    pre.checkNetwork(pre.Report(), config, ["mid40"])
    out = lines(capsys)
    assert len(out) == 2 and "pass --hostIp 192.168.1.50" in out[1]
    pre.checkNetwork(pre.Report(), config, ["oak4"])
    assert [line[:4] for line in lines(capsys)] == ["PASS", "FAIL"]


def testLocalAddressesOnThisMachine():
    addresses, unplugged = loadPreflight().localAddresses()
    assert isinstance(unplugged, list) and all(a.count(".") == 3 and not a.startswith("127.") for a in addresses)


def testMid40Check(tmp_path, monkeypatch, capsys):
    pre = loadPreflight()
    config = makeConfig(tmp_path)
    port = freePorts(1)[0]
    monkeypatch.setattr(mid40, "PORTS", {**mid40.PORTS, "broadcast": port})

    pre.checkMid40(pre.Report(), config, 0.3)
    assert lines(capsys)[0].startswith(f"FAIL  Mid-40: no broadcast heard on UDP {port} in 0 s: check power")

    fake = FakeMid40(broadcastPort=port)
    try:
        pre.checkMid40(pre.Report(), {**config, "mid40": {**config["mid40"], "sensorIp": "127.0.0.1"}}, 3.0)
        assert lines(capsys) == ["PASS  Mid-40: heard the Mid-40 at 127.0.0.1 (broadcast code 0TFDFAKE0000001)"]
        pre.checkMid40(pre.Report(), config, 3.0)
        assert lines(capsys)[0].startswith("WARN  Mid-40: heard a Mid-40 at 127.0.0.1, but the config says sensorIp 192.168.1.67")
    finally:
        fake.close()

    holder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    holder.bind(("", port))
    try:
        pre.checkMid40(pre.Report(), config, 0.3)
        out = lines(capsys)[0]
        assert out.startswith(f"FAIL  Mid-40: could not listen for the sensor on UDP {port}") and "Close Livox Viewer" in out
    finally:
        holder.close()


def device(name, platform, state="X_LINK_BOOTLOADER"):
    return SimpleNamespace(name=name, platform=platform, state=f"XLinkDeviceState.{state}")


def testOakChecks(tmp_path, monkeypatch, capsys):
    dai = pytest.importorskip("depthai")
    from mobius.sources import oak4
    pre = loadPreflight()
    config = makeConfig(tmp_path)
    rvc2, rvc4 = dai.XLinkPlatform.X_LINK_MYRIAD_X, dai.XLinkPlatform.X_LINK_RVC4
    found = []
    monkeypatch.setattr(pre, "discoverOaks", lambda wanted: found)
    monkeypatch.setattr(pre, "ping", lambda ip: False)
    monkeypatch.setattr(oak4, "localModels", lambda settings: [])

    pre.checkOakt(pre.Report(), config)
    pre.checkOak4(pre.Report(), config)
    out = lines(capsys)
    assert out[0].startswith("FAIL  OAK-T: no answer at 169.254.1.222: check PoE power")
    assert out[1].startswith("FAIL  OAK 4: not found by discovery")
    assert out[2].startswith("WARN  OAK 4 model: no model archive on this PC that loads. Run python tools/run_oak4.py --fetchModel")

    found[:] = [device("169.254.1.222", rvc2), device("169.254.33.7", rvc4, "X_LINK_GATE")]
    pre.checkOakt(pre.Report(), config)
    pre.checkOak4(pre.Report(), config)
    out = lines(capsys)
    assert out[0] == "PASS  OAK-T: found at 169.254.1.222 (X_LINK_MYRIAD_X, X_LINK_BOOTLOADER)"
    assert out[1] == "PASS  OAK 4: found by discovery at 169.254.33.7 (X_LINK_GATE)"

    pre.checkOak4(pre.Report(), {**config, "oak4": {**config["oak4"], "ip": "169.254.9.9"}})
    assert lines(capsys)[0].startswith("WARN  OAK 4: found at 169.254.33.7, but the config says oak4.ip 169.254.9.9")

    found[:] = [device("169.254.1.50", rvc2), device("169.254.33.7", rvc4)]
    pre.checkOakt(pre.Report(), config)
    assert lines(capsys)[0].startswith("FAIL  OAK-T: nothing at 169.254.1.222, but depthai sees a camera at 169.254.1.50.")
    monkeypatch.setattr(pre, "ping", lambda ip: True)
    pre.checkOakt(pre.Report(), config)
    assert lines(capsys)[0].startswith("WARN  OAK-T: 169.254.1.222 answers ping but depthai does not list it")


def testPcOnlyRunEndsWithACount(tmp_path, monkeypatch, capsys):
    pre = loadPreflight()
    import mobius.config
    monkeypatch.setattr(mobius.config, "loadConfig", lambda *args, **kwargs: makeConfig(tmp_path))
    monkeypatch.setattr(sys, "argv", ["preflight", "--noSensors"])
    with pytest.raises(SystemExit) as stopped:
        pre.main()
    out = lines(capsys)
    assert out[-1].endswith("failed") and all(line[:4] in ("PASS", "WARN", "FAIL") for line in out[:-1])
    assert not any("network" in line or "OAK" in line or "Mid-40" in line for line in out)
    assert stopped.value.code == (1 if any(line.startswith("FAIL") for line in out) else 0)
