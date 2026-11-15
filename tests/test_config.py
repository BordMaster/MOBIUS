import json

from mobius.config import loadConfig


def testDefaults(tmp_path):
    config = loadConfig(localPath=tmp_path / "missing.json")
    assert config["oakt"]["ip"] == "169.254.1.222"
    assert config["oak4"]["ip"] is None
    assert config["mid40"]["sensorIp"] == "192.168.1.67"
    assert config["mid40"]["hostIp"] == "192.168.1.230"


def testLocalOverridesOnlyWhatItNames(tmp_path):
    localPath = tmp_path / "local.json"
    localPath.write_text(json.dumps({"oak4": {"ip": "169.254.7.7"}, "mid40": {"hostIp": "192.168.1.50"}}))
    config = loadConfig(localPath=localPath)
    assert config["oak4"]["ip"] == "169.254.7.7"
    assert config["mid40"]["hostIp"] == "192.168.1.50"
    assert config["mid40"]["sensorIp"] == "192.168.1.67"
    assert config["oakt"]["ip"] == "169.254.1.222"
