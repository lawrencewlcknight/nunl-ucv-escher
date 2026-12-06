"""Exercise public APT metadata permissions with private experiment outputs."""
import importlib.util
from pathlib import Path
import shlex
import stat
import subprocess


def runtime():
    path = Path(__file__).resolve().parents[1] / "tools/batch_runtime.py"
    spec = importlib.util.spec_from_file_location("batch_runtime_permissions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_google_apt_metadata_is_readable_under_private_umask(tmp_path):
    script = runtime().bootstrap(["python", "worker.py"], "gs://test/output", "0" * 64)
    start = script.index("curl --fail --retry 3 https://packages.cloud.google.com/apt/doc/apt-key.gpg")
    end = script.index("\napt-get -o APT::Update::Error-Mode=any", start)
    keyring = tmp_path / "cloud.google.gpg"
    sources = tmp_path / "google-cloud-sdk.list"
    setup = script[start:end].replace("/usr/share/keyrings/cloud.google.gpg", str(keyring))
    setup = setup.replace("/etc/apt/sources.list.d/google-cloud-sdk.list", str(sources))
    # Avoid network or host APT mutations while exercising the generated shell
    # and real filesystem modes. Model GnuPG's root-only output explicitly.
    harness = "\n".join([
        "set -euo pipefail", "umask 077",
        "curl() { printf 'public key fixture'; }",
        'gpg() { test "$1" = --dearmor; test "$2" = -o; cat > "$3"; chmod 0600 "$3"; }',
        setup,
        "printf 'private fixture' > " + shlex.quote(str(tmp_path / "private-result.json")),
    ])
    subprocess.run(["bash", "-c", harness], check=True)
    assert stat.S_IMODE(keyring.stat().st_mode) == 0o644
    assert stat.S_IMODE(sources.stat().st_mode) == 0o644
    assert stat.S_IMODE((tmp_path / "private-result.json").stat().st_mode) == 0o600
    assert keyring.read_text() == "public key fixture"
    assert f"signed-by={keyring}" in sources.read_text()
    assert "trusted=yes" not in sources.read_text()
