"""Compile and Authenticode-sign the direct Windows installer.

The installer always installs the newest published release, so it is rebuilt
only when its own code changes, never per app release. Publish each build at a
new immutable key (installers/windows/vN/Install-Layered-Human-Windows.exe)
with publish_windows_install.py, then point the website at it.

  python packaging/build_direct_installer.py OUT_DIR --signtool S --dlib D --metadata M
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_signed_snapshot import TIMESTAMP, signature_status
from app.updater import file_sha

CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
NAME = "Install-Layered-Human-Windows.exe"


def build(out, signtool, dlib, metadata, expected_subject="CN=Ethan Prince"):
    if sys.platform != "win32" or not CSC.is_file():
        raise ValueError("Compile the installer on Windows with the .NET Framework compiler")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / NAME
    subprocess.run([str(CSC), "/nologo", "/target:winexe", "/optimize+", f"/out:{target}",
                    f"/win32icon:{ROOT / 'app/resources/icon.ico'}",
                    f"/win32manifest:{ROOT / 'packaging/windows_installer/app.manifest'}",
                    "/r:System.dll", "/r:System.Core.dll", "/r:System.Drawing.dll", "/r:System.Windows.Forms.dll",
                    "/r:System.Web.Extensions.dll", str(ROOT / "packaging/direct_installer/DirectInstaller.cs")], check=True)
    subprocess.run([str(signtool), "sign", "/q", "/fd", "SHA256", "/tr", TIMESTAMP, "/td", "SHA256",
                    "/dlib", str(dlib), "/dmdf", str(metadata), str(target)], check=True)
    state, subject = signature_status([target])[str(target)]
    if state != "Valid" or not subject.startswith(expected_subject):
        raise RuntimeError(f"Installer signature is not valid: {state} {subject}")
    record = {"file": NAME, "sha256": file_sha(target), "size": target.stat().st_size, "signer": subject}
    (out / "installer-build.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--signtool", type=Path, required=True)
    parser.add_argument("--dlib", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.out, args.signtool, args.dlib, args.metadata), indent=2))


if __name__ == "__main__":
    main()
