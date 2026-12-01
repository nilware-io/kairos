"""Verify the original delivered files against the package SHA-256 manifest."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "metadata/package-files.json").read_text(encoding="utf-8"))
missing_or_changed = []
for name, recorded in manifest["files"].items():
    path = root / name
    if not path.is_file() or path.stat().st_size != recorded["bytes"]:
        missing_or_changed.append(name)
        continue
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != recorded["sha256"]:
        missing_or_changed.append(name)
if missing_or_changed:
    raise SystemExit("Missing or modified files:\n" + "\n".join(missing_or_changed))
print(f"Verified {len(manifest['files'])} files against the SHA-256 manifest.")
