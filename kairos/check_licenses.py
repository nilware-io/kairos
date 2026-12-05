# SPDX-License-Identifier: MIT
"""Licence check for kairos/ (local stand-in for the CI check).

1. Every hand-written file carries an SPDX MIT header (generated run data
   under runs/ is exempt: CSV and JSON have no comment syntax).
2. Every distribution installed in the environment is classified:
     permissive   every declared component is Apache / MIT / BSD
     accepted     named exception, decided by Στεφ (see LICENSES.md)
     copyleft     GPL / LGPL / MPL: accepted for the prototype phase, listed
     substrate    proprietary NVIDIA/CUDA, not distributed with our code
     UNDECIDED    anything else, or nothing declared -> exit code 1

Run: python check_licenses.py [--markdown]
"""

import re
import sys
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "runs", "__pycache__"}

# Whitelist: every component of the declared licence must be one of these.
PERMISSIVE = re.compile(
    r"^(apache(-2\.0| 2\.0| software license| license 2\.0| 2\.0 license)?"
    r"|mit(-0| license)?|bsd(-[23]-clause)?( license)?|[23]-clause bsd license"
    r"|bsd 3-clause( license)?|new bsd license)$", re.I)
# Copyleft is accepted for the prototype phase and listed (Στεφ, 2026-12-01):
# GPL, LGPL and MPL only, matched as whole licence names (not substrings, so
# "Simplified BSD" or "implied" do not match, and AGPL/SSPL stay UNDECIDED).
COPYLEFT = re.compile(
    r"^(l?gpl|mpl)(-?v?[0-9.]+)?(-only|-or-later|\+)?( with .*)?$"
    r"|^gnu (lesser |library )?general public license( v?[0-9.]+)?( or later)?( \(.*)?$"
    r"|^mozilla public license( [0-9.]+)?( \(.*)?$", re.I)

# Other licences accepted by name (Στεφ, 2026-12-01).
ACCEPTED = {
    "torch": "BSD-3-Clause με τμήματα BSL-1.0, ISC, Zlib, Apache-2.0 WITH LLVM-exception· "
             "το πακέτο φέρει libgomp (GPL-3.0-or-later WITH GCC-exception-3.1)",
    "numpy": "BSD-3-Clause με τμήματα 0BSD, Zlib, CC0-1.0· το πακέτο φέρει libgfortran "
             "(GPL-3.0-or-later WITH GCC-exception-3.1)",
    "typing-extensions": "PSF-2.0",
    "regex": "Apache-2.0 AND CNRI-Python",
    "shellingham": "ISC",
    "jams": "ISC (Υ7Α Σ0 (ε), εξάρτηση του scaper· η ISC είναι στις αποδεκτές του Στεφ, 1/12/2026)",
    "scipy": "BSD-3-Clause (κείμενο στα μεταδεδομένα)· το πακέτο φέρει OpenBLAS/LAPACK (BSD-3-Clause), "
             "libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) και libquadmath (LGPL-2.1-or-later)",
}
# Proprietary NVIDIA/CUDA packages: substrate, never distributed with our code.
SUBSTRATE = re.compile(r"^(nvidia-.*|cuda-toolkit|cuda-bindings|cuda-pathfinder)$", re.I)


def spdx_failures():
    bad = []
    for path in sorted(HERE.rglob("*")):
        if path.is_dir() or SKIP_DIRS & set(path.relative_to(HERE).parts):
            continue
        head = path.read_text(encoding="utf-8", errors="replace").splitlines()[:5]
        if not any("SPDX-License-Identifier: MIT" in line for line in head):
            bad.append(str(path.relative_to(HERE)))
    return bad


def declared(dist):
    m = dist.metadata
    parts = [m.get("License-Expression") or ""]
    lic = m.get("License") or ""
    parts.append(lic.splitlines()[0][:80] if lic.strip() else "")
    parts += [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License ::")]
    return "; ".join(dict.fromkeys(p for p in parts if p)) or "καμία δηλωμένη"


def classify(name, licence):
    if SUBSTRATE.match(name):
        return "substrate"
    if name in ACCEPTED:
        return "accepted"
    parts = [p.strip(" ()") for p in re.split(r"\bAND\b|\bOR\b|[;,]", licence)]
    parts = [p for p in parts if p]
    if parts and all(PERMISSIVE.match(p) for p in parts):
        return "permissive"
    if parts and all(PERMISSIVE.match(p) or COPYLEFT.match(p) for p in parts) \
            and any(COPYLEFT.match(p) for p in parts):
        return "copyleft"
    return "UNDECIDED"


def main():
    rows = []
    for dist in metadata.distributions():
        name = dist.metadata["Name"].lower().replace("_", "-")
        licence = declared(dist)
        rows.append((name, dist.version, licence, classify(name, licence)))
    rows = sorted(set(rows))
    if "--markdown" in sys.argv:
        print("<!-- SPDX-License-Identifier: MIT -->")
        print("# Εξαρτήσεις του περιβάλλοντος\n")
        print("Παράγεται από το `check_licenses.py --markdown`. Η άδεια είναι όπως τη δηλώνουν τα "
              "μεταδεδομένα του εγκατεστημένου πακέτου· ο σύνδεσμος ελέγχου είναι η σελίδα του στο PyPI.\n")
        print("| Πακέτο | Έκδοση | Δηλωμένη άδεια | Κατάταξη | Έλεγχος |")
        print("|---|---|---|---|---|")
        for name, version, licence, kind in rows:
            print(f"| {name} | {version} | {licence} | {kind} | https://pypi.org/project/{name}/{version}/ |")
    else:
        for name, version, licence, kind in rows:
            print(f"{kind:10} {name} {version}: {licence}")
    undecided = [r[0] for r in rows if r[3] == "UNDECIDED"]
    missing = spdx_failures()
    if missing:
        print("χωρίς κεφαλίδα SPDX:", ", ".join(missing), file=sys.stderr)
    if undecided:
        print("χωρίς απόφαση:", ", ".join(undecided), file=sys.stderr)
    sys.exit(1 if missing or undecided else 0)


if __name__ == "__main__":
    main()
