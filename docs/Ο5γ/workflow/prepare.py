# SPDX-License-Identifier: MIT
"""Arrange ΚΑΙΡΟΣ Ο5γ for separate, manually described Zenodo records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
IDENTIFIERS = (
    {"ATLAS", "F00", "C00", "V00", "T00", "S01", "S02", "S03", "P17", "P18"}
    | {f"P{i:02d}" for i in range(1, 15)}
)
CREATOR = {"given_names": "Στέφανος Κορνήλιος", "family_name": "Μίτσης Ποιτίδης", "affiliation": "nilware.io"}
CONTRIBUTORS = [
    {"given_names": "Στυλιανός", "family_name": "Ιορδάνης", "latin_name": "Stylianos Iordanis",
     "role": "Other", "contribution": "Συζητήσεις που διαμόρφωσαν τον σχεδιασμό."},
    {"given_names": "Ευστάθιος", "family_name": "Χρυσίδης", "latin_name": "Efstathios Crisidis",
     "role": "Other", "contribution": "Συζητήσεις, χρόνος σε μηχάνημα και μονάδες ChatGPT."},
]
EXTENT = (
    "Ο ΚΑΙΡΟΣ είναι σχεδιασμός για την επεξεργασία ήχου και ομιλίας σε πραγματικό χρόνο. "
    "Η έκδοση Ο5γ ορίζει δύο τροχιές για το kairos, μια υλοποίησή του σε ένα μηχάνημα. "
    "Η πρώτη εξετάζει τον χρονοπρογραμματισμό, τις ασύγχρονες μεταφορές και τη "
    "σελιδοποίηση όταν το σύνολο εργασίας υπερβαίνει τη διαθέσιμη μνήμη. "
    "Η δεύτερη ξεκινά από χρονισμένο κείμενο και χωρίζει τις δοκιμές κενών και "
    "χρονικών φάσεων σε διαδοχικά στάδια. Ο άτλαντας και τα άρθρα συνοδεύονται "
    "από εξισώσεις, συγκριτές και προεγγεγραμμένα κριτήρια. Ο τόμος περιλαμβάνει "
    "τις μελλοντικές ερευνητικές διαδρομές και διακρίνει τα εκτελεσμένα συνθετικά "
    "παραδείγματα από τους στόχους του πρωτοτύπου."
)
ATLAS_ABSTRACT = (
    "Ο άτλαντας του ΚΑΙΡΟΣ Ο5γ παρουσιάζει διαγραμματικά τη σχέση ανάμεσα στον χρόνο, "
    "τη μνήμη, τον έλεγχο της εκροής και τους υπολογιστικούς πόρους. Οι λεζάντες και οι "
    "εξισώσεις ορίζουν τις εισόδους, τις εξόδους και τα όρια ισχύος των προτάσεων. "
    "Ο αναγνώστης μπορεί να συσχετίσει κάθε διάγραμμα με τη μελέτη που το χρησιμοποιεί."
)
ROOT_KEYWORDS = ["μετασχηματιστές", "επεξεργασία σε πραγματικό χρόνο", "χρονοπρογραμματισμός", "διαχείριση μνήμης", "ΚΑΙΡΟΣ"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def describe(row, edition):
    identifier = row["id"]
    if identifier == "VOLUME":
        return "ΚΑΙΡΟΣ Ο5γ", EXTENT, ROOT_KEYWORDS, "Book"
    if identifier == "ATLAS":
        return "ΚΑΙΡΟΣ Ο5γ · Άτλαντας", ATLAS_ABSTRACT, ROOT_KEYWORDS, "Book chapter"
    paper = read_json(edition / "papers" / (identifier + ".json"))
    if row["title"] != paper["title"]:
        raise ValueError(f"Title differs between book and paper: {identifier!r}")
    title = paper["title"]
    abstract = paper["abstract"].strip()
    keywords = paper.get("keywords") or ROOT_KEYWORDS
    return title, abstract, keywords, "Preprint"


def make_records(args):
    edition, book, target = args.edition, args.book, args.output
    manifest = read_json(book / "manifest.json")
    entries = [r for r in manifest["items"] if r["id"] in IDENTIFIERS]
    if len(entries) != len(IDENTIFIERS) or {r["id"] for r in entries} != IDENTIFIERS:
        raise ValueError("Incomplete public record set")
    if entries[0]["id"] != "ATLAS":
        raise ValueError("Atlas must lead the list of independently deposited works")
    entries.append({"id": "VOLUME", "start_page": 1, "end_page": manifest["pages"]})
    target.mkdir(parents=True, exist_ok=True)
    expected_dirs = {f"{i:02d}-{r['id']}" for i, r in enumerate(entries, 1)}
    unexpected_dirs = {p.name for p in target.iterdir() if p.is_dir()} - expected_dirs
    if unexpected_dirs:
        raise ValueError(f"Choose a fresh deposit directory; it contains unrelated folders: {sorted(unexpected_dirs)}")
    register = target / "deposit-order.csv"
    prior = {}
    if register.exists():
        with register.open(newline="", encoding="utf-8-sig") as fh:
            for record in csv.DictReader(fh):
                existing = read_json(target / record["metadata"])
                if existing["version"] != "Ο5γ":
                    raise ValueError("Choose a fresh directory for this edition")
                prior[record["record_id"]] = record["doi"]
    rows = []
    for sequence, row in enumerate(entries, 1):
        identifier = row["id"]
        name = f"{sequence:02d}-{identifier}"
        dirname = target / name
        uploads = dirname / "upload"
        uploads.mkdir(parents=True, exist_ok=True)
        title, abstract, keywords, kind = describe(row, edition)
        if identifier == "VOLUME":
            source = book / "Kairos-O5g.pdf"
            dest = uploads / source.name
        else:
            source = book / "standalone" / (identifier + ".pdf")
            dest = uploads / f"Kairos-O5g-{identifier}.pdf"
        if set(uploads.iterdir()) - {dest}:
            raise ValueError(f"Unexpected extra files in upload directory {uploads}")
        shutil.copyfile(source, dest)
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        record = {
            "record_id": identifier, "title": title, "creator": CREATOR, "contributors": CONTRIBUTORS, "version": "Ο5γ",
            "collection_title": "ΚΑΙΡΟΣ Ο5γ", "description": abstract,
            "keywords": list(dict.fromkeys([*keywords, "ΚΑΙΡΟΣ"])), "resource_type": kind,
            "language": "Ελληνικά", "language_bcp47": "el", "publisher": "Zenodo",
            "license": None, "publication_date": None, "doi": None, "related_works": [],
            "volume_pages": [row["start_page"], row["end_page"]],
            "upload_file": dest.relative_to(dirname).as_posix(), "sha256": sha,
        }
        metadata = dirname / "metadata.json"
        metadata.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        rows.append({
            "order": sequence, "record_id": identifier, "title": title, "resource_type": kind,
            "file": dest.relative_to(target).as_posix(), "metadata": metadata.relative_to(target).as_posix(),
            "sha256": sha, "doi": prior.get(identifier, ""),
        })
    with register.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(HERE / "link_records.py", target / "link_records.py")
    shutil.copyfile(HERE / "README.md", target / "README.md")
    subprocess.run([sys.executable, "-B", str(target / "link_records.py")], check=True)
    print(f"{len(rows) - 1} individual deposits and one volume, {manifest['pages']} pages")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edition", type=Path, default=HERE.parent / "book/edition")
    p.add_argument("--book", type=Path, default=HERE.parent / "book/output")
    p.add_argument("--output", type=Path, default=HERE / "output")
    make_records(p.parse_args())
