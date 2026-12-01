# SPDX-License-Identifier: MIT
"""Refresh local deposit sheets from the author's register. No network access."""
import csv
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
DOI = re.compile(r"10\.\d{4,9}/[^\s]+", re.IGNORECASE)
TYPES = {"Preprint": "Προδημοσίευση", "Book chapter": "Κεφάλαιο βιβλίου", "Book": "Βιβλίο"}


def parse_doi(text):
    bare = re.sub(r"^https?://(?:dx\.)?doi\.org/|^doi:\s*", "", text.strip(), flags=re.I)
    if bare and not DOI.fullmatch(bare):
        raise ValueError(f"Μη αναγνωρίσιμη μορφή DOI: {text!r}")
    return bare


def record_sheet(record):
    creator = record["creator"]
    start, end = record["volume_pages"]
    lines = [
        f"# {record['title']}", "",
        f"Ανέβασε το αρχείο `{record['upload_file']}`.",
        "", "## Στοιχεία εγγραφής", "",
        "| Πεδίο | Τιμή |", "|---|---|",
        f"| Τίτλος | {record['title']} |",
        f"| Είδος | {TYPES[record['resource_type']]} ({record['resource_type']}) |",
        f"| Επώνυμο δημιουργού | {creator['family_name']} |",
        f"| Ονόματα δημιουργού | {creator['given_names']} |",
        f"| Ερευνητική ομάδα | {creator['affiliation']} |",
        f"| Τόμος αναφοράς | {record['collection_title']} |",
        f"| Έκδοση | {record['version']} |",
        f"| Γλώσσα | {record['language']} |",
        f"| Εκδότης αποθετηρίου | {record['publisher']} |",
        f"| Λέξεις-κλειδιά | {', '.join(record['keywords'])} |",
        f"| Σελίδες ενιαίου τόμου | {start}–{end} |",
        "| Ημερομηνία δημοσίευσης | Συμπληρώνεται με την πραγματική ημερομηνία πρώτης δημοσίευσης της συγκεκριμένης έκδοσης. |",
        "| Άδεια δημοσιεύματος | Επιλέγεται από τον συγγραφέα κατά την ανάρτηση. |",
        f"| DOI της συγκεκριμένης έκδοσης | {record['doi'] or 'Συμπληρώνεται από την εγγραφή στο Zenodo.'} |",
        "", "## Συντελεστές", "",
        "| Επώνυμο | Όνομα | Λατινική γραφή | Ρόλος στο Zenodo | Συμβολή |",
        "|---|---|---|---|---|",
    ]
    for person in record["contributors"]:
        lines.append(
            f"| {person['family_name']} | {person['given_names']} | {person['latin_name']} "
            f"| {person['role']} | {person['contribution']} |"
        )
    lines.extend(["", "## Περίληψη προς αντιγραφή", "", record["description"], "",
                  "## Συναφή έργα", ""])
    if record["related_works"]:
        for work in record["related_works"]:
            relation = "Περιλαμβάνει" if work["relation"] == "HasPart" else "Αποτελεί μέρος του"
            lines.append(f"- {relation} ({work['relation']}) · {work['record_id']} · {work['identifier']}")
    else:
        lines.append("Οι σχέσεις συμπληρώνονται με τα αναγνωριστικά έκδοσης που εκδίδει το Zenodo. Η σειρά βρίσκεται στο deposit-order.csv.")
    return "\n".join(lines) + "\n"


def regenerate(root=HERE):
    root = Path(root)
    with (root / "deposit-order.csv").open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or rows[-1]["record_id"] != "VOLUME" or len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("Το μητρώο χρειάζεται μία γραμμή ανά έργο και τον τόμο τελευταίο.")
    dois = {r["record_id"]: parse_doi(r["doi"]) for r in rows}
    assigned = [doi.casefold() for doi in dois.values() if doi]
    if len(assigned) != len(set(assigned)):
        raise ValueError("Ο ίδιος DOI έχει δοθεί σε διαφορετικά έργα.")
    relations = []
    for row in rows:
        key = row["record_id"]
        path = root / row["metadata"]
        record = json.loads(path.read_text(encoding="utf8"))
        if key != record["record_id"]:
            raise ValueError("Η γραμμή του μητρώου αντιστοιχεί σε άλλο έργο.")
        children = key == "VOLUME"
        targets = [r["record_id"] for r in rows[:-1]] if children else ["VOLUME"]
        relation = "HasPart" if children else "IsPartOf"
        works = [
            {"record_id": t, "relation": relation, "scheme": "DOI", "identifier": dois[t]}
            for t in targets if dois[t]
        ]
        record.update(doi=dois[key] or None, related_works=works)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        (path.parent / "fields.md").write_text(record_sheet(record), encoding="utf8")
        relations += [dict(source=key, **w) for w in works]
    with (root / "relations.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["source", "record_id", "relation", "scheme", "identifier"])
        writer.writeheader()
        writer.writerows(relations)
    print(f"{len(rows)} records; {len(assigned)} assigned DOI values; {len(relations)} relation rows.")


if __name__ == "__main__":
    regenerate()
