"""Read-only, independent checks of the assembled Greek edition and deposit set."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

import pypdfium2 as pdfium
from PIL import Image, ImageDraw
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ACK_GR = "Ο σχεδιασμός ΚΑΙΡΟΣ διαμορφώθηκε μέσα από συζητήσεις με τον Στυλιανό Ιορδάνη και τον Ευστάθιο Χρυσίδη. Ευχαριστώ τον Ευστάθιο Χρυσίδη και για τον χρόνο σε μηχάνημα και τις μονάδες ChatGPT που διέθεσε στη δουλειά. Τα λάθη που έμειναν είναι δικά μου."
ACK_EN = "The ΚΑΙΡΟΣ design was shaped through conversations with Stylianos Iordanis and Efstathios Crisidis. I also thank Efstathios Crisidis for providing machine time and ChatGPT credits for this work. Any remaining errors are my own."
DISC = "Στη σύνταξη, στον έλεγχο και στην κριτική του τόμου χρησιμοποιήθηκαν γλωσσικά μοντέλα: το Claude (Anthropic), το ChatGPT (OpenAI) και το Gemini (Google). Ο σχεδιασμός, οι αποφάσεις και η ευθύνη ανήκουν στον συγγραφέα."
AUTHOR = "Στέφανος Κορνήλιος Μίτσης Ποιτίδης"
PROTOCOL = ("Υπόθεση", "Πρόβλημα", "Ελάχιστη υλοποίηση", "Σημείο αναφοράς",
            "Δεδομένα/φορτίο", "Μεταβλητές", "Μετρήσεις", "Αναμενόμενο", "Επιτυχία",
            "Διάψευση", "Αφαίρεση", "Κόστος", "Κατάσταση", "Παρενέργειες", "Τι δεν αγγίζει")


def norm(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", value).replace("\u00ad", ""))


def check_credits(pages, label):
    text = norm("\n".join(pages))
    assert norm("Efstathios Chrysidis") not in text and norm("Stathis Chrysidis") not in text and norm("τον Στάθη Χρυσίδη") not in text, label
    for quote in (ACK_GR, ACK_EN, DISC):
        assert text.count(norm(quote)) == 1, (label, quote[:50])
    for heading in ("Ευχαριστίες", "Acknowledgements", "Χρήση τεχνητής νοημοσύνης", "Συμβολές στη σύνταξη και την κριτική"):
        assert norm(heading) in text, (label, heading)


def page_target(doc, dest):
    if isinstance(dest, str):
        assert dest in doc.named_destinations, dest
        number = doc.get_destination_page_number(doc.named_destinations[dest])
    else:
        target = dest[0]
        if hasattr(target, "get_object"):
            target = target.get_object()
        number = doc.get_page_number(target) if not isinstance(target, int) else int(target)
    assert number is not None and 0 <= number < len(doc.pages), (dest, number)
    return number + 1


def public_links(doc):
    internal = []
    links = set()
    actions = {"/URI", "/GoTo"}
    for index, page in enumerate(doc.pages, 1):
        for item in page.get("/Annots", []):
            annotation = item.get_object()
            if "/Dest" in annotation:
                internal.append((index, page_target(doc, annotation["/Dest"])))
            if "/A" in annotation:
                action = annotation["/A"].get_object()
                assert action["/S"] in actions, (index, str(action)[:300])
                if action["/S"] == "/GoTo":
                    internal.append((index, page_target(doc, action["/D"])))
                else:
                    uri = str(action["/URI"])
                    parsed = urlsplit(uri)
                    assert parsed.scheme in {"http", "https", "mailto"}, (index, uri)
                    if parsed.scheme in {"http", "https"}:
                        assert parsed.netloc, (index, uri)
                    assert "chatgpt.com/library" not in uri.lower(), (index, uri)
                    links.add(uri)
    return internal, sorted(links)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit_book(out, edition):
    manifest = read_json(out / "manifest.json")
    spans = {p["id"]: (p["start_page"], p["end_page"]) for p in manifest["items"]}
    book = PdfReader(out / "Kairos-O5g.pdf")
    assert len(book.pages) == manifest["pages"]
    assert book.page_labels == list(map(str, range(1, len(book.pages) + 1)))
    assert list(spans.values())[0][0] == 1 and list(spans.values())[-1][1] == len(book.pages)
    for previous, following in zip(spans.values(), list(spans.values())[1:]):
        assert previous[1] + 1 == following[0]
    pages = [p.extract_text() for p in book.pages]
    assert "Ο5γ" in pages[0] and norm("Περιεχόμενα") in norm(pages[1])
    assert all(p.strip().endswith(str(i)) for i, p in enumerate(pages, 1)), "physical folios"
    assert "chatgpt.com/library" not in norm("".join(pages)).lower()
    a, b = spans["ACK"]
    check_credits(pages[a - 1:b], "volume credits")
    refs, urls = public_links(book)
    toc_start = manifest["toc_start"]
    toc_end = toc_start + manifest["toc_pages"] - 1
    toc_links = [target for origin, target in refs if toc_start <= origin <= toc_end]
    required = {start for start, end in spans.values()}
    required.update(f["start_page"] for f in manifest["figures"])
    assert required <= set(toc_links), sorted(required - set(toc_links))
    for pid, (start, end) in spans.items():
        pdf = PdfReader(out / "parts" / f"{pid}.pdf")
        expected = pages[start - 1:end]
        assert pdf.page_labels == list(map(str, range(start, end + 1))), (pid, pdf.page_labels)
        assert [norm(p.extract_text()) for p in pdf.pages] == [norm(p) for p in expected], pid
    submissions = sorted((out / "standalone").glob("*.pdf"))
    expected_ids = {"ATLAS", "F00", "C00", "V00", "T00", "S01", "S02", "S03"}
    expected_ids.update(f"P{i:02}" for i in (*range(1,15), *range(17,19)))
    found = {p.stem for p in submissions}
    assert expected_ids == found, (expected_ids - found, found - expected_ids)
    assert list(spans).index("K00") < list(spans).index("F00")
    assert "ΑλλαγέςΟ5β→Ο5γ" in norm(pages[-1])
    assert "FUTURE" in spans and "P26" not in spans, list(spans)
    assert all(f"P{n}" in spans for n in range(19,26))
    count_uris = 0
    count_inner = 0
    for path in submissions:
        pdf = PdfReader(path)
        texts = [p.extract_text() for p in pdf.pages]
        check_credits(texts, path.stem)
        assert "Ο5γ" in "".join(texts), path.stem
        assert norm(AUTHOR) in norm("".join(texts)), path.stem
        assert "chatgpt.com/library" not in norm("".join(texts)).lower(), path.stem
        if path.stem != "ATLAS":
            grade = 2 if path.stem == "V00" else 1
            body = norm("".join(texts[:-1])).casefold()
            assert any(norm(x).casefold() in body for x in (f"Κατάσταση {grade}", f"Βαθμός {grade}",
                       f"Κατάσταση. {grade}", f"Βαθμό {grade}")), (path.stem, grade)
        if path.stem != "ATLAS":
            pid = path.stem
            doc = read_json(edition / "papers" / f"{pid}.json")
            appendix = [s for s in doc["sections"] if s["title"] == "Πειραματικό παράρτημα"]
            assert len(appendix) == 1 and len(appendix[0]["paragraphs"]) == 15, pid
            for name, line in zip(PROTOCOL, appendix[0]["paragraphs"]):
                assert line.startswith(name + "."), (pid, name)
                assert norm(name + ".").casefold() in body, (pid, name)
                # Inline mathematics is vector artwork. Text extraction retains the
                # surrounding prose, which can also span page headers and footers.
                words = re.findall(r"[\u0370-\u03ff\u1f00-\u1fff]{4,}", line[len(name)+1:])
                pos = 0
                for word in words:
                    fragment = norm(word).casefold()
                    start = body.find(fragment, pos)
                    assert start >= 0, (pid, name, word)
                    pos = start + len(fragment)
        inside, outside = public_links(pdf)
        count_uris += len(outside)
        count_inner += len(inside)
        if path.stem in spans:
            start, end = spans[path.stem]
            w = [norm(t) for t in texts]
            # The upload adds author declarations; the numbered research pages stay in order.
            reference = [norm(t) for t in pages[start-1:end]]
            offset = next((n for n, t in enumerate(w) if t == reference[0]), None)
            assert offset is not None and w[offset:offset + len(reference)] == reference, path.stem
    report = dict(physical_pages=len(pages), parts=len(spans), diagrams=len(manifest["figures"]),
                  standalone_records=len(submissions), toc_annotation_count=len(toc_links),
                  all_toc_targets_covered=True, volume_internal_annotations=len(refs),
                  unique_volume_external_urls=len(urls), solo_internal_annotations=count_inner,
                  solo_external_url_counts_by_article_summed=count_uris,
                  exact_credits_checked_in=sorted(found) + ["VOLUME"],
                  volume_sha256=digest(out / "Kairos-O5g.pdf"))
    return report, sorted(found), manifest


def audit_records(base, out, required):
    with (base / "deposit-order.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["order"]) for r in rows] == list(range(1, len(rows)+1))
    assert rows[-1]["record_id"] == "VOLUME"
    assert set(r["record_id"] for r in rows[:-1]) == set(required)
    checked = []
    for row in rows:
        rid = row["record_id"]
        path = base / row["file"]
        meta = base / row["metadata"]
        assert path.resolve().is_relative_to(base.resolve()) and meta.is_file(), rid
        assert sorted(p.name for p in path.parent.iterdir()) == [path.name], path
        assert path.parent.name == "upload" and path.suffix == ".pdf", rid
        template = out / ("Kairos-O5g.pdf" if rid == "VOLUME" else f"standalone/{rid}.pdf")
        assert row["sha256"] == digest(path) == digest(template), rid
        assert not row["doi"].strip(), rid
        metadata = read_json(meta)
        assert row["title"] == metadata["title"] and metadata["record_id"] == rid
        assert metadata["doi"] is None, rid
        assert metadata["publication_date"] is None and metadata["related_works"] == [], rid
        assert metadata["language_bcp47"] == "el" and metadata["version"] == "Ο5γ"
        creator = metadata["creator"]
        assert creator["given_names"] + " " + creator["family_name"] == AUTHOR
        assert creator.get("affiliation") == "nilware.io" and "@" not in str(creator)
        checked.append(rid)
    return dict(ordered_records=checked, hash_and_public_files_verified=len(checked))


def preview(out, manifest, save):
    spans = {p["id"]: p["start_page"] for p in manifest["items"]}
    picks = [1,2,spans["ACK"],len(PdfReader(out / "Kairos-O5g.pdf").pages)]
    picks += [x["start_page"] for x in manifest["figures"] if x["id"] not in {
        *(f"{i:02}" for i in range(1, 25)), *(f"N{i:02}" for i in range(1, 20))}]
    picks += [v for k, v in spans.items() if re.fullmatch(r"P(?:19|[2-9][0-9])", k)]
    picks += [spans["SRC"]] if "SRC" in spans else []
    chosen = sorted(set(picks))
    thumb_width = 292
    h = 442
    sheet = Image.new("RGB", (thumb_width * 3, h * ((len(chosen)+2)//3)), "#e1e5e8")
    with pdfium.PdfDocument(out / "Kairos-O5g.pdf") as pdf:
        for n, pn in enumerate(chosen):
            pg = pdf[pn-1]
            bmp = pg.render(scale=0.47)
            img = bmp.to_pil().convert("RGB")
            x, y = n % 3 * thumb_width + 4, n // 3 * h + 4
            sheet.paste(img, (x,y))
            ImageDraw.Draw(sheet).text((x,y+400), str(pn), fill="black")
            bmp.close()
            pg.close()
    sheet.save(save)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, default=ROOT / "book/output")
    parser.add_argument("--edition", type=Path, default=ROOT / "book/edition")
    parser.add_argument("--records", type=Path, default=ROOT / "records/output")
    parser.add_argument("--report", type=Path, default=HERE / "report.json")
    parser.add_argument("--book-only", action="store_true")
    args = parser.parse_args()
    report, ids, manifest = audit_book(args.book, args.edition)
    if not args.book_only:
        report["record_checks"] = audit_records(args.records, args.book, ids)
    preview(args.book, manifest, HERE / "review.png")
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
