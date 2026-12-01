"""Paginate the Ο5γ atlas and its individual papers with a shared physical page map."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from pypdf.constants import PageLabelStyle
from pypdf.generic import ArrayObject, DictionaryObject, NameObject, NumberObject, TextStringObject
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.platypus import CondPageBreak, Spacer

W, H = A4
SOURCE_TITLE = "Πρωτότυπο του Καιρού · ελληνική απόδοση"
CHANGE_TITLE = "Αλλαγές Ο5β → Ο5γ"


def source_lines(text):
    """Return paragraph styles and the words visibly printed from the Greek reading."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            yield "space", ""
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", stripped)
        if heading:
            stripped = heading.group(2)
            level = len(heading.group(1))
            style = "title" if level == 1 else "heading" if level == 2 else "subheading"
        else:
            style = "body"
        stripped = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", stripped)
        stripped = stripped.replace("**", "").replace("`", "")
        if stripped.startswith("*") and stripped.endswith("*"):
            stripped = stripped[1:-1]
        yield style, stripped


def source_paper(v, package):
    source = package / "prototypo.md"
    named = package / "sources/ΚΑΙΡΟΣ πρωτότυπο (kairos) Ο5γ.μd.md"
    if source.read_bytes() != named.read_bytes():
        raise ValueError("The prototype alias differs from its canonical source.")
    reading = package / "metadata/prototype-greek.md"
    story = []
    for style, line in source_lines(reading.read_text(encoding="utf-8-sig")):
        if style == "space":
            story.append(Spacer(1, 5))
            continue
        if style == "heading":
            story.append(CondPageBreak(45))
        story.append(v.bp.para(line, style))
    v.bp.PaperDoc(v.RAW / "SRC.pdf", "SRC", SOURCE_TITLE).build(story)


def paper_frame(v, c, doc):
    if doc.paper_id == "SRC":
        v.frame(c, "ΚΑΙΡΟΣ / ΠΡΩΤΟΤΥΠΟ · ΕΛΛΗΝΙΚΗ ΑΠΟΔΟΣΗ", "[S2] ΚΑΙΡΟΣ πρωτότυπο (kairos) Ο5γ.μd.md, 01/12/2026", "Πρωτότυπο του Καιρού Ο5γ")
    else:
        v.frame(c, "ΚΑΙΡΟΣ / " + doc.paper_id, "Καιρός Ο5γ · " + doc.paper_id, doc.paper_title)


def changes(v, rows):
    c = canvas.Canvas(str(v.RAW / "CHANGES.pdf"), pagesize=A4)
    v.frame(c, "ΚΑΙΡΟΣ / ΣΗΜΕΙΩΜΑ ΕΚΔΟΣΗΣ", "Καιρός Ο5γ · 1 Δεκεμβρίου 2026")
    y = H - 62
    y -= v.line(c, CHANGE_TITLE, 50, y, W - 100, 23, bold=True) + 25
    for heading, body in rows:
        y -= v.line(c, heading, 50, y, W - 100, 12, bold=True, color=v.ba.TEAL) + 4
        y -= v.line(c, body, 50, y, W - 100, 10.25) + 15
    if y < 43:
        raise ValueError(f"Change log overlaps the footer at {y:.1f} pt.")
    c.save()


def toc(v, items, figures, integrated, path, map_start):
    c = canvas.Canvas(str(path), pagesize=A4)
    links = []
    main_count = None

    def section(title, description, rows, size, gap):
        def start(continuation):
            v.frame(c, "ΚΑΙΡΟΣ / ΠΕΡΙΕΧΟΜΕΝΑ", "Καιρός Ο5γ · " + title)
            header = title + (" · συνέχεια" if continuation else "")
            y = H - 57
            y -= v.line(c, header, 50, y, W - 100, 22, bold=True) + 9
            y -= v.line(c, description, 50, y, W - 100, 9.3) + 15
            return y
        y = start(False)
        for code, label, page in rows:
            left, right, indent = 50, W-50, 47
            text_area = right-left-indent-32
            para, height = v.ba.paragraph(label, width=text_area, size=size, leading=size*1.23)
            advance = max(height, 12) + gap
            if y - advance < 46:
                c.showPage()
                y = start(True)
            c.setFillColor(HexColor(v.ba.TEAL)); c.setFont("DVS-Bold", size-.2)
            c.drawString(left, y-size, code)
            c.drawRightString(right, y-size, str(page))
            para.drawOn(c, left+indent, y-height)
            links.append((c.getPageNumber(), (left, y-max(height,12)-2, right, y+2), page))
            y -= advance
        c.showPage()

    nav = [("", "Άτλαντας διαγραμμάτων και εξισώσεων", 1), ("", f"Χάρτης των {len(figures)} διαγραμμάτων", map_start)]
    for item in items:
        if item["id"] == "K00":
            nav.append(("Μέρος Α", "Κανονιστική προδιαγραφή", item["start_page"]))
        if item["id"] == "FUTURE":
            nav.append(("Μέρος Β", "Μελλοντικές διαδρομές", item["start_page"]))
        else:
            nav.append(("" if item["id"] == "CHANGES" else item["id"], item["title"], item["start_page"]))
    nav.extend([("P15*", "Προθεσμίες και ουρές · ενσωμάτωση στα P05, P08, P12", integrated["P15"]),
                ("P16*", "Βάρη ως βίντεο · ενσωμάτωση στα P06, P11, P13 και N08", integrated["P16"]),
                ("P26*", "Πολιτική πόρων · θέση στο στρώμα συστήματος (K00, §6)", integrated["P26"])])
    section("Περιεχόμενα", "Οι αριθμοί αντιστοιχούν στις φυσικές σελίδες. Ο αστερίσκος δηλώνει θέμα που αναπτύσσεται στα αναγραφόμενα άρθρα.", nav, 9.6, 6.2)
    main_count = c.getPageNumber() - 1
    section("Χάρτης του άτλαντα", "Επίλεξε τον τίτλο για να ανοίξει η σελίδα του διαγράμματος.", figures, 9.5, 4.1)
    page_count = c.getPageNumber() - 1
    c.save()
    return links, page_count, main_count + 2


def remote_link(rect, filename, index):
    ann = Link(rect=rect, url=filename, border=[0,0,0])
    ann[NameObject("/A")] = DictionaryObject({
        NameObject("/S"): NameObject("/GoToR"), NameObject("/F"): TextStringObject(filename),
        NameObject("/D"): ArrayObject([NumberObject(index), NameObject("/Fit")])})
    return ann


def resolve_references(writer, destinations):
    local = {}
    for i, page in enumerate(writer.pages):
        for ref in page.get("/Annots", []):
            annotation = ref.get_object()
            action = annotation.get("/A")
            if action is None:
                continue
            uri = str(action.get_object().get("/URI", ""))
            if not uri.startswith("kairos-o5g:"):
                continue
            key = uri.split(":", 1)[1]
            target = destinations[key]
            annotation.pop("/A")
            annotation[NameObject("/Dest")] = ArrayObject([writer.pages[target-1].indirect_reference, NameObject("/Fit")])
            annotation[NameObject("/NM")] = TextStringObject("kairos-o5g-crossref-" + key)
            local.setdefault(i+1, []).append((tuple(float(x) for x in annotation["/Rect"]),target))
    return local


def write(writer, path, title):
    writer.add_metadata({"/Title": title, "/Author": "Στέφανος Κορνήλιος Μίτσης Ποιτίδης",
                         "/Subject": "Καιρός · Έκδοση Ο5γ · 01/12/2026"})
    writer.write(path)


def external_contents(master, manifest, path, part_dir):
    writer = PdfWriter()
    start, count = manifest["toc_start"]-1, manifest["toc_pages"]
    writer.append(master, pages=(start,start+count), import_outline=False, excluded_fields=["/Annots"])
    for i in range(count):
        for item in master.pages[start+i]["/Annots"]:
            ann = item.get_object()
            page = master.get_page_number(ann["/Dest"][0].get_object())+1
            part = next(p for p in manifest["items"] if p["start_page"] <= page <= p["end_page"])
            writer.add_annotation(i, remote_link(tuple(map(float, ann["/Rect"])), f"{part_dir}/{part['id']}.pdf", page-part["start_page"]))
    writer.set_page_label(0, count-1, style=PageLabelStyle.DECIMAL, start=start+1)
    write(writer, path, "Καιρός Ο5γ · Περιεχόμενα")


def assemble(v, out, ids, part_dir):
    atlas = PdfReader(v.WORK / "atlas.pdf")
    raw = v.load(v.WORK / "atlas-manifest.json")
    omitted = set(raw["map_pages"])
    actual = [i for i in range(2,len(atlas.pages)+1) if i not in omitted]
    documents = []
    anchors = v.load(v.BASE / "v2/graph.json")["integration_anchors"]
    anchors["P26"] = {"paper":"K00","section":"Νέες θέσεις και όρια της τοπικής δοκιμής","section_number":6}
    offsets = {}
    for pid in ids + ["ACK", "CHANGES"]:
        path = v.RAW / f"{pid}.pdf"
        article = PdfReader(path)
        count = len(article.pages)
        for alias, entry in anchors.items():
            if entry["paper"] == pid:
                match = next((d for d in article.outline if hasattr(d,"title") and d.title.endswith(entry["section"])),None)
                if match is None:
                    ordinal = entry.get("section_number")
                    match = next((d for d in article.outline if hasattr(d, "title") and d.title.startswith(f"{ordinal}. ")), None)
                if match is None:
                    raise ValueError(f"Could not resolve integrated topic {alias} in {pid}")
                offsets[alias] = article.get_destination_page_number(match)
        title = "Ευχαριστίες και χρήση τεχνητής νοημοσύνης" if pid == "ACK" else SOURCE_TITLE if pid == "SRC" else CHANGE_TITLE if pid == "CHANGES" else v.load(v.RAW / f"{pid}.json")["title"]
        documents.append({"id":pid,"title":title,"pages":count})
    count = 2
    map_start = 3
    for attempt in range(4):
        atlas_end = 1 + count + len(actual)
        index = {raw_page: count+2+i for i,raw_page in enumerate(actual)}
        first = atlas_end+1
        for doc in documents:
            doc.update(start_page=first,end_page=first+doc["pages"]-1)
            first += doc["pages"]
        figures = [(fig["id"], fig["title"], index[fig["raw_page"]]) for fig in raw["figures"]]
        starts = {d["id"]: d["start_page"] for d in documents}
        integrated = {alias: starts[entry["paper"]] + offsets[alias] for alias,entry in anchors.items()}
        links, required, actual_map = toc(v, documents, figures, integrated, v.WORK/"contents.pdf", map_start)
        if (required, actual_map) == (count, map_start):
            break
        count = required
        map_start = actual_map
    else:
        raise RuntimeError("Unstable contents pagination")
    writer = PdfWriter()
    writer.append(atlas, pages=[0], import_outline=False)
    writer.append(v.WORK/"contents.pdf", import_outline=False)
    writer.append(atlas, pages=[p-1 for p in actual], import_outline=False)
    for item in documents:
        writer.append(v.RAW/(item["id"]+".pdf"), outline_item=item["id"]+" · "+item["title"])
    total = len(writer.pages)
    if total != first-1:
        raise ValueError("Contents map disagrees with page assembly")
    stamps = v.folios(total)
    for i, page in enumerate(writer.pages):
        page.merge_page(stamps.pages[i])
    writer.set_page_label(0, total-1, style=PageLabelStyle.DECIMAL, start=1)
    before = writer.get_outline_root().get("/First")
    writer.add_outline_item("ΚΑΙΡΟΣ Ο5γ", 0, before=before)
    writer.add_outline_item("Περιεχόμενα", 1, before=before)
    parent = writer.add_outline_item("Χάρτης του άτλαντα", map_start-1, before=before, is_open=False)
    for fid,title,page in figures:
        writer.add_outline_item(f"{fid} · {title}",page-1,parent=parent)
    for page,rect,target in links:
        writer.add_annotation(page, Link(rect=rect,target_page_index=target-1,border=[0,0,0]))
    destinations = {d["id"]: d["start_page"] for d in documents}
    destinations.update({fid: p for fid, _, p in figures})
    destinations.update(integrated)
    crossrefs = resolve_references(writer, destinations)
    final = out / "Kairos-O5g.pdf"
    write(writer, final, "ΚΑΙΡΟΣ Ο5γ")
    master = PdfReader(final)
    items = [{"id":"ATLAS","title":"ΚΑΙΡΟΣ Ο5γ · Άτλαντας","start_page":1,"end_page":atlas_end,"pages":atlas_end}] + documents
    for item in items:
        a,b = item["start_page"], item["end_page"]
        paper = PdfWriter()
        paper.append(master, pages=(a-1,b), import_outline=True)
        for pn in range(a,b+1):
            if pn not in crossrefs:
                continue
            page = paper.pages[pn-a]
            retained = [ref for ref in page.get("/Annots",[]) if not str(ref.get_object().get("/NM","")).startswith("kairos-o5g-crossref-")]
            page[NameObject("/Annots")] = ArrayObject(retained)
            for rect,target in crossrefs[pn]:
                if a <= target <= b:
                    annotation = Link(rect=rect,target_page_index=target-a,border=[0,0,0])
                else:
                    other = next(p for p in items if p["start_page"]<=target<=p["end_page"])
                    annotation = remote_link(rect, other["id"]+".pdf", target-other["start_page"])
                paper.add_annotation(pn-a, annotation)
        if item["id"] == "ATLAS":
            for i in range(1,count+1):
                paper.pages[i].pop("/Annots",None)
            for pn,rect,target in links:
                if target <= atlas_end:
                    annotation = Link(rect=rect,target_page_index=target-1,border=[0,0,0])
                else:
                    other = next(p for p in items if p["start_page"]<=target<=p["end_page"])
                    annotation = remote_link(rect, other["id"]+".pdf", target-other["start_page"])
                paper.add_annotation(pn,annotation)
        paper.set_page_label(0,b-a,style=PageLabelStyle.DECIMAL,start=a)
        title = item["title"] if item["id"]=="ATLAS" else "Καιρός Ο5γ · "+item["title"]
        write(paper,out/"parts"/(item["id"]+".pdf"),title)
    manifest = {"pages":total,"toc_start":2,"toc_pages":count,"items":items,
                "figures":[{"id":fid,"title":title,"start_page":page} for fid,title,page in figures],
                "integrations":integrated}
    external_contents(master,manifest,out/"contents.pdf",part_dir)
    v.save_json(out/"manifest.json",manifest)
    shutil.copyfile(out/"parts/SRC.pdf",out/"Kairos-O5g-prototypo.pdf")
    return manifest
