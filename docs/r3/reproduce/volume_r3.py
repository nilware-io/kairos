"""Paginate an r3 atlas and its individual papers with a shared physical page map."""
from __future__ import annotations

import json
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
SOURCE_TITLE = "Καιρός · πρωτότυπο r3 (αυτούσια πηγή)"
CHANGE_TITLE = "Αλλαγές r2 → r3"


def source_paper(v, package):
    source = package / "prototypo.md"
    named = package / "sources/Καιρός πρωτότυπο r3.md"
    if source.read_bytes() != named.read_bytes():
        raise ValueError("The prototype alias differs from its canonical source.")
    story = []
    for line in source.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            story.append(Spacer(1, 5))
            continue
        style = "title" if line.startswith("# ") else "heading" if line.startswith("## ") else "subheading" if line.startswith("### ") else "body"
        if style == "heading":
            story.append(CondPageBreak(45))
        story.append(v.bp.para(line, style))
    v.bp.PaperDoc(v.RAW / "SRC.pdf", "SRC", SOURCE_TITLE).build(story)


def paper_frame(v, c, doc):
    if doc.paper_id == "SRC":
        v.frame(c, "ΚΑΙΡΟΣ / ΑΥΤΟΥΣΙΑ ΠΗΓΗ SRC", "[S2] Καιρός πρωτότυπο r3.md, 30/11/2026", "Καιρός · πρωτότυπο r3")
    else:
        v.frame(c, "ΚΑΙΡΟΣ / " + doc.paper_id, "Καιρός r3 · " + doc.paper_id, doc.paper_title)


def changes(v, rows):
    c = canvas.Canvas(str(v.RAW / "CHANGES.pdf"), pagesize=A4)
    v.frame(c, "ΚΑΙΡΟΣ / ΣΗΜΕΙΩΜΑ ΕΚΔΟΣΗΣ", "Καιρός r3 · 30 Νοεμβρίου 2026")
    y = H - 62
    y -= v.line(c, CHANGE_TITLE, 50, y, W - 100, 23, bold=True) + 25
    for heading, body in rows:
        y -= v.line(c, heading, 50, y, W - 100, 12, bold=True, color=v.ba.TEAL) + 4
        y -= v.line(c, body, 50, y, W - 100, 10.25) + 15
    if y < 43:
        raise ValueError(f"Change log overlaps the footer at {y:.1f} pt.")
    c.save()


def toc(v, items, figures, atlas_end, path):
    c = canvas.Canvas(str(path), pagesize=A4)
    links = []
    main_count = None

    def section(title, description, rows, size, gap):
        def start(continuation):
            v.frame(c, "ΚΑΙΡΟΣ / ΠΕΡΙΕΧΟΜΕΝΑ", "Καιρός r3 · " + title)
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

    nav = [("", "Άτλαντας διαγραμμάτων και εξισώσεων", 1), ("", f"Χάρτης των {len(figures)} διαγραμμάτων", 3)]
    nav.extend(("" if item["id"] == "CHANGES" else item["id"], item["title"], item["start_page"]) for item in items)
    section("Περιεχόμενα", "Οι αριθμοί αντιστοιχούν στις φυσικές σελίδες του τόμου και στα υποσέλιδα των επιμέρους PDF.", nav, 9.9, 7.2)
    main_count = c.getPageNumber() - 1
    if main_count != 1:
        raise ValueError("Article index exceeded one page; update the map-page destination.")
    section("Χάρτης του άτλαντα", "Επίλεξε τον τίτλο για να ανοίξει η σελίδα του διαγράμματος.", figures, 9.7, 5.1)
    page_count = c.getPageNumber() - 1
    c.save()
    return links, page_count


def remote_link(rect, filename, index):
    ann = Link(rect=rect, url=filename, border=[0,0,0])
    ann[NameObject("/A")] = DictionaryObject({
        NameObject("/S"): NameObject("/GoToR"), NameObject("/F"): TextStringObject(filename),
        NameObject("/D"): ArrayObject([NumberObject(index), NameObject("/Fit")])})
    return ann


def write(writer, path, title):
    writer.add_metadata({"/Title": title, "/Author": "Στέφανος Κορνήλιος Μίτσης Ποιτίδης",
                         "/Subject": "Καιρός · Έκδοση r3 · 30/11/2026"})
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
    write(writer, path, "Καιρός r3 · Περιεχόμενα")


def assemble(v, out, ids, part_dir):
    atlas = PdfReader(v.WORK / "atlas.pdf")
    raw = v.load(v.WORK / "atlas-manifest.json")
    omitted = set(raw["map_pages"])
    actual = [i for i in range(2,len(atlas.pages)+1) if i not in omitted]
    documents = []
    for pid in ids + ["CHANGES"]:
        path = v.RAW / f"{pid}.pdf"
        count = len(PdfReader(path).pages)
        title = SOURCE_TITLE if pid == "SRC" else CHANGE_TITLE if pid == "CHANGES" else v.load(v.RAW / f"{pid}.json")["title"]
        documents.append({"id":pid,"title":title,"pages":count})
    count = 2
    for attempt in range(3):
        atlas_end = 1 + count + len(actual)
        index = {raw_page: count+2+i for i,raw_page in enumerate(actual)}
        first = atlas_end+1
        for doc in documents:
            doc.update(start_page=first,end_page=first+doc["pages"]-1)
            first += doc["pages"]
        figures = [(fig["id"], fig["title"], index[fig["raw_page"]]) for fig in raw["figures"]]
        links, required = toc(v, documents, figures, atlas_end, v.WORK/"contents.pdf")
        if required == count:
            break
        count = required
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
    writer.add_outline_item("Καιρός r3", 0, before=before)
    writer.add_outline_item("Περιεχόμενα", 1, before=before)
    parent = writer.add_outline_item("Χάρτης του άτλαντα", 2, before=before, is_open=False)
    for fid,title,page in figures:
        writer.add_outline_item(f"{fid} · {title}",page-1,parent=parent)
    for page,rect,target in links:
        writer.add_annotation(page, Link(rect=rect,target_page_index=target-1,border=[0,0,0]))
    final = out / "Kairos-r3.pdf"
    write(writer, final, "Καιρός r3")
    master = PdfReader(final)
    items = [{"id":"ATLAS","title":"Καιρός r3 · Άτλαντας","start_page":1,"end_page":atlas_end,"pages":atlas_end}] + documents
    for item in items:
        a,b = item["start_page"], item["end_page"]
        paper = PdfWriter()
        paper.append(master, pages=(a-1,b), import_outline=True)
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
        title = item["title"] if item["id"]=="ATLAS" else "Καιρός r3 · "+item["title"]
        write(paper,out/"parts"/(item["id"]+".pdf"),title)
    manifest = {"pages":total,"toc_start":2,"toc_pages":count,"items":items,
                "figures":[{"id":fid,"title":title,"start_page":page} for fid,title,page in figures]}
    external_contents(master,manifest,out/"contents.pdf",part_dir)
    v.save_json(out/"manifest.json",manifest)
    shutil.copyfile(out/"parts/SRC.pdf",out/"Kairos-r3-prototypo.pdf")
    return manifest
