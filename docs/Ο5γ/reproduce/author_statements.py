"""Format the author's approved statements and the one-file repository editions."""
import io

from pypdf import PdfReader, PdfWriter
from pypdf.constants import PageLabelStyle
from pypdf.generic import ArrayObject, NameObject
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def draw_statements(volume, statements, article=None):
    stream = io.BytesIO()
    page = canvas.Canvas(stream, pagesize=A4)
    width, height = A4
    volume.frame(page, "ΚΑΙΡΟΣ / ΔΗΛΩΣΕΙΣ ΤΟΥ ΣΥΓΓΡΑΦΕΑ", "Καιρός Ο5γ", article or "")
    margin = 51
    column = width - 2 * margin
    top = height - 76
    top -= volume.line(page, "Δηλώσεις του συγγραφέα", margin, top, column, 24, bold=True) + 8
    top -= volume.line(page, statements["author"], margin, top, column, 11, color=volume.ba.MUTED) + 43
    for index, block in enumerate(statements["blocks"]):
        if index == 2:
            page.setLineWidth(0.7)
            page.setStrokeColor(HexColor("#D3E0E1"))
            page.line(margin, top + 9, width-margin, top+9)
            top -= 13
        top -= volume.line(page, block["title"], margin, top, column, 14, bold=True, color=volume.ba.TEAL) + 6
        top -= volume.line(page, block["text"], margin, top, column, 11.2, leading=16.8) + 25
    if top < 43:
        raise ValueError("Author statements exceed the credit sheet")
    page.showPage()
    page.save()
    return stream.getvalue()


def build_standalones(volume, out, manifest, papers, statements):
    """Preserve body folios and public references. Off-file sibling references remain plain text."""
    destination = out / "standalone"
    destination.mkdir(exist_ok=True)
    for item in manifest["items"]:
        code = item["id"]
        if code not in papers:
            continue
        document = PdfWriter()
        document.append(out / "parts" / (code + ".pdf"))
        for page in document.pages:
            links = []
            for reference in page.get("/Annots", []):
                annotation = reference.get_object()
                action = annotation.get("/A", {})
                if hasattr(action, "get_object"):
                    action = action.get_object()
                if action.get("/S") == "/GoToR":
                    continue
                if action.get("/S") == "/URI" and not str(action.get("/URI", "")).startswith(("https://", "http://")):
                    continue
                if "/Dest" not in annotation and not action and annotation.get("/Subtype") == "/Link":
                    continue
                links.append(reference)
            if links:
                page[NameObject("/Annots")] = ArrayObject(links)
            else:
                page.pop("/Annots", None)
        count = len(document.pages)
        credit = PdfReader(io.BytesIO(draw_statements(volume, statements, code)))
        document.append(credit, outline_item=statements["title"])
        document.set_page_label(0, count-1, style=PageLabelStyle.DECIMAL, start=item["start_page"])
        document.set_page_label(count, count, prefix="Δηλώσεις")
        document.add_metadata({"/Title": item["title"], "/Author": statements["author"],
                               "/Subject": f"ΚΑΙΡΟΣ Ο5γ · {code} · Αυτοτελής έκδοση"})
        document.write(destination / (code + ".pdf"))
