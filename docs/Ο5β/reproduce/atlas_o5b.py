"""Extend the editable atlas with the Ο5β plates and render all figures as vectors."""
from __future__ import annotations

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4


def install(atlas, package, plate_data, new_drawings):
    ordered = {p["id"]: p for p in plate_data}
    if set(new_drawings) != set(ordered):
        raise ValueError("The r4 graphic and plate identifiers differ.")
    old_drawings = atlas.drawings()
    if set(old_drawings) & set(ordered):
        raise ValueError("Duplicate edition figure identifier")
    old_drawings.update({key: new_drawings[key] for key in ordered})
    count = len(old_drawings)
    original_title = atlas.figure_title
    atlas.figure_title = lambda fid: ordered[fid]["title"] if fid in ordered else original_title(fid)
    original_front = atlas.front
    original_draw = atlas.draw_p

    def page_base(c, section="ΚΑΙΡΟΣ Ο5β / ΔΙΑΓΡΑΜΜΑΤΑ ΚΑΙ ΕΞΙΣΩΣΕΙΣ"):
        section = section.replace("ΚΑΙΡΟΣ r2", "ΚΑΙΡΟΣ Ο5β")
        c.setFillColor(HexColor(atlas.TEAL))
        c.rect(0, atlas.H - 7, A4[0], 7, fill=1, stroke=0)
        c.setFillColor(HexColor(atlas.MUTED)); c.setFont("DVS", 7.3)
        c.drawString(atlas.MARGIN, atlas.H - 30, section)
        c.setStrokeColor(HexColor("#D8E3E8")); c.setLineWidth(0.6)
        c.line(atlas.MARGIN, 36, A4[0] - atlas.MARGIN, 36)
        c.setFont("DVS", 7.2)
        c.drawString(atlas.MARGIN, 23, "Καιρός Ο5β · σχεδιασμός, εξισώσεις και έλεγχοι")

    def front(c, data, pages):
        def cover_text(c, text, y, *args, **kwargs):
            if text.startswith("28 θεματικές απεικονίσεις"):
                text = f"{count} θεματικές απεικονίσεις με τις αντίστοιχες μαθηματικές σχέσεις."
            return original_draw(c, text, y, *args, **kwargs)
        atlas.draw_p = cover_text
        try:
            original_front(c, data, pages)
        finally:
            atlas.draw_p = original_draw

    previous = atlas.extra_plates

    def all_extra():
        # The baseline supplement is reproduced from its stable original descriptions.
        return previous() + list(ordered.values())

    previous_plate = atlas.plate_page

    def plate_page(c, plate, pages):
        if plate["id"] not in ordered:
            return previous_plate(c, plate, pages)
        # Keep the edition notes, the reference and TeX together with their figure.
        item = dict(ordered[plate["id"]])
        item["notes"] = list(item.get("paragraphs", [])) + list(item.get("notes", []))
        item.pop("paragraphs", None)
        return previous_plate(c, item, pages)

    atlas.page_base = page_base
    atlas.front = front
    atlas.extra_plates = all_extra
    atlas.plate_page = plate_page
