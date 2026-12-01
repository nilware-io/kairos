"""Draw the complete Ο5γ supplemental atlas from its editable plate descriptions."""
from pathlib import Path
from beta_figures import drawings as render_plates


def drawings(data_path=None):
    if data_path is None:
        here = Path(__file__).resolve().parent
        data_path = next(p for p in (here/"plates.json", here.parent/"metadata/o5g-figures.json") if p.is_file())
    diagrams = render_plates(data_path)
    historic = {"N21": ("ΣΤΡΩΣΗ ΚΑΙ ΥΠΗΡΕΣΙΕΣ", "Ο5β · ΣΤΡΩΣΗ ΚΑΙ ΥΠΗΡΕΣΙΕΣ"),
                "N23": ("ΟΙΚΟΓΕΝΕΙΕΣ ΠΟΡΩΝ", "Ο5β · ΟΙΚΟΓΕΝΕΙΕΣ ΠΟΡΩΝ")}
    for fid, (previous, revised) in historic.items():
        for item in diagrams[fid].contents:
            if getattr(item, "text", None)==previous:
                item.text = revised
    return diagrams
