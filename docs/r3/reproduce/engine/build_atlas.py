"""Render the Kairos atlas from atlas_content.json.

This module deliberately treats all content as data.  It writes one illustrated
plate per PDF page plus front/back matter, editable Markdown, and SVG/PNG figures.
Run with the runtime Python whose PYTHONPATH includes the rendering dependencies.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from pathlib import Path
from html import escape

from reportlab.pdfgen import canvas
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Drawing, Rect, Line, Polygon, String, Path as DrawPath
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
FIGDIR = OUT / "figures"
TMP = ROOT / "work" / "atlas_render"
INK = "#19354A"
MUTED = "#536B79"
TEAL = "#087F8C"
PALE = "#EAF5F4"
GOLD = "#C68B28"
PURPLE = "#7761A5"
BG = "#F6F9FB"
W, H = A4
MARGIN = 47
CW = W - 2 * MARGIN
PAGE_BOTTOM = 49
FALLBACK_CHARS = set()


def initialize():
    global FALLBACK_CHARS
    for p in (OUT, FIGDIR, TMP):
        p.mkdir(parents=True, exist_ok=True)
    regular = "C:/Windows/Fonts/arial.ttf"
    bold = "C:/Windows/Fonts/arialbd.ttf"
    pdfmetrics.registerFont(TTFont("DVS", regular))
    pdfmetrics.registerFont(TTFont("DVS-Bold", bold))
    pdfmetrics.registerFont(TTFont("CMath", "C:/Windows/Fonts/cambria.ttc", subfontIndex=1))
    pdfmetrics.registerFontFamily("DVS", normal="DVS", bold="DVS-Bold", italic="DVS", boldItalic="DVS-Bold")
    pdfmetrics.registerFontFamily("CMath", normal="CMath", bold="CMath", italic="CMath", boldItalic="CMath")
    regular_codes=set(pdfmetrics.getFont("DVS").face.charWidths)
    bold_codes=set(pdfmetrics.getFont("DVS-Bold").face.charWidths)
    math_codes=set(pdfmetrics.getFont("CMath").face.charWidths)
    FALLBACK_CHARS={chr(cp) for cp in math_codes if cp not in regular_codes or cp not in bold_codes}


def fallback_xml(text):
    """Use embedded math glyphs only where the normal body fonts lack them."""
    return "".join(f'<font name="CMath">{ch}</font>' if ch in FALLBACK_CHARS else ch for ch in text)


def text_font(text, bold=False):
    return "CMath" if any(ch in FALLBACK_CHARS for ch in str(text)) else ("DVS-Bold" if bold else "DVS")


def style(size=9.3, leading=None, color=INK, bold=False):
    return ParagraphStyle(
        "atlas", fontName="DVS-Bold" if bold else "DVS",
        fontSize=size, leading=leading or size * 1.37,
        textColor=HexColor(color), spaceAfter=0, spaceBefore=0,
        splitLongWords=True, allowWidows=0, allowOrphans=0,
    )


def paragraph(text, size=9.3, leading=None, color=INK, bold=False, width=CW):
    safe = fallback_xml(escape(str(text))).replace("\n", "<br/>")
    p = Paragraph(safe, style(size, leading, color, bold))
    _, ph = p.wrap(width, H)
    return p, ph


def draw_p(c, text, x, y, width=CW, size=9.3, leading=None, color=INK, bold=False):
    p, ph = paragraph(text, size, leading, color, bold, width)
    if y - ph < PAGE_BOTTOM - 0.1:
        raise ValueError(f"Text overflow on page {c.getPageNumber()}: {str(text)[:90]!r}; bottom={y-ph:.1f}")
    p.drawOn(c, x, y - ph)
    return y - ph


def page_base(c, section="ΚΑΙΡΟΣ / ΔΙΑΓΡΑΜΜΑΤΑ ΚΑΙ ΕΞΙΣΩΣΕΙΣ"):
    c.setFillColor(HexColor(TEAL))
    c.rect(0, H - 9, W, 9, stroke=0, fill=1)
    c.setFont("DVS", 7.4)
    c.setFillColor(HexColor(MUTED))
    c.drawString(MARGIN, H - 32, section)
    c.setStrokeColor(HexColor("#D6E2E8"))
    c.line(MARGIN, 38, W - MARGIN, 38)
    c.setFont("DVS", 7.4)
    c.drawString(MARGIN, 24, "Καιρός · σχεδιαστική ερμηνεία · 29 Νοεμβρίου 2026")
    c.drawRightString(W - MARGIN, 24, str(c.getPageNumber()))


def fit_lines(text, width, maxchars=None):
    import textwrap
    chars = maxchars or max(9, int(width * 13))
    return "\n".join(
        "\n".join(textwrap.wrap(line, width=chars, break_long_words=False, break_on_hyphens=False))
        if line else "" for line in str(text).split("\n")
    )


def edge_point(node, other):
    x, y = node["x"], node["y"]
    dx, dy = other["x"] - x, other["y"] - y
    hw, hh = node.get("w", 1.9) / 2, node.get("h", .62) / 2
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return x, y
    limits = []
    if abs(dx) > 1e-9:
        limits.append(hw / abs(dx))
    if abs(dy) > 1e-9:
        limits.append(hh / abs(dy))
    scale = min(limits)
    return x + dx * scale, y + dy * scale


def render_diagram(spec):
    unit=72
    drawing=Drawing(720,316.8)
    nodes = {str(n["id"]): n for n in spec.get("nodes", [])}
    for n in nodes.values():
        x, y, w, h = n["x"], n["y"], n.get("w", 1.9), n.get("h", .62)
        if x - w/2 < -.01 or x + w/2 > 10.01 or y - h/2 < -.01 or y + h/2 > 4.41:
            raise ValueError(f"Diagram box {n['id']} exceeds 0..10 × 0..4.4: {n}")
    # Draw edges first so they cannot overwrite the faces/text of a node.
    for e in spec.get("edges", []):
        a, b = nodes[str(e["from"])], nodes[str(e["to"])]
        start, end = edge_point(a, b), edge_point(b, a)
        dashed = e.get("style", "") in ("dashed", "proposal", "--")
        color = e.get("color", PURPLE if dashed else MUTED)
        rad = float(e.get("rad", 0))
        sx,sy=start[0]*unit,start[1]*unit
        ex,ey=end[0]*unit,end[1]*unit
        dx,dy=ex-sx,ey-sy
        length=max(math.hypot(dx,dy),.01)
        ux,uy=dx/length,dy/length
        sx+=4*ux;sy+=4*uy;ex-=4*ux;ey-=4*uy
        if rad:
            bend=rad*length
            cx1=sx+dx/3-uy*bend;cy1=sy+dy/3+ux*bend
            cx2=sx+2*dx/3-uy*bend;cy2=sy+2*dy/3+ux*bend
            curve=DrawPath(strokeColor=HexColor(color),strokeWidth=1.4,fillColor=None)
            curve.moveTo(sx,sy);curve.curveTo(cx1,cy1,cx2,cy2,ex,ey)
            if dashed:curve.strokeDashArray=[5,3]
            drawing.add(curve)
            tangent=math.hypot(ex-cx2,ey-cy2)
            ux,uy=(ex-cx2)/tangent,(ey-cy2)/tangent
        else:
            line=Line(sx,sy,ex,ey,strokeColor=HexColor(color),strokeWidth=1.4)
            if dashed:line.strokeDashArray=[5,3]
            drawing.add(line)
        drawing.add(Polygon([ex,ey,ex-9*ux+3.6*uy,ey-9*uy-3.6*ux,
                             ex-9*ux-3.6*uy,ey-9*uy+3.6*ux],fillColor=HexColor(color),strokeColor=None))
        if e.get("label"):
            lx = e.get("label_x", (start[0]+end[0])/2)
            ly = e.get("label_y", (start[1]+end[1])/2 + .105)
            lines=fit_lines(e["label"],1.5,25).splitlines()
            for i,line in enumerate(lines):
                yy=ly*unit+(len(lines)-1)*6-i*12
                fn=text_font(line)
                lw=pdfmetrics.stringWidth(line,fn,10)
                drawing.add(Rect(lx*unit-lw/2-3,yy-3,lw+6,13,fillColor=HexColor("#FFFFFF"),strokeColor=None))
                drawing.add(String(lx*unit,yy,line,fontName=fn,fontSize=10,textAnchor="middle",fillColor=HexColor(color)))
    colors = {"teal":PALE, "blue":"#EAF1F8", "purple":"#F0ECF7", "gold":"#FFF3D9", "gray":"#F1F4F6", "red":"#FCEAE7", "green":"#E7F3EA"}
    for n in nodes.values():
        x, y, w, h = n["x"], n["y"], n.get("w", 1.9), n.get("h", .62)
        face = colors.get(n.get("color"), n.get("color", PALE))
        drawing.add(Rect((x-w/2)*unit,(y-h/2)*unit,w*unit,h*unit,rx=7,ry=7,
                         fillColor=HexColor(face),strokeColor=HexColor(n.get("border",TEAL)),strokeWidth=1.3))
        label = fit_lines(n["label"], w)
        lines = label.splitlines()
        fs=min(13,max(9.0,h*60/max(1,len(lines))))
        for line in lines:
            tw=pdfmetrics.stringWidth(line,text_font(line),fs)
            if tw>w*unit-10:fs=min(fs,(w*unit-10)/max(tw,.01)*fs)
        for i,line in enumerate(lines):
            yy=y*unit+(len(lines)-1)*fs*.62-i*fs*1.24-fs*.34
            drawing.add(String(x*unit,yy,line,fontName=text_font(line),fontSize=fs,textAnchor="middle",fillColor=HexColor(INK)))
    for label in spec.get("labels", []):
        anchor={"center":"middle","left":"start","right":"end"}.get(label.get("ha","center"),"middle")
        drawing.add(String(label["x"]*unit,label["y"]*unit,label["text"],fontName=text_font(label["text"],label.get("weight")=="bold"),
                           fontSize=label.get("size",11),textAnchor=anchor,fillColor=HexColor(label.get("color",MUTED))))
    return drawing


def render_figure(plate):
    if plate.get("plot"):
        module = importlib.import_module("atlas_plots")
        drawing = module.draw_plot(plate["plot"])
        if not isinstance(drawing,Drawing):
            raise TypeError("atlas_plots.draw_plot must return a reportlab Drawing")
    else:
        drawing = render_diagram(plate["diagram"])
    slug = str(plate["id"]).zfill(2)
    svg = FIGDIR / f"{slug}.svg"
    renderSVG.drawToFile(drawing,str(svg))
    # PDF embeds the font.  SVG uses a portable installed family name instead
    # of ReportLab's private registration alias, retaining editable text.
    svg_text=svg.read_text(encoding="utf-8")
    svg_text=svg_text.replace("font-family: DVS-Bold;", "font-family: Arial, sans-serif; font-weight: bold;")
    svg_text=svg_text.replace("font-family: DVS;", "font-family: Arial, sans-serif;")
    svg_text=svg_text.replace("font-family: CMath;", "font-family: Cambria Math, STIX Two Math, serif;")
    svg.write_text(svg_text,encoding="utf-8")
    return svg,drawing,float(drawing.height/drawing.width)


def render_equation(eq,key):
    if not eq.get("display"):
        raise ValueError(f"Equation {key} needs a display string (Paragraph XML) as well as tex")
    try:
        equation_style=style(12.0,17.2)
        equation_style.fontName="CMath"
        p=Paragraph(eq["display"],equation_style)
        _,ph=p.wrap(CW-20,H)
        return p,ph
    except Exception as exc:
        raise ValueError(f"Equation {key} cannot render: {eq['display']}\n{exc}") from exc


def title_at(c, title, y=H-61, size=23):
    return draw_p(c, title, MARGIN, y, size=size, leading=size*1.17, bold=True)


def cover(c, data):
    page_base(c, "ΕΡΓΟ ΚΑΙΡΟΣ / ΤΕΧΝΙΚΟΣ ΑΤΛΑΣ")
    y = H-130
    y = draw_p(c, data.get("title", "Καιρός"), MARGIN, y, size=34, leading=42, bold=True)
    y -= 20
    y = draw_p(c, data.get("subtitle", "Διαγράμματα, εναλλακτικές ερμηνείες και εξισώσεις"), MARGIN, y, size=19, leading=27, color=TEAL)
    y -= 28
    c.setStrokeColor(HexColor(TEAL))
    c.setLineWidth(3)
    c.line(MARGIN, y, MARGIN+75, y)
    y -= 31
    intro = data.get("intro", "")
    if isinstance(intro, list):
        intro = "\n\n".join(str(x) for x in intro)
    y = draw_p(c, intro, MARGIN, y, size=11, leading=17)
    y -= 27
    y = draw_p(c, f"{len(data['plates'])} αριθμημένα διαγράμματα με τις αντίστοιχες μαθηματικές σχέσεις.", MARGIN, y, size=10, color=MUTED)
    y -= 20
    draw_p(c, "Οι εξισώσεις διατυπώνουν συγκεκριμένες σχεδιαστικές προτάσεις. Οι ενδεικτικές καμπύλες δεν είναι πειραματικά αποτελέσματα.", MARGIN, y, size=10, color=MUTED)
    c.showPage()


def notation_and_contents(c, data):
    page_base(c)
    y = title_at(c, "Σύμβολα και ανάγνωση")-23
    y = draw_p(c, "Κύρια ερμηνεία: επιλογή υλοποίησης. Εναλλακτική: διαφορετικό μοντέλο της ίδιας ασαφούς περιγραφής. Πρόταση: πρόσθετη μαθηματική εξειδίκευση που χρειάζεται δοκιμή.", MARGIN, y, size=10)-22
    for item in data.get("notation", []):
        p, ph = paragraph(item["meaning"], 9.5, width=CW-110)
        if y-ph < PAGE_BOTTOM+15:
            c.showPage(); page_base(c); y=title_at(c,"Σύμβολα · συνέχεια")-22
        draw_p(c, item["symbol"], MARGIN, y, width=102, size=10.2, bold=True, color=TEAL)
        p.drawOn(c, MARGIN+110, y-ph)
        y -= max(ph,15)+11
    c.showPage()
    page_base(c)
    y = title_at(c, "Χάρτης του άτλαντα")-24
    for item in data["plates"]:
        title = f"{item['id']}   {item['title']}"
        p, ph = paragraph(title, 10.0, width=CW)
        if y-ph < PAGE_BOTTOM+10:
            c.showPage(); page_base(c); y=title_at(c,"Χάρτης · συνέχεια")-24
        p.drawOn(c, MARGIN, y-ph)
        y -= ph+8
    c.showPage()


def render_plate(c, plate, figure, equations):
    page_base(c, f"ΚΑΙΡΟΣ / ΔΙΑΓΡΑΜΜΑ {plate['id']}")
    y = title_at(c, f"{plate['id']}  {plate['title']}", size=20)
    y -= 8
    if plate.get("tag"):
        y = draw_p(c, plate["tag"], MARGIN, y, size=8.7, leading=12, color=TEAL, bold=True)-10
    y = draw_p(c, plate.get("summary", ""), MARGIN, y, size=9.7, leading=13.2)-13
    fig_svg, drawing, ratio = figure
    eq_data = []
    for eq, (formula,dh) in zip(plate.get("equations", []), equations):
        note, nh = paragraph(eq.get("note", ""), 8.7, 11.5, width=CW-18)
        eq_data.append((formula,dh,note,nh))
    notes = [paragraph("• "+str(t), 8.8, 11.8, width=CW-10) for t in plate.get("notes", [])]
    source, sh = paragraph("Πηγή / αντιστοίχιση: "+str(plate.get("source", "Καιρός.md")), 7.7, 10.3, color=MUTED)
    required = sum(dh+nh+13 for _,dh,_,nh in eq_data)+sum(ph+7 for _,ph in notes)+sh+25
    max_figure_height = y-PAGE_BOTTOM-required
    figure_height = min(CW*ratio, 223, max_figure_height)
    if figure_height < 145:
        raise ValueError(f"Plate {plate['id']} overflow: only {figure_height:.1f} pt for diagram. Shorten prose/equations. required={required:.1f}; top={y:.1f}")
    figure_width = min(CW, figure_height/ratio)
    c.saveState()
    c.translate(MARGIN+(CW-figure_width)/2,y-figure_height)
    c.scale(figure_width/drawing.width,figure_height/drawing.height)
    renderPDF.draw(drawing,c,0,0)
    c.restoreState()
    y -= figure_height+11
    for formula,dh,note,nh in eq_data:
        formula.drawOn(c,MARGIN+7,y-dh)
        y -= dh+3
        if nh:
            note.drawOn(c, MARGIN+9, y-nh)
            y -= nh
        y -= 10
    if notes:
        c.setStrokeColor(HexColor("#D6E2E8"))
        c.line(MARGIN, y+4, W-MARGIN, y+4)
        y -= 5
    for p,ph in notes:
        p.drawOn(c, MARGIN+5, y-ph)
        y -= ph+7
    source.drawOn(c, MARGIN, y-sh)
    y -= sh
    if y < PAGE_BOTTOM-1:
        raise ValueError(f"Plate {plate['id']} content below footer: {y:.1f}")
    c.showPage()


def back_matter(c, data):
    if data.get("decisions"):
        page_base(c)
        y=title_at(c,"Αποφάσεις και εναλλακτικές")-24
        for d in data["decisions"]:
            texts = [(d["topic"],10.3,True,TEAL),
                     ("Κύρια επιλογή: "+d["preferred"],9.2,False,INK),
                     ("Εναλλακτική: "+d["alternative"],9.2,False,MUTED)]
            heights=[paragraph(t,s,bold=b,color=col)[1] for t,s,b,col in texts]
            if y-sum(heights)-25<PAGE_BOTTOM:
                c.showPage();page_base(c);y=title_at(c,"Αποφάσεις · συνέχεια")-24
            for t,s,b,col in texts:
                y=draw_p(c,t,MARGIN,y,size=s,bold=b,color=col)-5
            y-=13
        c.showPage()
    if data.get("references"):
        page_base(c)
        y=title_at(c,"Πηγές και όρια τεκμηρίωσης")-24
        for ref in data["references"]:
            parts=[(f"[{ref['id']}] {ref['title']}",9.8,True), (ref.get("note",""),8.8,False),(ref.get("url",""),7.7,False)]
            total=sum(paragraph(t,s)[1]+6 for t,s,_ in parts if t)+12
            if y-total<PAGE_BOTTOM:
                c.showPage();page_base(c);y=title_at(c,"Πηγές · συνέχεια")-24
            for text,size,bold in parts:
                if not text:continue
                top=y
                y=draw_p(c,text,MARGIN,y,size=size,bold=bold,color=TEAL if bold else MUTED)-6
                if text==ref.get("url") and text.startswith("http"):
                    c.linkURL(text,(MARGIN,y,W-MARGIN,top),relative=0,thickness=0)
            y-=12
        c.showPage()


def write_markdown(data):
    intro=data.get("intro","")
    if isinstance(intro,list): intro="\n\n".join(intro)
    out=[f"# {data.get('title','Καιρός')}", data.get("subtitle",""), intro,
         "Οι εξισώσεις είναι προτεινόμενες διατυπώσεις, εκτός όπου επισημαίνεται διαφορετικά. Οι σχηματικές καμπύλες δεν είναι μετρήσεις.",
         "## Σύμβολα", "| Σύμβολο | Σημασία |", "|---|---|"]
    for n in data.get("notation",[]):out.append(f"| {n['symbol']} | {n['meaning']} |")
    for p in data["plates"]:
        out += [f"\n## {p['id']} · {p['title']}",p.get("tag",""),p.get("summary",""),
                f"![{p['title']}](figures/{str(p['id']).zfill(2)}.svg)"]
        for eq in p.get("equations",[]):out += ["$$\n"+eq["tex"].strip().strip("$")+"\n$$",eq.get("note","")]
        out += ["\n".join("- "+str(n) for n in p.get("notes",[])),"Πηγή / αντιστοίχιση: "+p.get("source","Καιρός.md")]
    if data.get("decisions"):
        out += ["\n## Αποφάσεις και εναλλακτικές","| Θέμα | Κύρια επιλογή | Εναλλακτική |","|---|---|---|"]
        out += [f"| {d['topic']} | {d['preferred']} | {d['alternative']} |" for d in data["decisions"]]
    out += ["\n## Πηγές"]
    for r in data.get("references",[]):out += [f"[{r['id']}] [{r['title']}]({r.get('url','')}) — {r.get('note','')}"]
    (OUT/"kairos-atlas.md").write_text("\n\n".join(out)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("content",nargs="?",default=str(ROOT/"atlas_content.json"))
    args=parser.parse_args()
    data=json.loads(Path(args.content).read_text(encoding="utf-8-sig"))
    initialize()
    seen=set(); figures=[]; equations=[]
    for p in data["plates"]:
        if str(p["id"]) in seen:raise ValueError(f"Duplicate plate {p['id']}")
        seen.add(str(p["id"]))
        figures.append(render_figure(p))
        equations.append([render_equation(e,f"{p['id']}_{i}") for i,e in enumerate(p.get("equations",[]))])
    path=OUT/"kairos-atlas.pdf"
    c=canvas.Canvas(str(path),pagesize=A4,pageCompression=1)
    c.setTitle(data.get("title","Καιρός — διαγράμματα και εξισώσεις"))
    c.setAuthor("Καιρός · σχεδιαστική επεξεργασία")
    c.setSubject(data.get("subtitle","Τεχνικός άτλας"))
    cover(c,data);notation_and_contents(c,data)
    first_plate_page=c.getPageNumber()
    for p,f,e in zip(data["plates"],figures,equations):render_plate(c,p,f,e)
    back_matter(c,data)
    page_count=c.getPageNumber()-1
    c.save();write_markdown(data)
    report={"pdf":str(path),"plates":len(data["plates"]),"pages":page_count,"first_plate_page":first_plate_page,
            "svg_count":len(figures),"equation_count":sum(map(len,equations)),"overflow_checks":"passed"}
    try:
        from pypdf import PdfReader
        reader=PdfReader(str(path))
        if len(reader.pages)!=page_count:raise ValueError("Unexpected PDF page count")
        report["actual_pages"]=len(reader.pages)
        report["text_characters"]=sum(len(p.extract_text() or "") for p in reader.pages)
    except ImportError:
        report["pdf_parser"]="pypdf not installed; renderer count only"
    (TMP/"validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True))


if __name__=="__main__":main()
