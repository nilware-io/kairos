"""Editable vector diagrams N05–N19 for Καιρός Ο5β.

The JSON contains labels, data-flow routes and explanatory text. The atlas imports
drawings() after registering its text fonts. For standalone export run this file
with --output and, for outlined SVG, --svg-exporter reproduce/export_figures.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

HERE = Path(__file__).resolve().parent
INK = "#163B46"
TEAL = "#087A78"
GRAY = "#647B81"
PALETTES = {
    "neutral": ("#FFFFFF", "#C3D3D6", INK, "#435F69"),
    "teal": ("#EAF6F2", "#97C9BB", "#105B55", "#365F58"),
    "blue": ("#E9F3F7", "#A9C8D4", "#17485B", "#3E5E6A"),
    "ochre": ("#FCF3E5", "#DBC49B", "#70512D", "#705C41"),
    "light": ("#F3F6F7", "#CDD8DA", INK, "#425B63"),
}


def load_data(path=None):
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for candidate in (HERE / "plates.json", HERE.parent / "metadata/o5b-figures.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8-sig"))
    raise FileNotFoundError("Supply --data or install metadata/o5b-figures.json.")


def register_fonts(regular=None, bold=None):
    if "DVS" in pdfmetrics.getRegisteredFontNames() and "DVS-Bold" in pdfmetrics.getRegisteredFontNames():
        return
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        (windows_fonts / "arial.ttf", windows_fonts / "arialbd.ttf"),
        (Path("/Library/Fonts/Arial.ttf"), Path("/Library/Fonts/Arial Bold.ttf")),
        (Path("/System/Library/Fonts/Supplemental/Arial.ttf"), Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    ]
    if regular is not None and bold is not None:
        candidates.insert(0, (Path(regular), Path(bold)))
    for first, second in candidates:
        if first.is_file() and second.is_file():
            pdfmetrics.registerFont(TTFont("DVS", str(first)))
            pdfmetrics.registerFont(TTFont("DVS-Bold", str(second)))
            return
    raise FileNotFoundError("Supply --regular and --bold paths for Greek-capable TrueType fonts.")


class PlateDrawing:
    """Use editable, top-down page coordinates for text and edges."""
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.graphic = Drawing(width, height)
        self.rect(0, 0, width, height, "#FFFFFF")

    def rect(self, x, y, width, height, fill, border=None, radius=0):
        self.graphic.add(Rect(x, self.height-y-height, width, height,
                              rx=radius, ry=radius, fillColor=HexColor(fill),
                              strokeColor=HexColor(border) if border else None, strokeWidth=1.2))

    def text(self, x, baseline, value, size, color=INK, bold=False, limit=None):
        name = "DVS-Bold" if bold else "DVS"
        if limit is not None:
            measured = pdfmetrics.stringWidth(value, name, size)
            if measured > limit:
                size *= limit / measured
            if size < 10.3:
                raise ValueError(f"Text below minimum readable size: {value}, {size:.1f}")
        self.graphic.add(String(x, self.height-baseline, value, fontName=name,
                                fontSize=size, fillColor=HexColor(color)))

    def arrow(self, edge):
        points = [(x, self.height-y) for x, y in edge["points"]]
        color = HexColor(GRAY if edge.get("muted") else TEAL)
        for (x, y), (u, v) in zip(points, points[1:]):
            self.graphic.add(Line(x,y,u,v,strokeColor=color,strokeWidth=1.7,
                                  strokeDashArray=[5,3] if edge.get("muted") else None))
        (x,y),(u,v) = points[-2:]
        length = math.hypot(u-x,v-y)
        dx,dy=(u-x)/length,(v-y)/length
        bx,by=u-8*dx,v-8*dy
        self.graphic.add(Polygon([u,v,bx+3.7*dy,by-3.7*dx,bx-3.7*dy,by+3.7*dx],
                                fillColor=color,strokeColor=None))

    def card(self, box):
        x,y,w,h = (box[name] for name in ("x","y","w","h"))
        bg, border, title, body = PALETTES[box["style"]]
        self.rect(x,y,w,h,bg,border,6)
        lines = box["body"]
        first = y + h/2 - 7.65*len(lines) + 4.1
        self.text(x+11, first, box["heading"], 15.1, title, True, w-22)
        for row, value in enumerate(lines,1):
            self.text(x+11,first+16*row,value,12.8,body,False,w-22)

    def table(self, specification):
        widths = [164,235,297]
        x_positions = [12,176,411]
        heights = [51,51,55,55]
        self.rect(12,17,696,40,"#E1EDED",radius=4)
        for x,title in zip(x_positions,specification["headings"]):
            self.text(x+10,43,title,15.0,INK,True)
        top = 57
        for index,(values,h) in enumerate(zip(specification["rows"],heights)):
            self.rect(12,top,696,h,"#F2F7F7" if index%2==0 else "#FFFFFF")
            self.rect(12,top+h-1,696,1,"#D8E3E3")
            for col,(x,w,value) in enumerate(zip(x_positions,widths,values)):
                face = "DVS-Bold" if col==0 else "DVS"
                lines = simpleSplit(value,face,14.1,w-24)
                first = top + (h-17*len(lines))/2 + 13.5
                for i,line in enumerate(lines):
                    self.text(x+10,first+17*i,line,14.1,TEAL if col==0 else INK,col==0,w-19)
            top += h

    def line(self, x, y, u, v, color=GRAY, thickness=1, dashed=False):
        self.graphic.add(Line(x, self.height-y, u, self.height-v,
            strokeColor=HexColor(color),strokeWidth=thickness,strokeDashArray=[4,3] if dashed else None))

    def grid(self, spec, top=None):
        top = spec.get("top", 16) if top is None else top
        widths = spec["widths"]
        ys = spec.get("row_heights", [38]*(len(spec["rows"])+1))
        if len(ys)!=len(spec["rows"])+1 or abs(sum(widths)-696)>0.01:
            raise ValueError("Check table dimensions")
        for i, (columns,h) in enumerate(zip([spec["headings"]]+spec["rows"],ys)):
            if len(columns)!=len(widths): raise ValueError("Check table column count")
            x = 12
            self.rect(x,top,696,h,"#DBEBEB" if i==0 else "#F0F6F5" if i%2 else "#FFFFFF")
            for j,(w,cell) in enumerate(zip(widths,columns)):
                bold = i==0 or j==0
                size = spec.get("size",14) if i else spec.get("header_size",13.7)
                face = "DVS-Bold" if bold else "DVS"
                lines = [s for part in cell.split("\n") for s in simpleSplit(part,face,size,w-18)]
                step=size*1.15
                if step*len(lines)>h-2: raise ValueError(f"Table cell overflow: {cell}")
                y=top+(h-step*len(lines))/2+size
                for n,s in enumerate(lines):
                    self.text(x+8,y+n*step,s,size,TEAL if j==0 and i else INK,bold,w-15)
                x+=w
            top+=h
            self.line(12,top,708,top,"#C9DBDC",.65)
        for index,value in enumerate(spec.get("foot",[])):
            self.text(13,top+20+index*19,value,13.3,GRAY,False,693)

    def deadline(self, spec):
        left,right,top,bottom=64,695,45,181
        x=lambda t:left+(right-left)*t/spec["deadline"]
        y=lambda e:bottom-(bottom-top)*e
        self.text(13,21,"Κατώφλι κινδύνου ε(t)",14.5,INK,True)
        palette=[TEAL,"#9B582E"]
        for k,c in enumerate(spec["ratios"]):
            sx=390+143*k
            self.line(sx,17,sx+25,17,palette[k],2.4,k==1)
            self.text(sx+31,22,"Λόγος "+str(c),14,palette[k],True)
        for e in [0,.25,.5,.75,1]:
            self.line(left,y(e),right,y(e),"#D4E0E1",.8)
            self.text(14,y(e)+4,("%g"%e).replace(".",","),12.6,GRAY)
        for t in range(0,51,10):
            self.line(x(t),bottom,x(t),bottom+4,GRAY)
            self.text(x(t)-6,bottom+19,str(t),12.6,GRAY)
        vals=[]
        for k,c in enumerate(spec["ratios"]):
            points=[]
            for i in range(201):
                t=spec["deadline"]*i/200
                remain=spec["deadline"]-t
                tail=1 if remain<=0 else .5*math.erfc(math.log(remain/spec["median"])/(math.sqrt(2)*spec["sigma"]))
                points.append((x(t),y(min(1,spec["deep_risk"]+c*tail))))
            for p,q in zip(points,points[1:]):
                if k==0 or (p[0]//7)%2==0:
                    self.line(*p,*q,palette[k],2.4)
        self.text(273,222,"Χρόνος από την είσοδο (ms)",13,INK,True)
        self.grid(spec["values"],top=233)

    def timeline(self,spec):
        x0,x1=169,688
        x=lambda t:x0+(x1-x0)*t/90
        for t in (0,10,20,30,40,50,60,70,80,90):
            self.line(x(t),40,x(t),172,"#CDDBDE",.8)
            self.text(x(t)-5,192,str(t),12.4,GRAY)
        self.text(12,22,"Διάρκεια πλαισίου εισόδου (ms)",15,INK,True)
        for i,(title,time,color) in enumerate(spec["frames"]):
            y=50+i*45
            self.text(13,y+15,title,14.4,INK,True,146)
            self.rect(x0,y,x(time)-x0,20,color,radius=2)
            self.text(x(time)+6,y+15,str(time)+" ms",12.7,INK,True)
        self.line(x(spec["deadline"]),37,x(spec["deadline"]),168,"#A34C36",2,True)
        self.text(x(spec["deadline"])+4,33,"Προθεσμία 50 ms",13.1,"#8D432F",True)
        self.grid(spec["choices"],top=205)


def drawings(data_path=None):
    register_fonts()
    data = load_data(data_path)
    result = {}
    for plate in data["plates"]:
        drawing = PlateDrawing(data["width"], data["height"])
        diagram = plate["diagram"]
        if diagram["kind"] == "table":
            drawing.table(diagram)
        elif diagram["kind"] == "grid":
            drawing.grid(diagram)
        elif diagram["kind"] == "deadline":
            drawing.deadline(diagram)
        elif diagram["kind"] == "timeline":
            drawing.timeline(diagram)
        else:
            for edge in diagram["edges"]:
                drawing.arrow(edge)
            for card in diagram["cards"]:
                drawing.card(card)
            for label in diagram["labels"]:
                drawing.text(label["x"], label["y"], label["text"], 12.7, GRAY, True,
                             drawing.width - label["x"] - 8)
        result[plate["id"]] = drawing.graphic
    return result


def load_exporter(path):
    spec = importlib.util.spec_from_file_location("kairos_vector_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Exporter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regular", type=Path)
    parser.add_argument("--bold", type=Path)
    parser.add_argument("--svg-exporter", type=Path, help="Path to the package's export_figures.py")
    args = parser.parse_args()
    register_fonts(args.regular,args.bold)
    figures = drawings(args.data)
    metadata = {p["id"]:p for p in load_data(args.data)["plates"]}
    args.output.mkdir(parents=True,exist_ok=True)
    exporter = load_exporter(args.svg_exporter) if args.svg_exporter else None
    for ident, graphic in figures.items():
        pdf = args.output / f"{ident}.pdf"
        renderPDF.drawToFile(graphic,str(pdf),title=metadata[ident]["title"])
        if exporter:
            svg = args.output / f"{ident}.svg"
            exporter(pdf).export(svg)
            tree = ET.parse(svg)
            root = tree.getroot()
            ns = "{http://www.w3.org/2000/svg}"
            root.find(ns+"title").text = ident + " · " + metadata[ident]["title"]
            root.find(ns+"desc").text = metadata[ident]["summary"]
            tree.write(svg,encoding="utf-8",xml_declaration=True)
        print(ident)


if __name__ == "__main__":
    main()
