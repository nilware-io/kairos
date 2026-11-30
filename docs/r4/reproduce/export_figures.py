"""Export the released r4 single-page vector PDFs to portable, outlined SVGs.

Requires Python 3.10+ and pypdfium2. No original project fonts are required or
redistributed: the glyph outlines already embedded in each input PDF become
ordinary SVG paths. Unsupported page objects or unrenderable visible characters
raise an error instead of producing silent blanks.

Usage: python export_figures.py --input figures --output rebuilt/svg
"""
from __future__ import annotations
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import pypdfium2 as pdfium
import pypdfium2.raw as raw

HERE=Path(__file__).resolve().parent
IDS=[f"{i:02d}" for i in range(1,25)]+[f"N{i:02d}" for i in range(1,16)]
SVG="http://www.w3.org/2000/svg"
ET.register_namespace("",SVG)
IDENTITY=(1.,0.,0.,1.,0.,0.)


def element(tag,attrs=None):
    return ET.Element(f"{{{SVG}}}{tag}",{k:str(v) for k,v in (attrs or {}).items()})


def number(v):
    return f"{float(v):.7f}".rstrip("0").rstrip(".") or "0"


def pointer(obj):return ct.cast(obj,ct.c_void_p).value


def multiply(a,b):
    aa,ab,ac,ad,ae,af=a;ba,bb,bc,bd,be,bf=b
    return (aa*ba+ac*bb,ab*ba+ad*bb,aa*bc+ac*bd,ab*bc+ad*bd,
            aa*be+ac*bf+ae,ab*be+ad*bf+af)


def matrix(obj):
    value=raw.FS_MATRIX()
    if not raw.FPDFPageObj_GetMatrix(obj,value):raise ValueError("Object matrix unavailable")
    return tuple(getattr(value,k) for k in "abcdef")


def transform(m):return "matrix("+" ".join(number(x) for x in m)+")"


def color(obj,stroke=False):
    rgba=[ct.c_uint() for _ in range(4)]
    fun=raw.FPDFPageObj_GetStrokeColor if stroke else raw.FPDFPageObj_GetFillColor
    if not fun(obj,*rgba):raise ValueError("Object color unavailable")
    return "#"+"".join(f"{p.value:02x}" for p in rgba[:3]),rgba[3].value/255


def path_data(count,get_segment):
    parts=[];curve=[]
    for i in range(count):
        segment=get_segment(i)
        if not segment:raise ValueError("Null vector path segment")
        x=ct.c_float();y=ct.c_float()
        if not raw.FPDFPathSegment_GetPoint(segment,x,y):raise ValueError("Unreadable vector point")
        point=f"{number(x.value)} {number(y.value)}"
        kind=raw.FPDFPathSegment_GetType(segment)
        if kind==raw.FPDF_SEGMENT_BEZIERTO:
            curve.append(point)
            if len(curve)==3:parts.append("C"+" ".join(curve));curve=[]
        elif kind==raw.FPDF_SEGMENT_MOVETO:
            if curve:raise ValueError("Incomplete Bezier before move")
            parts.append("M"+point)
        elif kind==raw.FPDF_SEGMENT_LINETO:
            if curve:raise ValueError("Incomplete Bezier before line")
            parts.append("L"+point)
        else:raise ValueError(f"Unsupported path-segment type {kind}")
        if raw.FPDFPathSegment_GetClose(segment):
            if curve:raise ValueError("Incomplete closed Bezier")
            parts.append("Z")
    if curve:raise ValueError("Incomplete final Bezier")
    return " ".join(parts)


class Exporter:
    def __init__(self,path,title=None,description=None):
        self.path=Path(path)
        self.doc=pdfium.PdfDocument(self.path)
        if len(self.doc)!=1:raise ValueError("A figure PDF must contain one page")
        self.page=self.doc[0];self.text=self.page.get_textpage()
        self.width,self.height=self.page.get_size()
        self.root=element("svg",{"width":number(self.width)+"pt","height":number(self.height)+"pt",
                                 "viewBox":f"0 0 {number(self.width)} {number(self.height)}","version":"1.1"})
        self.root.append(element("title"));self.root[-1].text=self.path.stem+" · "+(title or "Καιρός r4")
        self.root.append(element("desc"));self.root[-1].text=description or title or self.path.stem
        self.defs=element("defs");self.root.append(self.defs)
        self.body=element("g",{"transform":f"translate(0 {number(self.height)}) scale(1 -1)"})
        self.root.append(self.body)
        self.char_by_object={};self.seen=set();self.glyph_cache={}
        self.counts={"paths":0,"glyphs":0,"text_objects":0,"forms":0,"clips":0,"images":0}
        self.glyph_fonts=set()
        self.index_chars()

    def index_chars(self):
        for i in range(self.text.count_chars()):
            u=raw.FPDFText_GetUnicode(self.text,i)
            if raw.FPDFText_IsGenerated(self.text,i) or not u or chr(u).isspace():continue
            if raw.FPDFText_HasUnicodeMapError(self.text,i):
                raise ValueError(f"Unicode mapping error for character {i}")
            obj=raw.FPDFText_GetTextObject(self.text,i)
            if not obj:raise ValueError(f"Visible character {i} lacks text object")
            self.char_by_object.setdefault(pointer(obj),[]).append((i,u))

    def clip_group(self,obj,parent_matrix,parent):
        clip=raw.FPDFPageObj_GetClipPath(obj)
        if not clip:return parent
        count=raw.FPDFClipPath_CountPaths(clip)
        for j in range(max(0,count)):
            n=raw.FPDFClipPath_CountPathSegments(clip,j)
            if n<=0:continue
            d=path_data(n,lambda i:raw.FPDFClipPath_GetPathSegment(clip,j,i))
            ident=f"clip{self.counts['clips']}";self.counts["clips"]+=1
            definition=element("clipPath",{"id":ident,"clipPathUnits":"userSpaceOnUse"})
            definition.append(element("path",{"d":d,"transform":transform(parent_matrix)}))
            self.defs.append(definition)
            group=element("g",{"clip-path":f"url(#{ident})"});parent.append(group);parent=group
        return parent

    def text_object(self,obj,parent):
        chars=self.char_by_object.get(pointer(obj),[])
        if not chars:return
        mode=raw.FPDFTextObj_GetTextRenderMode(obj)
        if mode!=raw.FPDF_TEXTRENDERMODE_FILL:raise ValueError(f"Unsupported text render mode {mode}")
        font=raw.FPDFTextObj_GetFont(obj)
        if not font or not raw.FPDFFont_GetIsEmbedded(font):
            raise ValueError("Visible text requires its embedded source-PDF font")
        fill,alpha=color(obj)
        group=element("g",{"fill":fill,"fill-opacity":number(alpha),"data-role":"outlined-label"})
        label=element("title");label.text="".join(chr(u) for _,u in chars);group.append(label)
        parent.append(group)
        for i,u in chars:
            self.seen.add(i)
            size=raw.FPDFText_GetFontSize(self.text,i)
            key=(pointer(font),u,round(size,5))
            if key not in self.glyph_cache:
                glyph=raw.FPDFFont_GetGlyphPath(font,u,size)
                if not glyph:raise ValueError(f"No outline for visible U+{u:04X}")
                n=raw.FPDFGlyphPath_CountGlyphSegments(glyph)
                if n<=0:raise ValueError(f"Empty outline for visible U+{u:04X}")
                d=path_data(n,lambda j:raw.FPDFGlyphPath_GetGlyphPathSegment(glyph,j))
                gid=f"glyph{len(self.glyph_cache)}"
                self.defs.append(element("path",{"id":gid,"d":d}))
                self.glyph_cache[key]=gid
            m=raw.FS_MATRIX()
            if not raw.FPDFText_GetMatrix(self.text,i,m):raise ValueError("Character matrix unavailable")
            x=ct.c_double();y=ct.c_double()
            if not raw.FPDFText_GetCharOrigin(self.text,i,x,y):raise ValueError("Character origin unavailable")
            tm=(m.a*size,m.b*size,m.c*size,m.d*size,x.value,y.value)
            group.append(element("use",{"href":"#"+self.glyph_cache[key],"transform":transform(tm)}))
            self.counts["glyphs"]+=1
        self.counts["text_objects"]+=1

    def draw_object(self,obj,parent_matrix,parent,depth=0):
        if depth>24:raise ValueError("Excessive nested form depth")
        kind=raw.FPDFPageObj_GetType(obj)
        if kind==raw.FPDF_PAGEOBJ_TEXT:
            self.text_object(obj,self.clip_group(obj,parent_matrix,parent));return
        combined=multiply(parent_matrix,matrix(obj))
        if kind==raw.FPDF_PAGEOBJ_FORM:
            self.counts["forms"]+=1
            group=self.clip_group(obj,parent_matrix,parent)
            for i in range(raw.FPDFFormObj_CountObjects(obj)):
                self.draw_object(raw.FPDFFormObj_GetObject(obj,i),combined,group,depth+1)
            return
        if kind!=raw.FPDF_PAGEOBJ_PATH:
            raise ValueError(f"Unsupported page object type {kind}; raster fallback forbidden")
        n=raw.FPDFPath_CountSegments(obj)
        if n<=0:return
        d=path_data(n,lambda i:raw.FPDFPath_GetPathSegment(obj,i))
        fillmode=ct.c_int();stroke=ct.c_int()
        if not raw.FPDFPath_GetDrawMode(obj,fillmode,stroke):raise ValueError("Path paint mode unavailable")
        attrs={"d":d,"transform":transform(combined),"fill":"none","stroke":"none"}
        if fillmode.value:
            fill,alpha=color(obj);attrs.update(fill=fill,**{"fill-opacity":number(alpha),
                "fill-rule":"evenodd" if fillmode.value==raw.FPDF_FILLMODE_ALTERNATE else "nonzero"})
        if stroke.value:
            paint,alpha=color(obj,True);width=ct.c_float()
            if not raw.FPDFPageObj_GetStrokeWidth(obj,width):raise ValueError("Stroke width unavailable")
            attrs.update(stroke=paint,**{"stroke-opacity":number(alpha),"stroke-width":number(width.value),
                "stroke-linecap":{0:"butt",1:"round",2:"square"}[raw.FPDFPageObj_GetLineCap(obj)],
                "stroke-linejoin":{0:"miter",1:"round",2:"bevel"}[raw.FPDFPageObj_GetLineJoin(obj)]})
            count=raw.FPDFPageObj_GetDashCount(obj)
            if count>0:
                dash=(ct.c_float*count)()
                if not raw.FPDFPageObj_GetDashArray(obj,dash,count):raise ValueError("Stroke dash unavailable")
                phase=ct.c_float();raw.FPDFPageObj_GetDashPhase(obj,phase)
                attrs.update({"stroke-dasharray":" ".join(number(v) for v in dash),"stroke-dashoffset":number(phase.value)})
        self.clip_group(obj,parent_matrix,parent).append(element("path",attrs));self.counts["paths"]+=1

    def export(self,output):
        for i in range(raw.FPDFPage_CountObjects(self.page)):
            self.draw_object(raw.FPDFPage_GetObject(self.page,i),IDENTITY,self.body)
        expected={i for chars in self.char_by_object.values() for i,_ in chars}
        if self.seen!=expected:raise ValueError(f"Unexported visible characters: {sorted(expected-self.seen)}")
        if not self.counts["paths"] or not self.counts["glyphs"]:raise ValueError("Unexpected blank SVG")
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        ET.ElementTree(self.root).write(output,encoding="utf-8",xml_declaration=True)
        validate_svg(output)
        result={"id":self.path.stem,"file":output.name,"source_pdf":self.path.name,
                "source_sha256":hashlib.sha256(self.path.read_bytes()).hexdigest(),
                "svg_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
                "width_pt":self.width,"height_pt":self.height,**self.counts,
                "external_references":0,"font_files":0,"missing_glyphs":0}
        self.text.close();self.page.close();self.doc.close()
        return result


def validate_svg(path):
    root=ET.parse(path).getroot();ids={e.get("id") for e in root.iter() if e.get("id")}
    for e in root.iter():
        if e.tag.rsplit("}",1)[-1] in {"image","text","script","foreignObject","font","font-face"}:
            raise ValueError(f"Nonportable or raster SVG element: {e.tag}")
        for key,value in e.attrib.items():
            if key.rsplit("}",1)[-1]=="href" and (not value.startswith("#") or value[1:] not in ids):
                raise ValueError(f"Broken or external SVG reference: {value}")
            if "url(" in value and (not value.startswith("url(#") or value[5:-1] not in ids):
                raise ValueError(f"Broken or external SVG resource: {value}")
            if "file:" in value.lower() or ":\\" in value or "/Users/" in value:
                raise ValueError("Host-specific path in SVG")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=HERE.parent/"figures")
    parser.add_argument("--output",type=Path,default=HERE.parent/"rebuilt"/"svg")
    parser.add_argument("--ids",nargs="*",default=IDS)
    args=parser.parse_args();results=[]
    root=HERE.parent
    titles={row["id"]:row["title"] for row in json.loads((root/"metadata/manifest.json").read_text(encoding="utf8"))["figures"]}
    summaries={}
    for source in [root/"atlas_content.json", root/"metadata/r4-figures.json"]:
        for plate in json.loads(source.read_text(encoding="utf8"))["plates"]:
            summaries[plate["id"]]=plate.get("summary")
    for ident in args.ids:
        results.append(Exporter(args.input/(ident+".pdf"),titles[ident],summaries.get(ident)).export(args.output/(ident+".svg")))
        print(ident,flush=True)
    manifest={"engine":"PDFium vector paths and embedded glyph outlines via pypdfium2",
              "count":len(results),"complete_set":args.ids==IDS,"figures":results}
    (args.output.parent/"figure-export-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"count":len(results),"output":str(args.output)}))


if __name__=="__main__":main()
