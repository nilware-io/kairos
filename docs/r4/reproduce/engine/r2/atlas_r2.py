"""Revision r2 of the complete Kairos atlas.

Public API:
    drawings() -> {"01": Drawing, ..., "N04": Drawing}
    figure_title(id) -> str
    build_atlas(output_path=None) -> page/figure manifest

Edition-1/edition-2 inputs are read only. All generated files live under r2.
"""
from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
WORK=HERE/"work"
FIGDIR=HERE/"figures"
sys.path.insert(0,str(BASE))

import build_atlas as old
import atlas_plots
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.graphics import renderPDF,renderSVG
from reportlab.graphics.shapes import Drawing,Group,String,Rect,Line,Circle
from reportlab.platypus import Paragraph
from pypdf import PdfReader

DATA=None
DRAWINGS={}
EDITOR=None
MATH=None
NEW=None
INK="#173E49";TEAL="#087F8C";MUTED="#536B79";NULL="#AE593A"
CW=old.CW
MARGIN=old.MARGIN
H=A4[1]
BOTTOM=48


def module_from_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def initialize():
    global EDITOR,MATH,NEW
    WORK.mkdir(parents=True,exist_ok=True);FIGDIR.mkdir(parents=True,exist_ok=True)
    old.initialize()
    if EDITOR is None:EDITOR=module_from_file("kairos_r2_editorial",HERE/"editorial.py")
    if MATH is None:MATH=module_from_file("kairos_r2_math",HERE/"math_r2.py")
    if NEW is None:NEW=module_from_file("kairos_r2_newfig_base",BASE/"v2"/"new_figures.py")


def clean(text,context="atlas"):
    return EDITOR.clean_text(str(text),context=context)


def impersonal(text):
    swaps={
        "είναι δική μου συμπλήρωση":"είναι πρόσθετη σχεδιαστική πρόταση",
        "Προτιμώ περάτωση":"Προτείνεται περάτωση",
        "Ερμηνεύω πρώτα την πίεση":"Η πίεση ερμηνεύεται αρχικά",
        "Προτιμώ Α:":"Προτείνεται η εκδοχή Α:",
        "Προτείνω ίδια μικρή βάση":"Προτείνεται η ίδια μικρή βάση",
        "δική μας σχεδιαστική εφαρμογή":"σχεδιαστική εφαρμογή του Καιρού",
        "Δεν υποθέτουμε ότι ελέγχει":"Δεν προϋποτίθεται ότι ελέγχει",
        "Συγκρίνουμε ίδιες μονάδες":"Συγκρίνονται ίδιες μονάδες",
    }
    for a,b in swaps.items():text=text.replace(a,b)
    return text


def human_transform(obj,key=""):
    if isinstance(obj,list):return [human_transform(x,key) for x in obj]
    if isinstance(obj,dict):
        return {k:(v if k in {"tex","display","url","id","plot","from","to","style","color"}
                          or (k=="title" and "url" in obj)
                      else human_transform(v,k)) for k,v in obj.items()}
    if isinstance(obj,str):return clean(impersonal(obj))
    return obj


def prepare_content():
    global DATA
    if DATA is not None:return DATA
    initialize()
    original=json.loads((BASE/"atlas_content.json").read_text(encoding="utf-8"))
    data=EDITOR.clean_atlas(copy.deepcopy(original))
    data=human_transform(data)
    data["title"]="ΚΑΙΡΟΣ r2"
    data["subtitle"]="Διαγράμματα, εξισώσεις και τεχνικές συνθέσεις για τον Στέλιο"
    data["intro"]=data["intro"].replace("Κάθε σελίδα περιέχει", "Κάθε αρχική σελίδα διαγράμματος περιέχει")
    plates={p["id"]:p for p in data["plates"]}
    # The previous semantic-to-output gap was shorter than the arrowhead/shrink.
    p=plates["01"]
    p["summary"]=p["summary"].replace("είναι πρόσθετη σχεδιαστική πρόταση", "είναι συμπλήρωση του τόμου")
    for node in p["diagram"]["nodes"]:
        if node["id"]=="in":node.update(y=4.05,h=.60)
        elif node["id"]=="ac":node.update(y=3.18,h=.60)
        elif node["id"] in {"sp","mu","env"}:node.update(y=2.25,h=.60)
        elif node["id"]=="sem":node.update(y=1.30,h=.66)
        elif node["id"]=="out":node.update(y=.33,h=.54)
    # Source-grounded 12:35/12:36 clarification, aligned with P05.10.
    p=plates["07"]
    original07_summary=p["summary"]
    original07_notes=copy.deepcopy(p["notes"])
    p.update(title="Από τον κτύπο στον ρυθμό διέγερσης",tag="Χρονικά σήματα, πραγματικό έργο και ασφαλής δέσμευση",
             source="[S1] Καιρός · Ο καρδιακός ρυθμός και η τροφοδοσία · 29/11, 12:35–12:36 · προσθήκη P05.10",
             summary="Πακέτα δικτύου, ολοκληρώσεις RDMA και διακοπές συσκευών αποτελούν χωριστές πηγές διέγερσης. Παράλληλα καταγράφονται ο πραγματικός χρόνος και οι ολοκληρωμένες πράξεις ανά επίπεδο. Η εξωτερική διέγερση δεν παρακάμπτει τους ελέγχους ετοιμότητας και δικαιωμάτων.")
    p["diagram"]={"nodes":[
        {"id":"io","label":"Δίκτυο / RDMA / διακοπές συσκευών","x":2,"y":4.00,"w":3.6,"h":.64},
        {"id":"exc","label":"Ρυθμός εισόδου · προτεινόμενη φάση","x":2,"y":2.95,"w":3.6,"h":.64},
        {"id":"clock","label":"Ρολόι πράξεων ανά επίπεδο: χρόνος, διάρκεια, πράξεις","x":2,"y":1.42,"w":3.6,"h":.86,"color":"blue"},
        {"id":"buf","label":"Συνεχής είσοδος → προσωρινή μνήμη","x":7.15,"y":4.00,"w":4.8,"h":.64},
        {"id":"snap","label":"Στιγμιότυπο κτύπου / έλεγχοι δέσμευσης","x":7.15,"y":3.10,"w":4.8,"h":.64},
        {"id":"fast","label":"Γρήγορη εργασία","x":5.75,"y":1.92,"w":2.35,"h":.64},
        {"id":"slow","label":"Αργή εργασία","x":8.60,"y":1.92,"w":2.35,"h":.64},
        {"id":"ready","label":"Β · δέσμευση έτοιμων","x":5.75,"y":.65,"w":2.35,"h":.64},
        {"id":"bar","label":"Α · αναμονή όλων","x":8.60,"y":.65,"w":2.35,"h":.64,"color":"gold"}],
        "edges":[{"from":"io","to":"exc"},
                 {"from":"exc","to":"snap","style":"dashed","label":"πρόταση","label_x":4.3,"label_y":3.20},
                 {"from":"clock","to":"snap","style":"dashed","rad":.35,"label":"μετρημένο έργο","label_x":3.6,"label_y":2.25},
                 {"from":"buf","to":"snap"},{"from":"snap","to":"fast"},{"from":"snap","to":"slow"},
                 {"from":"fast","to":"ready"},{"from":"slow","to":"bar"},
                 {"from":"fast","to":"bar","style":"dashed","label":"φραγμός","label_x":7.0,"label_y":1.50},
                 {"from":"slow","to":"snap","style":"dashed","rad":-.85,"label":"επόμενος κτύπος","label_x":8.85,"label_y":2.55}],
        "labels":[{"text":"Η διέγερση δεν επιβάλλει δέσμευση.","x":2.0,"y":.46,"size":10}]}
    addition=module_from_file("kairos_r2_p05_atlas",HERE/"p05_addition.py")
    extra=copy.deepcopy(addition.SECTION["equations"][0])
    extra["note"]="Nₐ: καταγεγραμμένα συμβάντα της πηγής a. Το παράθυρο wₐ>0 μετριέται σε δευτερόλεπτα και t₀≥maxₐwₐ. Η φάση είναι προαιρετική σύμβαση, όχι απόδειξη φυσικής περιοδικότητας."
    p["equations"].append(extra)
    p["summary"]=original07_summary+" "+p["summary"]
    p["notes"]=["Η καταγραφή χℓn=(tₙ, Δtℓn, ΔCℓn) κρατά χωριστά χρόνο, διάρκεια και έργο. Ο αρχικός προγραμματισμός φH του κτύπου διατηρείται.",
                 "Η είσοδος συλλέγεται συνεχώς. Δέσμευση επιτρέπεται μόνο με έτοιμες εξαρτήσεις, αιτιότητα, κατάλληλη έκδοση, δικαιώματα και διαθέσιμο προϋπολογισμό."]
    p["notes"]=original07_notes+p["notes"]
    # Canonical global source identifiers: S1 design, S2 prototype, S3 brief.
    refs=data["references"]
    if not any(r.get("id")=="S2" for r in refs):
        refs.insert(1,{"id":"S2","title":EDITOR.SOURCE_TITLES["S2"]})
    if not any(r.get("id")=="T" for r in refs):
        refs.append({"id":"T","title":"Vaswani et al. (2017) · Attention Is All You Need","url":"https://arxiv.org/abs/1706.03762","note":"Μαθηματική και αρχιτεκτονική αφετηρία για προσοχή, πολλαπλές κεφαλές και υπολειμματικές συνδέσεις. Δεν τεκμηριώνει αυτομάτως τις πρόσθετες προτάσεις του Καιρού."})
    for ref in refs:
        if ref.get("id") in EDITOR.SOURCE_TITLES:
            sid=ref["id"];ref.clear();ref.update(id=sid,title=EDITOR.SOURCE_TITLES[sid])
        if "chatgpt.com/library" in ref.get("url",""):ref["url"]=""
    for plate in data["plates"]:
        locator=plate["source"].removeprefix("[S1] ").removeprefix("Καιρός · ")
        if plate["id"]=="02":
            design,brief=locator.split(" · Brief · ",1)
            plate["source"]=(f"[S1] {EDITOR.SOURCE_TITLES['S1']} · Ενότητα: {design} · "
                             f"[S3] {EDITOR.SOURCE_TITLES['S3']} · Ενότητα: {brief}")
        else:
            plate["source"]=f"[S1] {EDITOR.SOURCE_TITLES['S1']} · Ενότητα: {locator}"
    data["plates"]=sorted(data["plates"],key=lambda x:int(x["id"]))
    data=human_transform(data)
    DATA=data
    (HERE/"atlas_content.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    return DATA


# Exact mathematical fragments embedded within figure text.  Prose stays in the
# body font; these fragments use the same KaTeX vector engine as the displays.
FRAGMENTS={
    "q(s | t1)":r"q(s\mid t_1)","q(s | t2)":r"q(s\mid t_2)","q(s | t3)":r"q(s\mid t_3)",
    "τ0+(τi−τ0)/a":r"\tau_0+(\tau_i-\tau_0)/a","(xi, τi)":r"(x_i,\tau_i)",
    "α = c, με c = max p":r"\alpha=c,\quad c=\max p","α = c exp(−h / 4 s)":r"\alpha=c\exp[-h/(4\,\mathrm{s})]",
    "R = |cos(δ / 2)|":r"R=|\cos(\delta/2)|","ρ = 0,5":r"\rho=0.5","ρ = 1":r"\rho=1","ρ = 2":r"\rho=2",
    "Re(zi), Im(zi)":r"\operatorname{Re}(z_i),\operatorname{Im}(z_i)",
    "Wv+1":r"W_{v+1}","W0":r"W_0","Wv":r"W_v","φr":r"\phi_r","uℓ":r"u_\ell",
    "τi":r"\tau_i","hj":r"h_j","zi":r"z_i","e1":r"e_1","e2":r"e_2","e3":r"e_3",
    "x(τ)":r"x(\tau)","d → r":r"d\to r","r → d":r"r\to d","h′":r"h'",
}


def inline_math_string(shape):
    text=shape.text
    patterns=[p for p in sorted(FRAGMENTS,key=len,reverse=True) if p in text]
    if not patterns:return shape
    pattern=re.compile("("+"|".join(re.escape(p) for p in patterns)+")")
    pieces=pattern.split(text);segments=[];total=0
    fs=shape.fontSize
    for piece in pieces:
        if not piece:continue
        if piece in FRAGMENTS:
            drawing=MATH.equation_drawing(FRAGMENTS[piece],maxwidth=400,font_size=fs)
            # Display APIs reserve their requested line width.  A figure label
            # must instead advance by the actual compact glyph/PDF box.
            if hasattr(drawing,"_math_r2"):
                drawing.width=float(drawing._math_r2["width"])
            if drawing.height>fs*1.50:
                scale=fs*1.50/drawing.height
                group=Group(drawing);group.scale(scale,scale)
                width=drawing.width*scale;height=drawing.height*scale
                segments.append((group,width,height,True))
            else:segments.append((drawing,drawing.width,drawing.height,True))
        else:
            width=pdfmetrics.stringWidth(piece,shape.fontName,fs)
            segments.append((piece,width,fs,False))
        total+=segments[-1][1]
    anchor=getattr(shape,"textAnchor","start")
    x=shape.x-(total/2 if anchor=="middle" else total if anchor=="end" else 0)
    group=Group()
    for obj,width,height,is_math in segments:
        if is_math:
            element=Group(obj);element.translate(x,shape.y-height*.20);group.add(element)
        else:group.add(String(x,shape.y,obj,fontName=shape.fontName,fontSize=fs,fillColor=shape.fillColor))
        x+=width
    return group


def clean_drawing(drawing):
    def walk(parent):
        children=getattr(parent,"contents",None)
        if children is None:return
        for index,shape in enumerate(list(children)):
            if isinstance(shape,String):
                shape.text=clean(shape.text,"diagram")
                if len(shape.text)>70 and shape.y<24:
                    width=drawing.width-36
                    lines=simpleSplit(shape.text,shape.fontName,shape.fontSize,width)
                    if len(lines)>1:
                        group=Group();leading=shape.fontSize*1.15
                        for row,line in enumerate(lines):
                            group.add(String(drawing.width/2,shape.y+(len(lines)-row-1)*leading,line,
                                             fontName=shape.fontName,fontSize=shape.fontSize,textAnchor="middle",fillColor=shape.fillColor))
                        parent.contents[index]=group
                        continue
                # A translated label should remain within its existing allocated width.
                parent.contents[index]=inline_math_string(shape)
            else:walk(shape)
    walk(drawing)
    return drawing


def measured_results_drawing():
    data=NEW.validation_data();d=Drawing(720,320)
    x0,x1=120,480;lo,hi=.50,.70
    def label(x,y,text,size=11,anchor="start",color=INK,bold=False):
        d.add(String(x,y,clean(text,"diagram"),fontName="DVS-Bold" if bold else "DVS",fontSize=size,textAnchor=anchor,fillColor=HexColor(color)))
    label(15,304,f"{data['design']['groups']} ομάδες · {data['design']['folds']} πτυχές ελέγχου · {data['design']['total_decisions']:,} αποφάσεις εκτός εκπαίδευσης",11)
    d.add(Circle(21,277,3.5,fillColor=HexColor(TEAL),strokeColor=None));label(32,273,"Κύρια: πληροφοριακός χρόνος / φάση",10)
    d.add(Rect(379,273,7,7,fillColor=HexColor(NULL),strokeColor=None));label(392,273,"Χρονικά ουδέτερος στόχος",10)
    label(15,249,"Χαρακτηριστικά",10,bold=True);label(569,249,"Κύρια",10,anchor="end",color=TEAL,bold=True);label(662,249,"Ουδέτερη",10,anchor="end",color=NULL,bold=True)
    for tick in (.50,.55,.60,.65,.70):
        x=x0+(tick-lo)/(hi-lo)*(x1-x0)
        d.add(Line(x,57,x,237,strokeColor=HexColor("#D4E0E6"),strokeWidth=.65))
        label(x,41,f"{tick:.2f}",9,anchor="middle",color=MUTED)
    d.add(Line(x0,57,x1,57,strokeColor=HexColor(MUTED),strokeWidth=.7))
    for row,model in enumerate(NEW.RESULT_MODELS):
        y=220-row*48
        main=data["aggregate_oof_metrics"]["main"][model]["log_loss"]
        null=data["aggregate_oof_metrics"]["timing_null"][model]["log_loss"]
        xm=x0+(main-lo)/(hi-lo)*(x1-x0);xn=x0+(null-lo)/(hi-lo)*(x1-x0)
        label(15,y-4,model,12,bold=True)
        d.add(Line(xm,y,xn,y,strokeColor=HexColor("#A8BDC5"),strokeWidth=1))
        d.add(Circle(xm,y,4,fillColor=HexColor(TEAL),strokeColor=None))
        d.add(Rect(xn-4,y-4,8,8,fillColor=HexColor(NULL),strokeColor=None))
        label(569,y-4,f"{main:.4f}",12,anchor="end",color=TEAL,bold=True)
        label(662,y-4,f"{null:.4f}",12,anchor="end",color=NULL,bold=True)
    label((x0+x1)/2,15,"Λογαριθμική απώλεια (nats ανά απόφαση) · μικρότερη τιμή είναι καλύτερη",10,anchor="middle",bold=True)
    result=Drawing(720,344)
    plot=Group(*d.contents);plot.translate(0,24);result.add(plot)
    glossary="S: θέση · W: παρατηρημένο διάστημα + χρόνος · P: φάση γνωστού ταλαντωτή"
    result.add(String(10,10,glossary,fontName="DVS",fontSize=10.5,fillColor=HexColor(INK)))
    return result


def drawings():
    if DRAWINGS:return DRAWINGS
    data=prepare_content()
    for plate in data["plates"]:
        figure=atlas_plots.draw_plot(plate["plot"]) if plate.get("plot") else old.render_diagram(plate["diagram"])
        DRAWINGS[plate["id"]]=clean_drawing(figure)
    for fid,figure in NEW.drawings().items():
        DRAWINGS[fid]=clean_drawing(measured_results_drawing() if fid=="N04" else figure)
    return DRAWINGS


def figure_title(fid):
    data=prepare_content()
    for plate in data["plates"]:
        if plate["id"]==str(fid):return plate["title"]
    return clean(NEW.TITLES[str(fid)],"title")


def original_explanations():
    """Read all original supplement prose without executing its legacy renderer."""
    tree=ast.parse((BASE/"v2"/"new_figures.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="explanations" for t in node.targets):
            return human_transform(ast.literal_eval(node.value))
    raise ValueError("Original supplement explanations were not found")


def extra_plates():
    explanations=original_explanations()
    return [{"id":fid,"title":figure_title(fid),"tag":"",
             "summary":"","equations":[],"notes":[],
             "paragraphs":explanations[fid],"source":""}
            for fid in ("N01","N02","N03","N04")]


def page_base(c,section="ΚΑΙΡΟΣ r2 / ΔΙΑΓΡΑΜΜΑΤΑ ΚΑΙ ΕΞΙΣΩΣΕΙΣ"):
    c.setFillColor(HexColor(TEAL));c.rect(0,H-7,A4[0],7,fill=1,stroke=0)
    c.setFont("DVS",7.3);c.setFillColor(HexColor(MUTED));c.drawString(MARGIN,H-30,section)
    c.setStrokeColor(HexColor("#D8E3E8"));c.setLineWidth(.6);c.line(MARGIN,36,A4[0]-MARGIN,36)
    c.setFont("DVS",7.2);c.drawString(MARGIN,23,"Καιρός r2 · σχεδιασμός, εξισώσεις και έλεγχοι")
    # Physical folios belong to the parent volume assembler; never duplicate them.


def pheight(text,size=9.4,leading=None,width=CW):
    return old.paragraph(clean(text),size=size,leading=leading,width=width)


def draw_p(c,text,y,size=9.4,leading=None,width=CW,x=MARGIN,color=INK,bold=False):
    return old.draw_p(c,clean(text),x,y,width=width,size=size,leading=leading,color=color,bold=bold)


def draw_title(c,text,size=21):
    return draw_p(c,text,H-61,size=size,leading=size*1.19,bold=True)


def record(pages,c,ident,kind,title):
    pages.append({"id":ident,"kind":kind,"title":title,"raw_page":c.getPageNumber()})


def front(c,data,pages):
    record(pages,c,"cover","cover",data["title"]);page_base(c,"ΚΑΙΡΟΣ r2 / ΕΝΙΑΙΟΣ ΤΕΧΝΙΚΟΣ ΤΟΜΟΣ")
    y=draw_p(c,data["title"],H-110,size=34,leading=42,bold=True)-18
    y=draw_p(c,data["subtitle"],y,size=19,leading=26,color=TEAL)-24
    glossary=EDITOR.glossary_note()
    if isinstance(glossary,(list,tuple)):glossary="\n".join(map(str,glossary))
    _,gh=old.paragraph(glossary,9,12.3,width=CW)
    _,intro_h=pheight(data["intro"],10.3,14.6)
    cover_count="28 θεματικές απεικονίσεις με τις αντίστοιχες μαθηματικές σχέσεις."
    cover_caveat="Οι εξισώσεις αποτελούν προτεινόμενες σχεδιαστικές υποθέσεις, εκτός όπου δηλώνεται καθιερωμένος μηχανισμός. Οι σχηματικές καμπύλες δεν είναι πειραματικά αποτελέσματα· το Ν04 παρουσιάζει χωριστά μετρήσεις συνθετικής επικύρωσης."
    _,cch=pheight(cover_count,9.6,13.2)
    _,cah=pheight(cover_caveat,9.6,13.2)
    glossary_on_cover=y-gh-intro_h-cch-cah-54>BOTTOM+8
    if glossary_on_cover:
        # Do not clean this one note: its single English glosses are intentional.
        y=old.draw_p(c,glossary,MARGIN,y,size=9,leading=12.3,color=MUTED)-15
    y=draw_p(c,data["intro"],y,size=10.3,leading=14.6)-15
    y=draw_p(c,cover_count,y,size=9.6,leading=13.2,color=MUTED)-12
    y=draw_p(c,cover_caveat,y,size=9.6,leading=13.2,color=MUTED)
    if y<BOTTOM:raise ValueError("Cover explanation exceeds available height")
    c.showPage()
    record(pages,c,"symbols","symbols","Σύμβολα και συμβάσεις");page_base(c)
    y=draw_title(c,"Σύμβολα και συμβάσεις")-20
    if not glossary_on_cover:
        y=old.draw_p(c,glossary,MARGIN,y,size=9,leading=12.3,color=MUTED)-17
    y=draw_p(c,"Κύρια ερμηνεία: επιλογή υλοποίησης. Εναλλακτική: διαφορετικό μοντέλο της ίδιας ασαφούς περιγραφής. Πρόταση: πρόσθετη μαθηματική εξειδίκευση που χρειάζεται δοκιμή.",y,size=10,leading=13.5)-22
    for item in data["notation"]:
        p,ph=pheight(item["meaning"],9.2,12.5,width=CW-103)
        if y-ph<BOTTOM+12:
            c.showPage();record(pages,c,"symbols-cont","symbols","Σύμβολα · συνέχεια");page_base(c)
            y=draw_title(c,"Σύμβολα · συνέχεια")-20
        draw_p(c,item["symbol"],y,size=9.8,width=95,color=TEAL,bold=True)
        p.drawOn(c,MARGIN+103,y-ph);y-=max(ph,15)+10
    c.showPage()
    record(pages,c,"map","map","Χάρτης του άτλαντα");page_base(c)
    y=draw_title(c,"Χάρτης του άτλαντα")-19
    y=draw_p(c,"Οι αριθμοί είναι αναγνωριστικά σχημάτων. Οι φυσικές σελίδες προστίθενται στον ενιαίο πίνακα περιεχομένων του τόμου.",y,size=9.2)-15
    for fid in drawings():
        p,ph=pheight(f"{fid}   {figure_title(fid)}",9.4,12.2)
        if y-ph<BOTTOM+8:
            c.showPage();record(pages,c,"map-cont","map","Χάρτης · συνέχεια");page_base(c)
            y=draw_title(c,"Χάρτης · συνέχεια")-20
        p.drawOn(c,MARGIN,y-ph);y-=ph+5.6
    c.showPage()


def equation_layout(eq,maxwidth=CW-20,font_size=11):
    w,h=MATH.measure_equation(eq["tex"],maxwidth=maxwidth,font_size=font_size)
    note,nh=pheight(eq.get("note",""),8.8,11.5,width=CW-16)
    return w,h,note,nh


def plate_page(c,plate,pages):
    if plate.get("paragraphs"):
        return supplement_page(c,plate,pages)
    fid=plate["id"];record(pages,c,fid,"figure",plate["title"])
    page_base(c,f"ΚΑΙΡΟΣ r2 / ΣΧΗΜΑ {fid}")
    y=draw_title(c,f"{fid}  {plate['title']}",20)-8
    y=draw_p(c,plate.get("tag",""),y,size=8.8,leading=12,color=TEAL,bold=True)-10
    y=draw_p(c,plate["summary"],y,size=9.6,leading=13.1)-10
    equations=plate.get("equations",[])
    equation_sizes=[equation_layout(e) for e in equations]
    notes=[pheight("• "+n,8.7,11.5,width=CW-8) for n in plate.get("notes",[])]
    source,sh=pheight("Πηγή / αντιστοίχιση: "+plate.get("source",""),7.6,10.1)
    required=sum(h+nh+13 for _,h,_,nh in equation_sizes)+sum(ph+6 for _,ph in notes)+sh+22
    drawing=drawings()[fid];ratio=drawing.height/drawing.width
    fh=min(CW*ratio,222,y-BOTTOM-required)
    if fh<135:
        raise ValueError(f"Atlas figure {fid} overflow: diagram height would be {fh:.1f}; shorten notes or split equations")
    fw=fh/ratio
    c.saveState();c.translate(MARGIN+(CW-fw)/2,y-fh);c.scale(fw/drawing.width,fh/drawing.height)
    renderPDF.draw(drawing,c,0,0);c.restoreState();y-=fh+11
    for index,(eq,(w,h,note,nh)) in enumerate(zip(equations,equation_sizes),1):
        used=MATH.draw_equation(c,eq["tex"],MARGIN+6,y,maxwidth=CW-20,font_size=11)
        y-=used+3
        if nh:note.drawOn(c,MARGIN+8,y-nh);y-=nh
        y-=10
    if notes:
        c.setStrokeColor(HexColor("#D8E3E8"));c.line(MARGIN,y+4,A4[0]-MARGIN,y+4);y-=4
    for note,nh in notes:note.drawOn(c,MARGIN+4,y-nh);y-=nh+6
    source.drawOn(c,MARGIN,y-sh);y-=sh
    if y<BOTTOM-1:raise ValueError(f"Figure {fid} content touches footer: {y:.1f}")
    c.showPage()


def supplement_page(c,plate,pages):
    """Keep the complete four original supplementary explanations."""
    fid=plate["id"];record(pages,c,fid,"figure",plate["title"])
    page_base(c,f"ΚΑΙΡΟΣ r2 / Σχήμα {fid}")
    y=draw_title(c,f"{fid}  {plate['title']}",20)-20
    drawing=drawings()[fid]
    height=CW*drawing.height/drawing.width
    height=min(height,250)
    width=height*drawing.width/drawing.height
    c.saveState();c.translate(MARGIN+(CW-width)/2,y-height);c.scale(width/drawing.width,height/drawing.height)
    renderPDF.draw(drawing,c,0,0);c.restoreState();y-=height+22
    for text in plate["paragraphs"]:
        _,ph=pheight(text,10.3,14.5)
        if y-ph<BOTTOM:
            c.showPage();record(pages,c,fid+"-cont","figure-notes",plate["title"])
            page_base(c,f"ΚΑΙΡΟΣ r2 / Σχήμα {fid} — συνέχεια")
            y=draw_title(c,f"{fid}  {plate['title']} — συνέχεια",19)-23
        y=draw_p(c,text,y,size=10.3,leading=14.5)-15
    c.showPage()


def end_matter(c,data,pages):
    record(pages,c,"decisions","notes","Αποφάσεις και εναλλακτικές");page_base(c)
    y=draw_title(c,"Αποφάσεις και εναλλακτικές")-23
    for d in data.get("decisions",[]):
        parts=[(d["topic"],10.3,True),("Κύρια επιλογή: "+d["preferred"],9.1,False),("Εναλλακτική: "+d["alternative"],9.1,False)]
        height=sum(pheight(t,s)[1]+5 for t,s,_ in parts)+11
        if y-height<BOTTOM:
            c.showPage();record(pages,c,"decisions-cont","notes","Αποφάσεις · συνέχεια");page_base(c)
            y=draw_title(c,"Αποφάσεις · συνέχεια")-23
        for t,s,b in parts:y=draw_p(c,t,y,size=s,bold=b,color=TEAL if b else INK)-5
        y-=11
    c.showPage()
    record(pages,c,"sources","sources","Πηγές και όρια τεκμηρίωσης");page_base(c)
    y=draw_title(c,"Πηγές και όρια τεκμηρίωσης")-23
    for ref in data.get("references",[]):
        title=f"[{ref['id']}] {ref['title']}";note=ref.get("note","")
        url=ref.get("url","")
        if "chatgpt.com/library" in url:url=""
        # Bibliographic titles are canonical public titles, not running prose.
        tp,th=old.paragraph(title,9.6,13.0);np,nh=pheight(note,8.8,12.0)
        up,uh=pheight(url,7.7,10.4) if url else (None,0)
        if y-th-nh-uh-25<BOTTOM:
            c.showPage();record(pages,c,"sources-cont","sources","Πηγές · συνέχεια");page_base(c)
            y=draw_title(c,"Πηγές · συνέχεια")-23
        top=y;y=old.draw_p(c,title,MARGIN,y,size=9.6,leading=13.0,color=TEAL,bold=True)-5
        if ref.get("url","").startswith("http") and "chatgpt.com/library" not in ref["url"]:
            c.linkURL(ref["url"],(MARGIN,y,A4[0]-MARGIN,top),relative=0,thickness=0)
        if note:y=draw_p(c,note,y,size=8.8,leading=12)-6
        if url:
            top=y;y=draw_p(c,url,y,size=7.7,leading=10.4)-6
            c.linkURL(url,(MARGIN,y,A4[0]-MARGIN,top),relative=0,thickness=0)
        y-=12
    c.showPage()


def build_atlas(output_path=None):
    data=prepare_content();figures=drawings()
    output=Path(output_path) if output_path else WORK/"atlas.pdf"
    output.parent.mkdir(parents=True,exist_ok=True)
    for fid,drawing in figures.items():
        # Native KaTeX PDF objects retain vector geometry and embedded fonts.
        # SVG cannot represent ReportLab PDF callbacks; exporting it would lose
        # the mathematical labels.  The reusable source Drawing stays primary.
        renderPDF.drawToFile(drawing,str(FIGDIR/(fid+".pdf")))
    c=canvas.Canvas(str(output),pagesize=A4,pageCompression=1)
    c.setTitle("Καιρός r2 · Διαγράμματα, εξισώσεις και τεχνικές συνθέσεις")
    c.setAuthor("Καιρός")
    pages=[];front(c,data,pages)
    for plate in data["plates"]:plate_page(c,plate,pages)
    end_matter(c,data,pages)
    extra=human_transform(extra_plates())
    for plate in extra:plate_page(c,plate,pages)
    c.save()
    actual=len(PdfReader(str(output)).pages)
    if actual!=len(pages):raise ValueError("Raw atlas manifest/page count mismatch")
    manifest={"pdf":str(output),"raw_pages":actual,"pages":pages,
              "figures":[{"id":fid,"title":figure_title(fid),"pdf":str(FIGDIR/(fid+".pdf")),
                          "raw_page":next(p["raw_page"] for p in pages if p["id"]==fid)} for fid in figures],
              "figure_count":len(figures),"equation_count":sum(len(p.get("equations",[])) for p in data["plates"]+extra),
              "math_engine":"r2.math_r2 offline KaTeX vector PDF","local_folios":False,
              "map_pages":[p["raw_page"] for p in pages if p["kind"]=="map"],
              "source_ids":[r["id"] for r in data["references"]],
              "N04_ticks":[.50,.55,.60,.65,.70],"figure07_source":"S1 29/11 12:35–12:36; P05.10"}
    (WORK/"atlas-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"pdf":str(output),"raw_pages":actual,"figures":len(figures),"equations":manifest["equation_count"],"map_pages":manifest["map_pages"]}),flush=True)
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output")
    args=parser.parse_args();build_atlas(args.output)
