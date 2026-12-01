"""Vector renderer for the editable plates of ΚΑΙΡΟΣ Ο5γ."""
from pathlib import Path
import json

from reportlab.pdfbase import pdfmetrics
from o5g_figures import PlateDrawing, register_fonts, INK, GRAY, TEAL

HERE = Path(__file__).resolve().parent


def layers(drawing, spec):
    drawing.text(12, 18, 'ΣΤΡΩΣΗ ΚΑΙ ΥΠΗΡΕΣΙΕΣ', 14, INK, True)
    drawing.text(417, 18, 'ΚΑΛΩΝ, ΑΙΤΗΜΑ ΚΑΙ ΑΠΟΔΕΚΤΗΣ', 14, INK, True)
    for i, (rank, ids, detail) in enumerate(spec['layers']):
        top = 29 + 32*i
        drawing.rect(12,top,383,30,'#F1F6F6' if i%2==0 else '#FFFFFF')
        drawing.rect(12,top,30,30,'#DDEEEE')
        drawing.text(22,top+20,rank,14,TEAL,True)
        drawing.text(52,top+20,ids,14,INK,True,136)
        drawing.text(187,top+20,detail,13.5,GRAY,False,199)
        drawing.line(12,top+30,395,top+30,'#CEDDDD',.65)
    for i,(requester,action,responder) in enumerate(spec['calls']):
        top = 34+82*i
        drawing.rect(417,top,289,66,'#F1F7F6','#C7D9D9',4)
        drawing.text(429,top+20,action,13.2,INK,True,264)
        drawing.text(430,top+50,requester,15.1,TEAL,True)
        drawing.arrow({'points':[(482,top+45),(619,top+45)]})
        drawing.text(637,top+50,responder,15.1,TEAL,True,63)
    drawing.text(417,287,'Το βέλος δηλώνει μία κλήση.',13,GRAY)


def ownership(drawing,spec):
    rows=spec['owners']
    left,top,w,h=116,47,28.9,18.3
    positions=[]
    for idx,row in enumerate(rows):
        positions.extend([idx]*(len(row)-1))
    drawing.text(12,18,'ΥΠΗΡΕΣΙΑ',13.5,INK,True)
    drawing.text(left,18,'ΟΙΚΟΓΕΝΕΙΕΣ ΠΟΡΩΝ',13.5,INK,True)
    for j in range(len(positions)):
        x=left+j*w
        value=str(j+1)
        drawing.text(x+(w-pdfmetrics.stringWidth(value,'DVS-Bold',12.4))/2,38,value,12.4,TEAL,True)
    for i, row in enumerate(rows):
        y=top+h*i
        drawing.rect(12,y,91,h-1,'#E4EEEE')
        drawing.text(19,y+13.6,row[0],13,INK,True,78)
        for j,owner in enumerate(positions):
            x=left+j*w
            active=owner==i
            drawing.rect(x,y,w-1.2,h-1,'#087A78' if active else ('#E7EEEE' if i%2==0 else '#F2F6F6'))
            if active:
                drawing.text(x+(w-7.3)/2,y+13.6,'1',12.4,'#FFFFFF',True)
    drawing.text(12,288,'Μονάδα: ιδιοκτησία. Κενό κελί: μηδενική τιμή.',13.3,GRAY)


def drawings(data_path=None):
    register_fonts()
    if data_path is None:
        data_path=next(p for p in [HERE/'plates.json',HERE.parent/'metadata/o5g-figures.json'] if p.exists())
    spec=json.loads(Path(data_path).read_text(encoding='utf-8-sig'))
    result={}
    for plate in spec['plates']:
        d=PlateDrawing(spec['width'],spec['height'])
        diagram=plate['diagram']
        kind=diagram['kind']
        if kind=='ownership':
            ownership(d,diagram)
        elif kind=='service_layers':
            layers(d,diagram)
        elif kind=='flow':
            for edge in diagram['edges']:
                d.arrow(edge)
            for card in diagram['cards']:
                d.card(card)
            for item in diagram['labels']:
                d.text(item['x'],item['y'],item['text'],12.7,GRAY,True,d.width-item['x']-8)
        elif kind in ('table','grid','timeline','deadline'):
            getattr(d,kind)(diagram)
        else:
            raise ValueError(f'Unrecognized diagram type {kind!r}')
        result[plate['id']]=d.graphic
    return result
