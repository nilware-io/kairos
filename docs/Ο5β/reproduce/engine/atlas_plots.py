"""Kairos vector plots. draw_plot(name) returns a 720x320 ReportLab Drawing.
All curves are synthetic except the explicitly labelled brain peak ages.
Dependencies: numpy, reportlab; Arial TTF must be available on Windows.
"""
import numpy as np
from reportlab.graphics.shapes import Drawing, Rect, Line, PolyLine, String, Circle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
for name,path in [('Arial','C:/Windows/Fonts/arial.ttf'),('ArialBold','C:/Windows/Fonts/arialbd.ttf')]:
    if name not in pdfmetrics.getRegisteredFontNames(): pdfmetrics.registerFont(TTFont(name,path))
IVORY='#FAF9F6';TEAL='#087E8B';ORANGE='#D17835';DARK='#172E39';MUTED='#60727A';PALE='#D9E6E6';BLUE='#5577A2'

def text(d,x,y,s,size=9,color=DARK,anchor='start',bold=False):
    d.add(String(x,y,str(s),fontName='ArialBold' if bold else 'Arial',fontSize=size,fillColor=HexColor(color),textAnchor=anchor))
def line(d,x1,y1,x2,y2,color=PALE,width=.6,dash=None):
    d.add(Line(x1,y1,x2,y2,strokeColor=HexColor(color),strokeWidth=width,strokeDashArray=dash))
def base():
    d=Drawing(720,320);d.add(Rect(0,0,720,320,fillColor=HexColor(IVORY),strokeColor=None));return d
def note(d,s):
    ls=[];cur=''
    for word in s.split():
        cand=(cur+' '+word).strip()
        if pdfmetrics.stringWidth(cand,'Arial',8.3)>650 and cur:ls.append(cur);cur=word
        else:cur=cand
    if cur:ls.append(cur)
    for i,l in enumerate(ls):text(d,44,9+(len(ls)-1-i)*11,l,8.3,MUTED)
class Panel:
    def __init__(self,d,x=63,y=81,w=262,h=174,xlim=(0,10),ylim=(0,1),xticks=None,yticks=None,title='',xlabel='',ylabel=''):
        self.d=d;self.x=x;self.y=y;self.w=w;self.h=h;self.xlim=xlim;self.ylim=ylim
        text(d,x,303,title,11,bold=True);text(d,x,276,ylabel,8.7,MUTED)
        xticks=xticks if xticks is not None else np.linspace(*xlim,6)
        yticks=yticks if yticks is not None else np.linspace(*ylim,5)
        for val in yticks:
            yy=self.py(val);line(d,x,yy,x+w,yy);text(d,x-7,yy-3,f'{val:g}',8,MUTED,'end')
        for val in xticks:
            xx=self.px(val);line(d,xx,y-3,xx,y);text(d,xx,y-16,f'{val:g}',8,MUTED,'middle')
        line(d,x,y,x+w,y,MUTED);line(d,x,y,x,y+h,MUTED);text(d,x+w/2,48,xlabel,9,MUTED,'middle')
    def px(self,v):return self.x+(v-self.xlim[0])/(self.xlim[1]-self.xlim[0])*self.w
    def py(self,v):return self.y+(v-self.ylim[0])/(self.ylim[1]-self.ylim[0])*self.h
    def curve(self,xs,ys,color=TEAL,width=1.8,dash=None):
        p=[]
        for x,y in zip(xs,ys):p.extend([self.px(float(x)),self.py(float(y))])
        self.d.add(PolyLine(p,strokeColor=HexColor(color),strokeWidth=width,strokeDashArray=dash,fillColor=None))
    def legend(self,items,top=0):
        yy=self.y+self.h-12-top
        for label,col in items:
            line(self.d,self.x+9,yy+3,self.x+27,yy+3,col,1.8);text(self.d,self.x+34,yy,label,8.3,col);yy-=14

def time():
    d=base();a=Panel(d,title='Α · Ταχύτητες εκτέλεσης',xlabel='Πραγματικός χρόνος t (s)',ylabel='Χρόνος γεγονότων τ (s)',ylim=(0,20),yticks=[0,5,10,15,20])
    t=np.linspace(0,10,100)
    for sp,c in [(.5,BLUE),(1,TEAL),(2,ORANGE)]:a.curve(t,t*sp,c)
    a.legend([('ρ = 0,5',BLUE),('ρ = 1',TEAL),('ρ = 2',ORANGE)])
    b=Panel(d,x=420,w=255,title='Β · Ρολόι πράξεων',xlabel='Πραγματικός χρόνος t (s)',ylabel='Εσωτερικά βήματα u (πλήθος)',ylim=(0,20),yticks=[0,5,10,15,20])
    ev=[0,.6,1.2,2.8,3,3.1,4.5,5.5,5.8,7.7,9,10];cnt=[0,1,3,4,5,8,9,10,14,15,17,17];xx=[0];yy=[0]
    for i in range(1,len(ev)):xx.extend([ev[i],ev[i]]);yy.extend([cnt[i-1],cnt[i]])
    b.curve(xx,yy);note(d,'Συνθετικό παράδειγμα: τ = ρt. Σε ζωντανή συνομιλία ρ = 1· τα εσωτερικά βήματα δεν ορίζουν τον εξωτερικό χρόνο.');return d

def synchronization():
    d=base();a=Panel(d,title='Α · Κλείδωμα ή ολίσθηση',xlabel='Χρόνος t (s)',ylabel='Διαφορά φάσης δ (rad, χωρίς τύλιγμα)',xlim=(0,20),ylim=(0,22),xticks=[0,5,10,15,20],yticks=[0,5,10,15,20]);b=Panel(d,x=420,w=255,title='Β · Συνάφεια δύο φάσεων',xlabel='Χρόνος t (s)',ylabel='R = |cos(δ / 2)|',xlim=(0,20),xticks=[0,5,10,15,20])
    dt=.005;t=np.arange(0,20+dt,dt)
    for k,c in [(1.5,TEAL),(.45,ORANGE)]:
        de=np.zeros_like(t);de[0]=2.4
        def f(z):return 1-k*np.sin(z)
        for i in range(len(t)-1):
            z=de[i];k1=f(z);k2=f(z+.5*dt*k1);k3=f(z+.5*dt*k2);k4=f(z+dt*k3);de[i+1]=z+dt*(k1+2*k2+2*k3+k4)/6
        a.curve(t[::4],de[::4],c);b.curve(t[::4],np.abs(np.cos(de[::4]/2)),c)
    a.legend([('K = 1,5: κλείδωμα',TEAL),('K = 0,45: ολίσθηση',ORANGE)])
    note(d,'Συνθετική ολοκλήρωση: dδ/dt = Δω − K sinδ, Δω = 1 rad/s, δ(0) = 2,4 rad. Σταθερή διαφορά φάσης δεν σημαίνει R = 1.');return d

def theta_gamma():
    d=base();a=Panel(d,x=63,w=612,title='Πέντε υποκύκλοι ανά κύκλο',xlabel='Χρόνος προσομοίωσης τ (s)',ylabel='Σχηματικό σήμα (αυθαίρετες μονάδες)',xlim=(0,2),ylim=(-1.5,1.6),xticks=[0,.5,1,1.5,2],yticks=[-1,0,1]);t=np.linspace(0,2,800)
    a.curve(t,np.cos(2*np.pi*t)+.45,TEAL);a.curve(t,.28*np.cos(2*np.pi*5*t)+.45,ORANGE,1.3)
    for cy in range(2):
        for sl in range(5):
            x=cy+sl/5;d.add(Rect(a.px(x+.012),a.py(-1.3),a.w*.176/2,a.h*.36/3.1,fillColor=HexColor(PALE),strokeColor=None));text(d,a.px(x+.1),a.py(-1.15),sl+1,8.5,DARK,'middle')
    text(d,70,260,'Μακροδιάστημα: 1 Hz',8.5,TEAL);text(d,235,260,'Μικροδιάστημα: 5 Hz',8.5,ORANGE)
    note(d,'Οι συχνότητες 1 και 5 Hz επιλέχθηκαν για αναγνωσιμότητα. Ο λόγος 5:1 και οι θέσεις μνήμης είναι επιλογή μοντέλου, όχι βιολογική μέτρηση.');return d

def memory():
    d=base();a=Panel(d,x=63,w=612,title='Πίεση μνήμης, συμπυκνώσεις και υστέρηση',xlabel='Χρόνος προσομοίωσης τ (h)',ylabel='Κατειλημμένο κλάσμα χωρητικότητας',xlim=(0,48),xticks=[0,8,16,24,32,40,48],yticks=[0,.25,.5,.75,1]);dt=.01;t=np.arange(0,48+dt,dt);hi=.72+.1*np.cos(2*np.pi*(t-15)/24);lo=hi-.25;s=np.zeros_like(t);s[0]=.25;mode=False;starts=[];ends=[]
    for i in range(len(t)-1):
        if not mode and s[i]>=hi[i]:mode=True;starts.append(t[i])
        elif mode and s[i]<=lo[i]:mode=False;ends.append(t[i])
        s[i+1]=np.clip(s[i]+dt*(-.30 if mode else .045),0,1)
        if not mode and int(t[i]//4)<int(t[i+1]//4):s[i+1]=max(0,s[i+1]-.055)
    if len(ends)<len(starts):ends.append(t[-1])
    for start,end in zip(starts,ends):d.add(Rect(a.px(start),a.y,a.px(end)-a.px(start),a.h,fillColor=HexColor('#F4E7D9'),strokeColor=None))
    a.curve(t[::3],s[::3],TEAL);a.curve(t[::3],hi[::3],ORANGE,1.4,[5,3]);a.curve(t[::3],lo[::3],BLUE,1.4,[5,3])
    for x,la,c in [(70,'S: μνήμη',TEAL),(207,'H: έναρξη',ORANGE),(350,'L: λήξη',BLUE),(490,'σκίαση: ενσωμάτωση',ORANGE)]:text(d,x,260,la,8.5,c)
    note(d,'Συνθετική αποθήκευση: +0,045/h και −0,30/h· συμπύκνωση −0,055 ανά 4 h. Τα κατώφλια απέχουν 0,25. Δεν είναι μοντέλο φυσιολογίας.');return d

def forecast():
    d=base();a=Panel(d,title='Α · Πιθανότητες μονάδων',xlabel='Ορίζοντας h (s)',ylabel='Πιθανότητα μονάδας',xlim=(0,8),xticks=[0,2,4,6,8]);b=Panel(d,x=420,w=255,title='Β · Δύο επιλογές απεικόνισης',xlabel='Ορίζοντας h (s)',ylabel='Αδιαφάνεια σχεδίασης α',xlim=(0,8),xticks=[0,2,4,6,8]);h=np.linspace(0,8,160);e=np.exp(-h/2.5);p=[1/3+(v-1/3)*e for v in [.8,.15,.05]]
    for vals,c in zip(p,[TEAL,ORANGE,BLUE]):a.curve(h,vals,c)
    a.legend([('μονάδα Α',TEAL),('μονάδα Β',ORANGE),('μονάδα Γ',BLUE)]);b.curve(h,p[0],TEAL);b.curve(h,p[0]*np.exp(-h/4),ORANGE);b.legend([('α = c, με c = max p',TEAL),('α = c exp(−h / 4 s)',ORANGE)])
    note(d,'Συνθετικό παράδειγμα: οι πιθανότητες αθροίζουν σε 1 ανά ορίζοντα. Η αδιαφάνεια α είναι οπτική επιλογή· δεν είναι νέα πιθανότητα.');return d

def heartbeat():
    d=base();a=Panel(d,title='Α · Έκπληξη ανά επίπεδο',ylabel='Έκπληξη ανά γεγονός',xlim=(-.5,3.5),ylim=(0,3.8),xticks=[],yticks=[0,1,2,3]);b=Panel(d,x=420,w=255,title='Β · Προϋπολογισμός B = 100',ylabel='Μονάδες υπολογισμού / κτύπο',xlim=(-.5,3.5),ylim=(0,75),xticks=[],yticks=[0,25,50,75]);s=np.array([.2,1.,3.,.5]);w=np.exp(s-s.max());w/=w.sum();v=80*w;labels=['ακουστ.','φωνητ.','σημασ.','μουσ.']
    for i in range(4):
        bw=a.w*.62/4;d.add(Rect(a.px(i)-bw/2,a.y,bw,a.py(s[i])-a.y,fillColor=HexColor(ORANGE if i==2 else TEAL),strokeColor=None));d.add(Rect(b.px(i)-bw/2,b.y,bw,b.py(5)-b.y,fillColor=HexColor(PALE),strokeColor=None));d.add(Rect(b.px(i)-bw/2,b.py(5),bw,b.py(5+v[i])-b.py(5),fillColor=HexColor(TEAL),strokeColor=None));text(d,a.px(i),64,labels[i],8,MUTED,'middle');text(d,b.px(i),64,labels[i],8,MUTED,'middle');text(d,b.px(i),b.py(5+v[i])+5,f'{5+v[i]:.1f}',8,DARK,'middle')
    text(d,421,261,'Ανοιχτή βάση: 5 μονάδες ανά επίπεδο',8.3,MUTED);note(d,'Συνθετική κατανομή: μετά την εκθετική κανονικοποίηση της έκπληξης μοιράζονται 80 μονάδες, επιπλέον των 5 ανά επίπεδο. Η ελάχιστη τροφοδοσία αποτρέπει πλήρη στέρηση ενός επιπέδου.');return d

def growth():
    d=base();a=Panel(d,title='Α · Έμπνευση: ορόσημα τομογραφίας',xlabel='Ανθρώπινη ηλικία κορυφής (έτη)',ylabel='Εκτίμηση και 95% διάστημα εμπιστοσύνης',xlim=(0,35),ylim=(-.5,1.5),xticks=[0,10,20,30],yticks=[])
    for yy,mean,lo,hi,c,label in [(1,5.9,5.8,6.1,TEAL,'Φαιά ουσία'),(0,28.7,28.1,29.2,ORANGE,'Λευκή ουσία')]:
        Y=a.py(yy);line(d,a.px(lo),Y,a.px(hi),Y,c,2)
        for xx in [lo,hi]:line(d,a.px(xx),Y-5,a.px(xx),Y+5,c,1.4)
        d.add(Circle(a.px(mean),Y,3.5,fillColor=HexColor(c),strokeColor=None));text(d,a.px(mean),Y+15,f'{mean:g} [{lo:g}, {hi:g}]',8.5,c,'middle');text(d,a.x+3,Y-21,label,9,c)
    b=Panel(d,x=420,w=255,title='Β · Μη εμπειρικές εναλλακτικές',xlabel='Ολοκληρωμένοι κύκλοι n',ylabel='Σχετική χωρητικότητα',xlim=(0,100),xticks=[0,25,50,75,100],ylim=(0,1.1),yticks=[0,.25,.5,.75,1]);n=np.linspace(0,100,400);sat=.12+.88/(1+np.exp(-.12*(n-30)));prune=sat*np.exp(-.006*np.maximum(0,n-55));b.curve(n,sat,TEAL);b.curve(n,prune,ORANGE);b.legend([('κορεσμός',TEAL),('κορεσμός + κλάδεμα',ORANGE)])
    note(d,'Α: σημεία από τη μελέτη του Μπέθλεχεμ και των συνεργατών του (2022). Β: ενδεικτικές επιλογές μηχανικής, ανεξάρτητες από τη μαγνητική τομογραφία.');return d

def ablation():
    d=base();text(d,44,303,'Συγκρίσεις ενός μηχανισμού τη φορά',11,bold=True);rows=['Βάση','+ πραγματικός χρόνος','+ σύζευξη φάσεων','+ κύκλος μνήμης','+ προσαρμογή και επανάληψη','+ πρώιμη έξοδος','Πλήρες σύστημα'];cols=['ίδια βάση','χρόνος','σύζευξη','συμπύκνωση','προσαρμογή','πρώιμη έξοδος'];matrix=np.zeros((7,6));matrix[:,0]=1
    for i in range(1,6):matrix[i,i]=1
    matrix[-1,:]=1;x0=205;y0=70;cw=77;ch=26
    for j,label in enumerate(cols):text(d,x0+(j+.5)*cw,y0+7*ch+12,label,8.4,MUTED,'middle')
    for i,label in enumerate(rows):
        yy=y0+(6-i)*ch;text(d,x0-12,yy+8,label,9,DARK,'end')
        for j in range(6):
            on=bool(matrix[i,j]);xx=x0+j*cw;d.add(Rect(xx,yy,cw,ch,fillColor=HexColor(TEAL if on else IVORY),strokeColor=HexColor(PALE),strokeWidth=.6));text(d,xx+cw/2,yy+8,'+' if on else '−',12,'#FFFFFF' if on else MUTED,'middle')
    note(d,'Σχέδιο πειράματος με ίδια δεδομένα, αρχικές τιμές τυχαιότητας και πόρους. Το + δηλώνει ενεργό μηχανισμό. Η αφαίρεση ενός κάθε φορά ελέγχει τη συμβολή του.');return d

PLOTS={name:globals()[name] for name in ['time','synchronization','theta_gamma','memory','forecast','heartbeat','growth','ablation']}
def draw_plot(name):
    if name not in PLOTS:raise ValueError(f'Unknown plot {name}; choices={list(PLOTS)}')
    return PLOTS[name]()
