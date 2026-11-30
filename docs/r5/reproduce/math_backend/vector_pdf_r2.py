"""Place cropped vector PDF forms at ReportLab canvas coordinates, including nested transforms."""
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, RectangleObject, FloatObject
from reportlab.pdfgen.canvas import Canvas


@lru_cache(maxsize=32)
def _source(path):
    # Own the bytes so Windows handles remain available for normal clean/rebuild.
    return PdfReader(BytesIO(Path(path).read_bytes()))


def draw_pdf(canvas, pdfpath, x, y, width, height, *, page_index=0, bbox=None):
    """Queue a vector page or crop [left,bottom,right,top]. Dimensions use PDF points."""
    path = str(Path(pdfpath).resolve())
    if bbox is None:
        bbox = _source(path).pages[page_index].cropbox
    l, b, r, t = box = tuple(map(float, bbox))
    if min(r-l, t-b, width, height) <= 0:
        raise ValueError(f"Empty vector equation box: {box} at {width} x {height}")
    sx, sy = width / (r-l), height / (t-b)
    a, c1, c2, d, e, f = canvas._currentMatrix
    tx, ty = x-l*sx, y-b*sy
    transform = (a*sx, c1*sx, c2*sy, d*sy, a*tx+c2*ty+e, c1*tx+d*ty+f)
    pending = getattr(canvas, '_r2_vector_forms', None)
    if pending is None:
        pending = canvas._r2_vector_forms = defaultdict(list)
    pending[canvas.getPageNumber()-1].append(((path, page_index, box), transform))
    # A page containing only a vector form still needs ReportLab to serialize it.
    canvas.addLiteral('q Q')


def _form(writer, path, page_index, bbox):
    page = _source(path).pages[page_index]
    form = DecodedStreamObject()
    form.set_data(page.get_contents().get_data())
    form = form.flate_encode()
    form.update({
        NameObject('/Type'):NameObject('/XObject'), NameObject('/Subtype'):NameObject('/Form'),
        NameObject('/BBox'):RectangleObject(bbox),
        NameObject('/Resources'):page['/Resources'].clone(writer),
    })
    if '/Group' in page:
        form[NameObject('/Group')] = page['/Group'].clone(writer)
    return writer._add_object(form)


def _embed(raw, pending):
    reader = PdfReader(BytesIO(raw))
    writer = PdfWriter(clone_from=reader)
    forms = {}
    for index, entries in sorted(pending.items()):
        page = writer.pages[index]
        # Preserve all existing resources. Give this page its own resource dictionary,
        # even when the originating PDF shares fonts or page resources by reference.
        resources = DictionaryObject(dict(page['/Resources']))
        objects = DictionaryObject(dict(resources.get('/XObject', {}).get_object()
                                        if '/XObject' in resources else {}))
        resources[NameObject('/XObject')] = objects
        page[NameObject('/Resources')] = resources
        operations = []
        for key, transform in entries:
            if key not in forms:
                forms[key] = (NameObject(f'/R2Math{len(forms)+1}'), _form(writer, *key))
            name, ref = forms[key]
            objects[name] = ref
            cm = ' '.join(f'{v:.8f}' for v in transform)
            operations.append(f'q {cm} cm {name} Do Q\n')
        overlay = DecodedStreamObject()
        overlay.set_data(''.join(operations).encode('ascii'))
        existing = page.raw_get('/Contents')
        contents = existing.get_object()
        references = list(contents) if isinstance(contents, ArrayObject) else [existing]
        page[NameObject('/Contents')] = ArrayObject([*references, writer._add_object(overlay.flate_encode())])
    buffer = BytesIO(); writer.write(buffer)
    return buffer.getvalue()


def _install():
    if getattr(Canvas.save, '_r2_vector_hook', False):
        return
    original = Canvas.save

    def save(canvas):
        original(canvas)
        pending = getattr(canvas, '_r2_vector_forms', None)
        if not pending:
            return
        dest = canvas._filename
        if hasattr(dest, 'getvalue'):
            result = _embed(dest.getvalue(), pending)
            dest.seek(0); dest.truncate(0); dest.write(result)
        else:
            target = Path(dest)
            result = _embed(target.read_bytes(), pending)
            with NamedTemporaryFile(dir=target.parent, suffix='.pdf', delete=False) as temp:
                temp.write(result)
            try:
                os.replace(temp.name, target)
            finally:
                Path(temp.name).unlink(missing_ok=True)
        pending.clear()

    save._r2_vector_hook = True
    Canvas.save = save


_install()
