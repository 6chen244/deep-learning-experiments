import zipfile, re, sys
from xml.etree import ElementTree as ET

NS = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
PNS = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
DRAW = '{http://schemas.openxmlformats.org/drawingml/2006/main}'

def docx_text(path):
    z = zipfile.ZipFile(path)
    # order by document.xml then headers/footers
    names = z.namelist()
    parts = [n for n in names if n.endswith('document.xml') or re.search(r'(header|footer)\d*\.xml$', n)]
    out = []
    for n in parts:
        root = ET.fromstring(z.read(n))
        texts = []
        for t in root.iter(NS+'t'):
            if t.text:
                texts.append(t.text)
        out.append(''.join(texts))
    return '\n'.join(out)

def pptx_text(path):
    z = zipfile.ZipFile(path)
    names = sorted([n for n in z.namelist() if re.match(r'ppt/slides/slide\d+\.xml$', n)])
    slides = []
    for n in names:
        root = ET.fromstring(z.read(n))
        texts = []
        for t in root.iter(DRAW+'t'):
            if t.text:
                texts.append(t.text)
        slides.append(' '.join(texts))
    return slides

if __name__ == '__main__':
    mode = sys.argv[1]
    path = sys.argv[2]
    if mode == 'docx':
        print(docx_text(path))
    elif mode == 'pptx':
        for i, s in enumerate(pptx_text(path), 1):
            print(f'===== SLIDE {i} =====')
            print(s)
