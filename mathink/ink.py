import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

NS = {"ink": "http://www.w3.org/2003/InkML"}

def read_inkml(path):
    root = ET.parse(path).getroot()
    ann = {a.get("type"): (a.text or "") for a in root.findall("ink:annotation", NS)}
    strokes = []
    for tr in root.findall("ink:trace", NS):
        pts = [tuple(map(float, p.split()[:2])) for p in tr.text.strip().split(",")]
        strokes.append(pts)
    return ann, strokes

def rasterize(strokes, height=128, pad=8, width_px=5):
    xs = [x for s in strokes for x, _ in s]; ys = [y for s in strokes for _, y in s]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    scale = (height - 2 * pad) / max(y1 - y0, 1e-6)
    w = int((x1 - x0) * scale) + 2 * pad
    img = Image.new("L", (max(w, height), height), 255)
    d = ImageDraw.Draw(img)
    for s in strokes:
        p = [((x - x0) * scale + pad, (y - y0) * scale + pad) for x, y in s]
        if len(p) > 1: d.line(p, fill=0, width=width_px, joint="curve")
        else: d.point(p, fill=0)
    return img.convert("RGB")