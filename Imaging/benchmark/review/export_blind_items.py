"""Export the 108 part-1 item images of blind_review_v2.html as side-by-side PNGs for AI reviewers.

Each PNG is named only by its item id (P001.png ...) and shows the outlined panel on the left and the
plain panel on the right, both decoded from the JPEG data embedded in the page, so the AI reviewers see
exactly the pixels Guido saw. No method, field, series or condition information is written.
Local only: the images are ETH crops and must never be committed.
"""
import os, re, json, base64, io
from PIL import Image

PAGE = '/workspace/endothelium-paper/imaging/review/blind_review_v2.html'
OUT = '/data/eth_images/ai_review/items'
GAP = 8

html = open(PAGE).read()
m = re.search(r'const DATA = (\{.*?\});\n', html, re.S)
data = json.loads(m.group(1))
os.makedirs(OUT, exist_ok=True)
def dec(u):
    return Image.open(io.BytesIO(base64.b64decode(u.split(',', 1)[1]))).convert('RGB')
for it in data['items']:
    a, b = dec(it['outlined']), dec(it['plain'])
    W, H = a.size
    c = Image.new('RGB', (2 * W + GAP, H), (20, 20, 20))
    c.paste(a, (0, 0)); c.paste(b, (W + GAP, 0))
    c.save(os.path.join(OUT, it['id'] + '.png'))
print(len(data['items']), 'items written to', OUT, 'size', c.size)
