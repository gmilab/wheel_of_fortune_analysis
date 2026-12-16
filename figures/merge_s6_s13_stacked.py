"""Same merge, stacked vertically. A on top, B below."""
import os
from pypdf import PdfReader, PdfWriter, PageObject, Transformation

ROOT = '${WOF_WORK}/'
B   = ROOT + 'wof_revision/derivatives'
A_PDF = os.path.join(B, 'figS_rt_beta_v2', 'figS_rt_beta_v2.pdf')
B_PDF = os.path.join(B, 'figS_rt_lowfreq', 'figS_rt_lowfreq.pdf')
OUT   = os.path.join(B, 'supp_final', 'S6_merged_stacked.pdf')
GAP   = 18.0

if not os.path.realpath(OUT).startswith(ROOT):
    raise SystemExit('refusing to write outside ' + ROOT)
os.makedirs(os.path.dirname(OUT), exist_ok=True)

a = PdfReader(A_PDF).pages[0]
b = PdfReader(B_PDF).pages[0]
aw, ah = float(a.mediabox.width), float(a.mediabox.height)
bw, bh = float(b.mediabox.width), float(b.mediabox.height)
W = max(aw, bw)
H = ah + GAP + bh

page = PageObject.create_blank_page(width=W, height=H)
page.merge_transformed_page(a, Transformation().translate((W - aw) / 2.0, bh + GAP))
page.merge_transformed_page(b, Transformation().translate((W - bw) / 2.0, 0.0))

w = PdfWriter(); w.add_page(page)
with open(OUT, 'wb') as f:
    w.write(f)
print('wrote %s   %.0f x %.0f pt = %.2f x %.2f in' % (OUT, W, H, W / 72.0, H / 72.0))
