"""Append the handwritten Part A scan to the end of the notebook PDF.

pip install pypdf
python merge_pdf.py AML_A1_Tulebayev.pdf PartA_scan.pdf AML_A1_Tulebayev_final.pdf
"""
import sys
from pypdf import PdfWriter

notebook_pdf, scan_pdf, out = sys.argv[1:4]
w = PdfWriter()
for path in (notebook_pdf, scan_pdf):
    w.append(path)
with open(out, "wb") as f:
    w.write(f)
print(f"written {out} ({len(w.pages)} pages)")
