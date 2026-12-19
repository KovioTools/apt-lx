#!/usr/bin/env python3
"""Stamp 'n / N' page numbers at the bottom centre of a PDF.

wkhtmltopdf on this machine is built against unpatched Qt, so its own
--footer switches are ignored; this adds the footer afterwards.
Usage: python3 add_page_numbers.py in.pdf out.pdf
"""
import io
import sys

from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

MM = 72 / 25.4


def main(src, dst):
    writer = PdfWriter(clone_from=src)
    n = len(writer.pages)
    for i, page in enumerate(writer.pages, start=1):
        w = float(page.mediabox.width)
        h = float(page.mediabox.height)
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(w, h))
        c.setFont("Times-Roman", 8.5)
        c.setFillGray(0.35)
        c.drawCentredString(w / 2, 9 * MM, f"{i} / {n}")
        c.save()
        buf.seek(0)
        overlay = PdfReader(buf).pages[0]
        page.merge_page(overlay)
    with open(dst, "wb") as fh:
        writer.write(fh)
    print(f"{dst}: {n} pages numbered")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
