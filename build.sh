#!/bin/sh
# Build the paper PDF from paper.md. Requires pandoc, wkhtmltopdf, python3 with pypdf and reportlab.
set -e
cd "$(dirname "$0")"
pandoc paper.md -o paper.html --standalone --css paper.css --self-contained \
  --metadata pagetitle="Agreement Is Not Confidence: Nine Preregistered Experiments on Cheap Inference for Small Open Models"
python3 fix_lists.py paper.html paper_fixed.html
wkhtmltopdf --enable-local-file-access -q --page-size A4 \
  --margin-top 18mm --margin-bottom 16mm --margin-left 16mm --margin-right 16mm \
  paper_fixed.html paper_raw.pdf
python3 add_page_numbers.py paper_raw.pdf APT-LX-paper.pdf
rm -f paper_raw.pdf paper_fixed.html
echo "built APT-LX-paper.pdf"
