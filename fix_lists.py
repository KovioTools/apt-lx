#!/usr/bin/env python3
"""Rewrite <ol> lists as explicit numbered paragraphs.

wkhtmltopdf (unpatched Qt, WebKit) restarts an ordered list's marker at 1 after the
third item, so items 4 and later print as "1.", "2.". The numbers here are literal
text, so they render and extract exactly as written.

Usage: python3 fix_lists.py in.html out.html
"""
import re
import sys

STYLE = """
.olist { margin: 0 0 .7em 0; }
.olist p { margin: 0 0 .35em 0; padding-left: 1.9em; text-indent: -1.9em; }
.olist span.num { display: inline-block; width: 1.9em; text-indent: 0; }
"""


def convert(html):
    def repl(match):
        body = match.group(1)
        items = re.findall(r"<li>(.*?)</li>", body, re.S)
        if not items:
            return match.group(0)
        out = ['<div class="olist">']
        for i, item in enumerate(items, start=1):
            out.append(f'<p><span class="num">{i}.</span>{item.strip()}</p>')
        out.append("</div>")
        return "\n".join(out)

    return re.sub(r'<ol type="1">(.*?)</ol>', repl, html, flags=re.S)


def main(src, dst):
    html = open(src, encoding="utf-8").read()
    n_before = len(re.findall(r'<ol type="1">', html))
    html = convert(html)
    if "</style>" in html:
        html = html.replace("</style>", STYLE + "</style>", 1)
    else:
        html = html.replace("</head>", f"<style>{STYLE}</style></head>", 1)
    open(dst, "w", encoding="utf-8").write(html)
    print(f"rewrote {n_before} ordered lists as explicit numbers")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
