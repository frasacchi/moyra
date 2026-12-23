"""Crops the textbook figures of the quick start guide from the reader's own PDF copies of the books.

    python textbook_figures.py [folder with the PDFs]        # default: ~/Downloads; writes textbook/*.png

The figures are copyrighted by the publishers.  They are for private study: the folder textbook/ is not under version control, and a PDF that
contains them must not be passed on without permission.  Without the images the report compiles all the same.  Needs pdftoppm (MiKTeX, poppler).
White becomes transparent, so that the coloured background of the report shows through.
"""
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image

BOOKS = dict(W="978-3-662-67262-4*.pdf", S="Dynamics of multibody systems (Ahmed A. Shabana)*.pdf", C="Dynamics and Balancing of Multibody Systems - Application*.pdf")
# name: book, page of the PDF, box in inches (left, top, right, bottom)
FIGURES = dict(W4_2=("W", 125, (2.95, 6.3, 5.95, 8.5)), W3_3=("W", 65, (3.55, 0.8, 5.95, 3.0)), W5_9=("W", 178, (2.85, 0.8, 5.95, 3.45)),
               W5_19=("W", 214, (0.65, 0.8, 5.8, 2.6)), W9_10=("W", 325, (3.6, 7.22, 5.95, 8.6)), W11_1=("W", 385, (0.65, 6.05, 5.95, 8.45)),
               S1_10=("S", 23, (0.7, 5.8, 4.0, 8.75)), S1_13=("S", 28, (0.7, 0.65, 3.95, 2.1)), S5_1=("S", 203, (0.85, 0.7, 4.1, 3.62)),
               C3_3=("C", 75, (0.9, 0.68, 5.15, 2.5)))
DPI = 250

if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path.home() / "Downloads"
    out = pathlib.Path(__file__).resolve().parent / "textbook"
    out.mkdir(exist_ok=True)
    for name, (book, page, box) in FIGURES.items():
        pdf = sorted(folder.glob(BOOKS[book]))
        if not pdf:
            print(name, "skipped, book not found:", BOOKS[book])
            continue
        x, y, x1, y1 = (int(DPI * v) for v in box)
        subprocess.run(["pdftoppm", "-r", str(DPI), "-f", str(page), "-l", str(page), "-x", str(x), "-y", str(y), "-W", str(x1 - x), "-H", str(y1 - y),
                        "-png", "-singlefile", str(pdf[0]), str(out / name)], check=True, stderr=subprocess.DEVNULL)
        rgb = np.asarray(Image.open(out / f"{name}.png").convert("RGB")).astype(float)
        alpha = 255.0 - rgb.min(2)  # white: transparent;  colours are kept when the figure is laid over white
        colour = 255.0 - (255.0 - rgb) * 255.0 / np.maximum(alpha, 1.0)[..., None]
        Image.fromarray(np.dstack([colour.clip(0, 255), alpha]).round().astype(np.uint8), "RGBA").save(out / f"{name}.png")
        print("written", out / f"{name}.png")
