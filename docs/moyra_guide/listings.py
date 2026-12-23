"""Code of the guide, taken from the repository, with notes at its side.

    python listings.py            # writes gen/*.tex and the pictures of the notebook; then compile moyra_guide.tex
    python listings.py --check    # only verifies that every passage and every annotated line still exists

``notes.py`` names the passages: file, first and last line (by their text), and the notes with the text of the line they belong to.  A passage that has changed raises
an error, so the guide cannot show code that moyra does not contain.  The programs in ``snippets`` are run, and their output is printed as it is; cells and outputs of the
notebook come from ``Examples/two_wings_FFWT.ipynb``.
"""
import ast
import base64
import io
import json
import os
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageChops
from pygments import lex
from pygments.lexers import MatlabLexer, PythonLexer
from pygments.token import Token

HERE = pathlib.Path(__file__).resolve().parent
ROOT, GEN = HERE.parents[1], HERE / "gen"
NOTEBOOK = ROOT / "Examples" / "two_wings_FFWT.ipynb"
WIDTH = 82  # characters per line beside the notes
FULL = 132  # without notes
SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_", "#": r"\#", "%": r"\%", "&": r"\&", "$": r"\$", "^": r"\^{}", "~": r"\~{}", "'": r"\textquotesingle{}", '"': r"\textquotedbl{}",
           "`": r"\textasciigrave{}", "-": r"{-}", " ": r"\ ", "<": r"{<}", ">": r"{>}", ",": r"{,}"}
STYLE = [(Token.Comment, "PC"), (Token.Literal.String, "PS"), (Token.Keyword, "PK"), (Token.Operator.Word, "PK"), (Token.Name.Function, "PF"), (Token.Name.Class, "PF")]


class Listing:
    """``start``/``end``: text of the first and last line (``end`` is searched after ``start``); ``after``: search ``start`` only after this text.

    notes : ``[(text of the line, note)]``; every text has to occur in exactly one line of the passage.
    skip : ``[(text of the first line, text of the last line)]`` left out and shown as dots.
    """

    def __init__(self, id, file, start, end, notes=(), skip=(), after=None, title=None, docstring=False, template=False):
        self.template = template  # MATLAB source inside a Python string
        self.id, self.file, self.start, self.end, self.notes, self.skip, self.after, self.title, self.docstring = id, file, start, end, list(notes), list(skip), after, title, docstring

    def source(self):
        return (ROOT / self.file).read_text(encoding="utf-8").splitlines(), self.file

    def lines(self):
        """``[(number or None, text)]`` of the passage."""
        src, name = self.source()
        first = 0
        if self.after:
            first = next((i for i, l in enumerate(src) if self.after in l), None)
            if first is None:
                raise LookupError(f"{self.id}: '{self.after}' not found in {name}")
        a = next((i for i in range(first, len(src)) if self.start in src[i]), None)
        if a is None:
            raise LookupError(f"{self.id}: '{self.start}' not found in {name}")
        b = next((i for i in range(a, len(src)) if self.end in src[i]), None)
        if b is None:
            raise LookupError(f"{self.id}: '{self.end}' not found in {name} after line {a + 1}")
        if self.template:
            src = [re.sub(r'^\w+ = """', "", l).replace("\\t", "    ") for l in src]
        out = [(i + 1, src[i].replace("\t", "    ").rstrip()) for i in range(a, b + 1)]
        if not self.docstring:  # leave out docstrings of functions and classes
            keep, inside = [], False
            for n, (i, l) in enumerate(out):
                s = l.strip()
                if not inside and s.startswith(('"""', 'r"""')) and n and out[n - 1][1].rstrip().endswith(":"):
                    inside = not (s.count('"""') >= 2)
                    continue
                if inside:
                    inside = '"""' not in s
                    continue
                keep.append((i, l))
            out = keep
        for s, e in self.skip:
            i = next((k for k, (_, l) in enumerate(out) if s in l), None)
            j = None if i is None else next((k for k in range(i, len(out)) if e in out[k][1]), None)
            if j is None:
                raise LookupError(f"{self.id}: passage to leave out not found: '{s}' ... '{e}'")
            ind = len(out[i][1]) - len(out[i][1].lstrip())
            out[i : j + 1] = [(None, " " * ind + "...")]
        ind = min(len(l) - len(l.lstrip()) for _, l in out if l.strip())
        return [(i, l[ind:]) for i, l in out]

    def rows(self):
        """``[([(number, text)], note)]``: lines up to the next annotated one share a row with the note."""
        lines, at = self.lines(), {}
        for text, note in self.notes:
            hit = [k for k, (_, l) in enumerate(lines) if text in l]
            if len(hit) != 1:
                raise LookupError(f"{self.id}: '{text}' occurs in {len(hit)} lines")
            if hit[0] in at:
                raise LookupError(f"{self.id}: two notes on the line '{text}'")
            at[hit[0]] = note
        rows = []
        for k, l in enumerate(lines):
            if k in at or not rows or (len(rows[-1][0]) >= 14 and l[1].strip()):
                rows.append(([], at.get(k, "")))
            rows[-1][0].append(l)
        return rows

    def write(self):
        rows = self.rows()
        wide = not self.notes
        lexer = MatlabLexer() if self.file.endswith(".m") or self.template else PythonLexer()
        text = "\n".join(l for r, _ in rows for _, l in r)
        coloured = iter(highlight(text, lexer))
        out = []
        for r, note in rows:
            code = []
            for i, _ in r:
                code += [rf"\codeline{{{i if k == 0 and i else ''}}}{{{l}}}" for k, l in enumerate(wrap(next(coloured), FULL if wide else WIDTH))]
            out.append((r"\codefull{" if wide else r"\coderow{") + "\n".join(code) + ("}" if wide else "}{" + note + "}"))
        name = self.source()[1]
        num = [i for r, _ in rows for i, _ in r if i]
        where = f"{name}, lines {num[0]}--{num[-1]}" if num else name
        title = (self.title or "").replace("_", r"\_") + (r"\hfill " if self.title else "") + r"{\normalfont\ttfamily\scriptsize " + where.replace("_", r"\_") + "}"
        (GEN / f"{self.id}.tex").write_text(f"\\begin{{codebox}}{{{title}}}\n" + "\n".join(out) + "\n\\end{codebox}\n", encoding="utf-8")


class Cell(Listing):
    """A cell of the notebook, found by a text that it contains; ``output=True`` prints its text output below."""

    def __init__(self, id, contains, notes=(), start=None, end=None, output=True, **kw):
        super().__init__(id, "Examples/two_wings_FFWT.ipynb", start, end, notes, **kw)
        self.contains, self.output = contains, output

    def cell(self):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        hit = [(i, c) for i, c in enumerate(cells) if c["cell_type"] == "code" and self.contains in "".join(c["source"])]
        if len(hit) != 1:
            raise LookupError(f"{self.id}: {len(hit)} cells contain '{self.contains}'")
        return hit[0]

    def source(self):
        i, c = self.cell()
        src = "".join(c["source"]).splitlines()
        src[-1] += " "
        self.start, self.end = self.start or src[0], self.end or src[-1]
        return src, f"two_wings_FFWT.ipynb, cell {i}"

    def write(self):
        super().write()
        if self.output:
            text = "".join("".join(o.get("text", "")) for o in self.cell()[1]["outputs"] if o["output_type"] == "stream")
            if not text.strip():
                raise LookupError(f"{self.id}: the cell has no output; run the notebook")
            with open(GEN / f"{self.id}.tex", "a", encoding="utf-8") as fh:
                fh.write(output(text))


class Program(Listing):
    """A file of ``snippets`` that is run; its output is printed below the code."""

    def __init__(self, id, notes=(), start=None, end=None, **kw):
        super().__init__(id, f"docs/moyra_guide/snippets/{id}.py", start, end, notes, **kw)

    def source(self):
        src = (ROOT / self.file).read_text(encoding="utf-8").splitlines()
        src[-1] += " "  # it may repeat an earlier line
        self.start, self.end = self.start or src[0], self.end or src[-1]
        return src, self.file

    def write(self):
        super().write()
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
        r = subprocess.run([sys.executable, str(ROOT / self.file)], capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(HERE))
        if r.returncode:
            raise RuntimeError(f"{self.id}: {r.stderr[-1500:]}")
        with open(GEN / f"{self.id}.tex", "a", encoding="utf-8") as fh:
            fh.write(output(r.stdout))


# ====================================================================== text to TeX
def tex(s):
    return "".join(SPECIAL.get(c, c) for c in s)


def highlight(text, lexer):
    """Lines as lists of ``(macro or None, text)``."""
    lines = [[]]
    for kind, value in lex(text, lexer):
        macro = next((m for t, m in STYLE if kind in t), None)
        for k, part in enumerate(value.split("\n")):
            if k:
                lines.append([])
            if part:
                lines[-1].append((macro, part))
    return lines


def wrap(line, width):
    """TeX of one source line, broken into pieces of at most ``width`` characters after spaces, commas or brackets."""
    chars = [(m, c) for m, s in line for c in s]
    ind = next((k for k, (_, c) in enumerate(chars) if c != " "), 0)
    out, first = [], True
    while chars:
        room = width if first else width - ind - 4
        if len(chars) > room:
            cut = max((k for k in range(ind + 8 if first else 8, room) if chars[k][1] in " ,("), default=room - 1) + 1
        else:
            cut = len(chars)
        part, chars = chars[:cut], chars[cut:]
        while chars and chars[0][1] == " ":
            chars = chars[1:]
        s, k = "" if first else r"\ " * (ind + 3) + r"\codebreak{}", 0
        while k < len(part):
            j = k
            while j < len(part) and part[j][0] == part[k][0]:
                j += 1
            body = tex("".join(c for _, c in part[k:j]))
            s += rf"\{part[k][0]}{{{body}}}" if part[k][0] else body
            k = j
        out.append(s)
        first = False
    return out or [""]


def output(text):
    lines = []
    for l in text.rstrip().splitlines():
        l = l.rstrip()
        lines += [l[k : k + 128] for k in range(0, max(len(l), 1), 128)]
    return "\\begin{outbox}\n" + "\n".join(rf"\codeline{{}}{{{tex(l)}}}" for l in lines) + "\n\\end{outbox}\n"


def pictures():
    """Pictures of the notebook: gen/nb_<number of the cell>.png."""
    coco = ROOT / "Examples" / "two_wing_ffwt" / "results" / "coco_two_wings.png"  # written by coco_two_wings.m
    if coco.exists():
        (GEN / coco.name).write_bytes(coco.read_bytes())
    for i, c in enumerate(json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]):
        for o in c.get("outputs", []):
            if "image/png" in o.get("data", {}):
                im = Image.open(io.BytesIO(base64.b64decode("".join(o["data"]["image/png"])))).convert("RGB")
                box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()  # without the white margin
                im.crop([max(box[0] - 6, 0), max(box[1] - 6, 0), min(box[2] + 6, im.width), min(box[3] + 6, im.height)]).save(GEN / f"nb_{i}.png")


def rst(s):
    """First sentence of a docstring in TeX."""
    s = re.sub(r"\s+", " ", re.split(r"\n\s*\n", s.strip())[0])
    s = re.split(r"(?<=[a-z0-9`)\]])(?<!e\.g)\.(?= [A-Z`]|$)", s)[0].rstrip(".:")
    out = []
    for k, part in enumerate(re.split(r"``(.+?)``", s)):
        if k % 2:
            out.append(rf"\code{{{tex(part)}}}")
            continue
        part = re.sub(r":\w+:`~?(?:[\w.]*\.)?(\w+)`", r"@@\1@@", part)
        out += [rf"\code{{{tex(p)}}}" if j % 2 else p.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("^", r"\^{}") for j, p in enumerate(re.sub(r"\*(\w[^*]*)\*", r"\\emph{\1}", part).split("@@"))]
    return "".join(out) + "."


def reference():
    """gen/api.tex and gen/equations.tex."""
    from notes import API, EQUATIONS

    rows = []
    for file, cls, names, texts in API:
        tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
        body = tree.body if cls is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
        funs = {n.name: n for n in body if isinstance(n, ast.FunctionDef)}
        rows.append(rf"\multicolumn{{2}}{{@{{}}l}}{{\textbf{{{tex(cls) if cls else 'Functions'}}}\hfill\code{{\scriptsize {tex(file)}}}}}\\*[1pt]")
        for name in names or ["__init__"] + [n for n in funs if not n.startswith("_")]:
            f = funs[name]
            doc = texts.get(name) or ast.get_docstring(f)
            if not doc:
                raise LookupError(f"{file}: {cls}.{name} has no docstring")
            args = re.sub(r"^self(, )?", "", ast.unparse(f.args))
            args = args if len(args) < 150 else args[: args.rindex(",", 0, 150)] + ", ..."
            shown = cls if name == "__init__" else name
            rows.append(rf"\code{{{tex(shown)}}}\newline{{\scriptsize\code{{({tex(args)})}}}} & {doc if name in texts else rst(doc)}\\[2pt]")
        rows.append(r"\midrule")
    (GEN / "api.tex").write_text("\n".join(rows[:-1]) + "\\bottomrule", encoding="utf-8")
    out = []
    for eq, what, fun, file, test, tfile in EQUATIONS:
        for name, f in ((fun, file), (test, tfile)):
            if f"def {name}(" not in (ROOT / f).read_text(encoding="utf-8"):
                raise LookupError(f"reference table: no function {name} in {f}")
        out.append(rf"{eq} & {what} & \code{{{tex(fun)}}} & \code{{{tex(file.split('/')[-1])}}} & \code{{\scriptsize {tex(test)}}}\\")
    (GEN / "equations.tex").write_text("\n".join(out) + "\\bottomrule", encoding="utf-8")


def check():
    from notes import LISTINGS

    if len({l.id for l in LISTINGS}) < len(LISTINGS):
        raise ValueError("two listings with the same name")
    bad = []
    for l in LISTINGS:
        try:
            l.rows()
        except LookupError as e:
            bad.append(str(e))
    if bad:
        raise LookupError("\n".join(["the code has changed:", *bad]))
    used = set(re.findall(r"\\listing\{(\w+)\}", "".join(f.read_text(encoding="utf-8") for f in HERE.glob("*.tex"))))
    names = {l.id for l in LISTINGS}
    if used - names or names - used:
        raise LookupError(f"not in notes.py: {sorted(used - names)}; not in the text: {sorted(names - used)}")
    return LISTINGS


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.modules["listings"] = sys.modules["__main__"]
    todo = check()
    if "--check" not in sys.argv:
        GEN.mkdir(exist_ok=True)
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda l: l.write(), todo))
        pictures()
        reference()
    print(f"{len(todo)} listings: every passage and every annotated line found")
