"""Build an editable Word version of the manuscript for co-author discussion (pandoc).
Section, figure and table numbers and cross-references are resolved from the LaTeX .aux of preprint.tex."""
import re, subprocess, pathlib
H = pathlib.Path(__file__).parent
aux = (H / "preprint.aux").read_text()
labels = {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux)}
body = (H / "body.tex").read_text() + "\n" + (H / "appendix.tex").read_text()

# number sections in document order (main: 1, 2, ...; after \appendix: A, B, ...)
out, sec, sub, appendix = [], 0, 0, False
for line in body.split("\n"):
    if line.strip() == "\\appendix":
        appendix, sec = True, 0
        continue
    m = re.match(r"\\(sub)?section\{(.+)\}\s*$", line)
    if m:
        if m.group(1):
            sub += 1
            num = f"{sec}.{sub}"
            line = f"\\subsection*{{{num} {m.group(2)}}}"
        else:
            sec += 1; sub = 0
            num = chr(64 + sec) if appendix else str(sec)
            line = f"\\section*{{{num} {m.group(2)}}}"
    out.append(line)
body = "\n".join(out)
body = re.sub(r"\\label\{[^}]+\}", "", body)
body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], body)

# number figure and table captions in order
counts = {"figure": 0, "table": 0}
def cap(env):
    def f(m):
        counts[env] += 1
        return f"\\caption{{{'Figure' if env == 'figure' else 'Table'} {counts[env]}. "
    return f
parts = re.split(r"(\\begin\{(?:figure|table)\})", body)
res, env = [], None
for p in parts:
    m = re.match(r"\\begin\{(figure|table)\}", p)
    if m:
        env = m.group(1); res.append(p); continue
    if env:
        p = re.sub(r"\\caption\{", cap(env), p, count=1); env = None
    res.append(p)
body = "".join(res)

# Word-friendly text
body = re.sub(r"\\cmidrule(\([a-z]+\))?\{[^}]*\}", "", body)
body = body.replace("\\begin{abstract}", "\\section*{Abstract}").replace("\\end{abstract}", "")
body = body.replace(">{\\raggedright\\arraybackslash}", "").replace("\\addlinespace", "").replace("\\small", "")
body = re.sub(r"figures/([A-Za-z0-9_]+)\.pdf", r"figures/\1.png", body)
def plain_math(m):
    s = m.group(1).replace("\\times", "×").replace("\\alpha", "α").replace("-", "−").replace("\\%", "%")
    return s if "\\" not in s else m.group(0)
body = re.sub(r"\$([^$]+)\$", plain_math, body)
body = body.replace("~", " ")

aff = "Department of Urology and Tisch Cancer Institute, Icahn School of Medicine at Mount Sinai, New York, NY, USA"
doc = rf"""\documentclass{{article}}
\title{{Evaluating a Prostate Cancer Research Agent Against Matched Language-Model Hosts}}
\begin{{document}}
\maketitle
\noindent Wenchang Yue*, Ashutosh K. Tewari, Babu J. Padanilam*

\noindent {aff}

\noindent *Corresponding authors: wenchang.yue@mountsinai.org; Babu.Padanilam@mountsinai.org

\noindent DRAFT FOR CO-AUTHOR DISCUSSION. Generated from the LaTeX source; the PDF (TMLR format) is the reference layout.

{body}

\section*{{References}}
\end{{document}}
"""
(H / "_docx_master.tex").write_text(doc)
subprocess.run(["pandoc", "_docx_master.tex", "-f", "latex", "-o", "manuscript_for_discussion.docx", "--citeproc",
                "--bibliography", "references.bib", "--resource-path", ".", "-M", "link-citations=false"], cwd=H, check=True)

# widen every table to the full text width (Letter, 1-inch margins = 9360 twips); fixed layout, columns scaled
import zipfile, shutil
src = H / "manuscript_for_discussion.docx"; tmp = H / "_tmp.docx"
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        if item.filename.endswith("/"):
            continue
        data = zin.read(item.filename)
        if item.filename == "word/document.xml":
            x = data.decode("utf-8")
            x = x.replace(">Https://", ">https://")  # citeproc capitalises a URL that opens a note
            ratios = iter([[0.6, 1.7, 1, 1, 1, 1.4, 1.4], [0.5, 2.6, 1, 1, 1, 1], [2.1, 3.6, 4.1, 4.3], [1.2, 9.4, 3.6],
                           [1.0, 2.0, 1.3, 1.4, 7.9], [3.6, 10.6]])  # tables 1-6, from the LaTeX column specs
            def fix(t):
                tbl = t.group(0)
                cols = [int(v) for v in re.findall(r'<w:gridCol w:w="(\d+)"', tbl)]
                r = next(ratios, None)
                if r and len(r) == len(cols):
                    cols = r
                if cols:
                    tot = sum(cols); new = [round(c * 9360 / tot) for c in cols]
                    it = iter(new)
                    tbl = re.sub(r'<w:gridCol w:w="\d+"', lambda m: f'<w:gridCol w:w="{next(it)}"', tbl)
                tbl = re.sub(r'<w:tblW [^>]*/>', '<w:tblW w:type="dxa" w:w="9360"/>', tbl, count=1)
                tbl = re.sub(r'<w:tcW [^>]*/>', '', tbl)
                widths = [int(v) for v in re.findall(r'<w:gridCol w:w="(\d+)"', tbl)]
                def row_fix(rm):
                    row, col = rm.group(0), [0]
                    def cell_fix(cm):
                        cell = cm.group(0)
                        span = re.search(r'<w:gridSpan w:val="(\d+)"', cell)
                        n = int(span.group(1)) if span else 1
                        w = sum(widths[col[0]:col[0] + n]); col[0] += n
                        tcw = f'<w:tcW w:w="{w}" w:type="dxa"/>'
                        if "<w:tcPr>" in cell:
                            cell = re.sub(r'(<w:tcPr>(?:<w:cnfStyle [^>]*/>)?)', r'\1' + tcw, cell, count=1)
                        else:
                            cell = cell.replace("<w:tc>", "<w:tc><w:tcPr>" + tcw + "</w:tcPr>", 1)
                        return cell
                    return re.sub(r"<w:tc>.*?</w:tc>", cell_fix, row, flags=re.S)
                tbl = re.sub(r"<w:tr[ >].*?</w:tr>", row_fix, tbl, flags=re.S)
                return tbl
            x = re.sub(r"<w:tbl>.*?</w:tbl>", fix, x, flags=re.S)
            data = x.encode("utf-8")
        zout.writestr(item, data)
shutil.move(tmp, src)
print("written manuscript_for_discussion.docx")
