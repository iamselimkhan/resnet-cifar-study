"""Check that every decimal number in the report / slides comes from a results file.

Collects all numbers from results/tables/*.csv, results/summaries/*.json and a short list of published
values from the paper, then lists every decimal in the document that is not among them (after rounding to
the precision written). Exit code 1 if anything is unexplained.

  python reports/audit_numbers.py reports/report.docx [reports/slides.pptx ...]
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r"(?<![\w.:])-?\d+\.\d+(?:e[+-]?\d+)?|(?<![\w.:])\d+e[+-]?\d+")  # ':' skips arXiv ids

# Published values (He et al. 2016a, Table 6) and fixed constants of the method, not results.
KNOWN = {"8.75", "7.51", "7.17", "6.97", "6.43", "6.61", "0.16", "0.27", "0.46", "0.66", "0.85", "1.7",
         "0.1", "0.9", "0.01", "0.05", "1.0", "1e-4", "1e-3", "1e-5", "1e3", "1e4", "2.3", "1.8",
         "62.14"}  # 62.14: Gate 5 plain-56 float32 val error, recorded in PROJECT_LOG.md (gate run, no summary file)


def source_values():
    vals = set()
    for f in list((ROOT / "results" / "tables").glob("*.csv")) + list((ROOT / "results" / "summaries").glob("*.json")):
        for m in re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", f.read_text(encoding="utf-8", errors="ignore")):
            try:
                vals.add(float(m))
            except ValueError:
                pass
    return vals


def doc_text(path):
    path = Path(path)
    if path.suffix == ".docx":
        from docx import Document
        d = Document(path)
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts += [c.text for c in row.cells]
        return "\n".join(parts)
    from pptx import Presentation
    parts = []
    for s in Presentation(path).slides:
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    parts += [c.text for c in row.cells]
    return "\n".join(parts)


def explained(tok, vals):
    if tok in KNOWN:
        return True
    x = float(tok)
    if "e" in tok.lower():  # 2.83e10 / 3.4e-6: tolerance = half a unit in the last written mantissa digit
        mant, exp = tok.lower().split("e")
        dec = len(mant.split(".")[1]) if "." in mant else 0
        tol = 0.5 * 10 ** (int(exp) - dec) * (1 + 1e-9)
        return any(abs(v - x) <= tol for v in vals)
    dec = len(tok.split(".")[1])
    tol = 0.5 * 10 ** (-dec) + 1e-9
    return any(abs(v - x) <= tol for v in vals) or any(abs(abs(v) - abs(x)) <= tol for v in vals)


def main():
    vals = source_values()
    bad = 0
    for path in sys.argv[1:]:
        text = doc_text(path)
        text = re.sub(r"(?m)^(Appendix [A-C]  |\d+\.\d+  )", "", text)  # section numbers like "8.3  Training"
        toks = NUM.findall(text)
        missing = sorted({t for t in toks if not explained(t, vals)}, key=float)
        print(f"{path}: {len(toks)} decimal numbers, {len(missing)} not found in results files")
        for t in missing:
            i = text.find(t)
            print(f"   {t:>10}   …{text[max(0, i - 60):i + 30].replace(chr(10), ' ')}…")
        bad += len(missing)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
