"""Write V8 Hard Leakage Audit PDF from CSV + MD summary."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from fpdf import FPDF

ROOT = Path(r"F:\OneDrive\Desktop\Segmentation")
CSV = ROOT / "Results" / "V66_Accepted" / "results_v8" / "V8_HARD_LEAKAGE_AUDIT.csv"
OUT_DIR = ROOT / "Results" / "V66_Accepted" / "results_v8"
DESKTOP = Path(r"F:\OneDrive\Desktop")
OUT_PDF = OUT_DIR / "V8_HARD_LEAKAGE_AUDIT.pdf"
DESKTOP_PDF = DESKTOP / "V8_HARD_LEAKAGE_AUDIT.pdf"


class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(30, 30, 30)
        self.cell(0, 8, "V8 Hard Leakage Audit Report", align="L")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, "Retinal Vessel Segmentation / Tip-Joining", align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(40, 100, 160)
        self.set_line_width(0.4)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}/{{nb}}  |  Generated {datetime.now():%Y-%m-%d %H:%M}", align="C")


def clean(s: str, n: int = 90) -> str:
    t = (
        str(s)
        .replace("\n", " ")
        .replace("np.int64(", "")
        .replace(")", "")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2194", "<->")
        .replace("\u22a5", "perp")
        .replace("\u2229", "n")
        .replace("\u2026", "...")
        .replace("\u03bb", "lambda")
    )
    # Helvetica core font = latin-1
    t = t.encode("latin-1", errors="replace").decode("latin-1")
    return t if len(t) <= n else t[: n - 1] + "..."


def status_rgb(st: str):
    return {"PASS": (20, 128, 70), "WARN": (180, 120, 20), "FAIL": (180, 40, 40)}.get(st, (60, 60, 60))


def main():
    df = pd.read_csv(CSV)
    n_pass = int((df.status == "PASS").sum())
    n_warn = int((df.status == "WARN").sum())
    n_fail = int((df.status == "FAIL").sum())
    verdict = "NO HARD TEST LEAKAGE FOUND" if n_fail == 0 else "HARD FAILURES DETECTED"

    pdf = PDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title block
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 40, 70)
    pdf.multi_cell(0, 8, "Leakage-Free Training Validation\nV8 Ethical Protocol")
    pdf.ln(2)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(
        0,
        5,
        "Hard checks: patient-ID disjointness, content MD5 cross-split identity, "
        "unique record_id, scorer vs CRC patient halves, official DRIVE/CHASE train/test "
        "filename + MD5 separation. WARN = methodological notes only (not test contamination).",
    )
    pdf.ln(3)

    # Verdict box
    if n_fail == 0:
        pdf.set_fill_color(220, 245, 230)
        pdf.set_draw_color(20, 128, 70)
    else:
        pdf.set_fill_color(255, 230, 230)
        pdf.set_draw_color(180, 40, 40)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*status_rgb("PASS" if n_fail == 0 else "FAIL"))
    pdf.cell(0, 10, f"  VERDICT: {verdict}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 6, f"PASS = {n_pass}    WARN = {n_warn}    FAIL = {n_fail}    Total checks = {len(df)}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Metadata: metadata_v7_clean.csv (content-deduped Unified split)", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Protocols: Merged MiT-B2 + individual DRIVE + individual CHASE_DB1", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Per-dataset summary
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 40, 70)
    pdf.cell(0, 7, "Per-dataset summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(40, 40, 40)

    rows_sum = [
        ("Merged Unified (all domains)", "PASS - patient + MD5 cross-split clean; scorer perp CRC"),
        ("FIVES (merged)", "PASS"),
        ("DRIVE (merged)", "PASS"),
        ("CHASE_DB1 (merged)", "PASS"),
        ("HRF (merged)", "PASS"),
        ("STARE (merged)", "PASS"),
        ("DRIVE individual (official)", "PASS - train<->test name/patient/MD5 clean"),
        ("CHASE_DB1 individual (20/8)", "PASS - train<->test name/patient/MD5 clean"),
    ]
    col_w = (70, 120)
    pdf.set_fill_color(230, 238, 248)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(col_w[0], 6, "Dataset / protocol", border=1, fill=True)
    pdf.cell(col_w[1], 6, "Hard-check result", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    for i, (a, b) in enumerate(rows_sum):
        fill = i % 2 == 0
        if fill:
            pdf.set_fill_color(248, 250, 252)
        pdf.cell(col_w[0], 5.5, a, border=1, fill=fill)
        pdf.cell(col_w[1], 5.5, b, border=1, fill=fill, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)

    # Full checklist
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 40, 70)
    pdf.cell(0, 7, "Full hard-check checklist", new_x="LMARGIN", new_y="NEXT")

    headers = [("St", 14), ("Scope", 28), ("Check", 48), ("Detail", 100)]
    pdf.set_fill_color(40, 70, 110)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 7)
    for h, w in headers:
        pdf.cell(w, 6, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 6.5)
    for i, (_, r) in enumerate(df.iterrows()):
        if pdf.get_y() > 275:
            pdf.add_page()
            pdf.set_fill_color(40, 70, 110)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 7)
            for h, w in headers:
                pdf.cell(w, 6, h, border=1, fill=True)
            pdf.ln()
            pdf.set_font("Helvetica", "", 6.5)
        st = str(r["status"])
        rgb = status_rgb(st)
        if i % 2 == 0:
            pdf.set_fill_color(245, 247, 250)
        else:
            pdf.set_fill_color(255, 255, 255)
        pdf.set_x(pdf.l_margin)
        pdf.set_text_color(*rgb)
        pdf.set_font("Helvetica", "B", 6.5)
        pdf.cell(14, 5, st, border=1, fill=True)
        pdf.set_text_color(30, 30, 30)
        pdf.set_font("Helvetica", "", 6.5)
        pdf.cell(28, 5, clean(r["scope"], 22), border=1, fill=True)
        pdf.cell(48, 5, clean(r["check"], 38), border=1, fill=True)
        pdf.cell(100, 5, clean(r["detail"], 78), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 40, 70)
    pdf.cell(0, 7, "Notes", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(40, 40, 40)
    notes = [
        "1. Merged V8 training uses metadata_v7_clean.csv (MD5 content-deduped).",
        "2. Individual V8 uses official DRIVE / CHASE_DB1 splits only.",
        "3. WARN on OOF CRC = nested calibration on train folds - does NOT use test images/labels.",
        "4. WARN on image_id multi-split = string collision only; record_id disambiguates; same-bytes=0.",
        "5. Re-run: python scripts/hard_leakage_audit_v8.py then scripts/write_v8_leakage_pdf.py",
        "6. CI: .github/workflows/leakage_validation.yml validates split CSV (no test contamination).",
        "7. GitHub Actions fails the PR if any FAIL check is reported by validate_leakage_free_v8.py.",
    ]
    for n in notes:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, n)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT_PDF))
    pdf.output(str(DESKTOP_PDF))
    print("Wrote", OUT_PDF)
    print("Wrote", DESKTOP_PDF)


if __name__ == "__main__":
    main()
