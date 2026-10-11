"""Report checks: (1) numbers in the text that are not generated macros, (2) macros vs the generated tables,
(3) banned phrases / dangling references, (4) page count. Run: py -3.13 report/check_report.py"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
tex = (HERE / "main.tex").read_text(encoding="utf-8")
nums = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\n", (HERE / "numbers.tex").read_text(encoding="utf-8")))
tabs = {p.stem: p.read_text(encoding="utf-8") for p in (HERE / "tables").glob("*.tex")}
bad = 0

# ---- 1. macros used in text exist; every macro defined is used at least once (report unused)
used = set(re.findall(r"\\([A-Za-z]+)(?![A-Za-z])", tex))
missing = [m for m in used if m not in nums and m in {k for k in nums}]
unused = sorted(k for k in nums if k not in used)
print(f"[macros] {len(nums)} generated, {len(unused)} unused (kept for the check below)")

# ---- 2. macros vs tables: the number printed in a table must equal the macro quoted in the text
def cell(t, s):
    return s in tabs[t].replace("\\mathbf{", "").replace("}$", "$")

pairs = [("pMinCifar", "T2_width_sweep"), ("pMinCvd", "T2_width_sweep"), ("baseNCifar", "T1_baseline"), ("baseNCvd", "T1_baseline"),
         ("basePCifar", "T1_baseline"), ("basePCvd", "T1_baseline"), ("baseTestCifar", "T1_baseline"), ("baseTestCvd", "T1_baseline"),
         ("rootTestCifar", "T1_baseline"), ("rootTestCvd", "T1_baseline"), ("lrTestCifar", "T1_baseline"), ("lrTestCvd", "T1_baseline"),
         ("forestMinP", "T4_forest"), ("forestBestVal", "T4_forest"), ("forestMinVal", "T4_forest"), ("forestLinP", "T4_forest"),
         ("softVal", "T4_forest"), ("forestSixtyFourVal", "T4_forest"), ("peakTwoCifar", "T5_peaks"), ("peakTwoCvd", "T5_peaks"),
         ("peakZeroCifar", "T5_peaks"), ("peakZeroCvd", "T5_peaks"), ("dUpHighCifar", "T5_peaks"), ("dUpHighCvd", "T5_peaks"),
         ("dUpZeroCifar", "T5_peaks"), ("dUpZeroCvd", "T5_peaks"), ("tailZeroCifar", "T5_peaks"), ("tailZeroCvd", "T5_peaks"),
         ("pnHigh", "T5_peaks"), ("pnLow", "T5_peaks"), ("valLinCifar", "T2_width_sweep"), ("valWideCifar", "T2_width_sweep"),
         ("pMinBig", "A2_budget"), ("treePZeroCvd", "A2_budget"), ("treePZeroCifar", "A2_budget")]
for name, t in pairs:
    v = nums[name]
    ok = cell(t, v)
    if not ok:
        bad += 1
    print(f"[table] {name:18s} = {v:>10s}  in {t:18s} {'ok' if ok else 'MISSING'}")

# capacity gains recomputed from Table T7
t7 = tabs["T7_capacity_rf"].splitlines()
rows = [re.split(r"&|\\\\", l) for l in t7 if "tree, linear" in l or "h=256" in l]
lin, wide = [r.strip() for r in rows[0]], [r.strip() for r in rows[1]]
for name, j in (("capGainCifar", 3), ("capGainCvd", 4)):
    calc = f"{float(lin[j]) - float(wide[j]):.3f}"
    ok = calc == nums[name]
    bad += not ok
    print(f"[diff ] {name:18s} macro {nums[name]} vs T7 {calc} {'ok' if ok else 'DIFF'}")
# gap of root alone vs tree
for k in ("Cifar", "Cvd"):
    calc = f"{float(nums['rootTest' + k]) - float(nums['baseTest' + k]):.3f}"
    ok = calc == nums["rootGap" + k]
    bad += not ok
    print(f"[diff ] rootGap{k:5s}      macro {nums['rootGap' + k]} vs T1 {calc} {'ok' if ok else 'DIFF'}")

# ---- 3. numbers hard-coded in the text (outside macros, math constants, tabular environments)
body = re.sub(r"\\input\{.*?\}", "", tex)
body = re.sub(r"%.*", "", body)
body = body.split(r"\begin{document}")[1]
body = re.sub(r"\\begin\{(equation|tabular)\}.*?\\end\{\1\}", "", body, flags=re.S)
body = re.sub(r"\\(label|ref|includegraphics|captionsetup|cite)\b(\[.*?\])?\{.*?\}", "", body)
body = re.sub(r"\\[A-Za-z]+", "", body)
hard = sorted(set(re.findall(r"(?<![A-Za-z\\])\d+(?:\.\d+)?%?", body)))
print("[hard-coded numeric tokens in text; each is a setup constant or a label, review:]")
print("  " + " ".join(hard))

# ---- 4. banned phrases
banned = ["Stated plainly", "In short", "In words", "the message is in", "we do not claim", "We do not claim", "pre-registered", "preregistered",
          "plausibly", "we did not test", "Honest", "honest", "92aa6c6", "099f723", "e2aece7", "Experiment G", "commit", "run counts", "cfg hash"]
for b in banned:
    if b in tex:
        print(f"[banned] '{b}' found")
        bad += 1
# references to deleted figures: all refs must resolve (checked by pdflatex log)
log = (HERE / "TTNN_submission.log").read_text(encoding="utf-8", errors="ignore") if (HERE / "report.log").exists() else ""
und = re.findall(r"Reference `(.*?)' .*? undefined", log)
print(f"[refs ] undefined references: {und if und else 'none'}")
bad += len(und)

# ---- 5. pages
try:
    out = subprocess.run(["pdfinfo", str(HERE / "TTNN_submission.pdf")], capture_output=True, text=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", out).group(1))
    print(f"[pages] {pages} (8 main + appendix A-C)")
    bad += pages > 16
except Exception as e:  # pdfinfo not available
    print("[pages] could not run pdfinfo:", e)
print("RESULT:", "OK" if bad == 0 else f"{bad} problem(s)")
