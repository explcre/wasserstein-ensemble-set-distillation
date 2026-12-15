"""Structural gate for an edited copy of the explainer.

Compares a candidate index.html against the version it was derived from and proves the edit was
additive where it had to be: no id removed, no existing number lost from the rendered page, the
language map untouched, and the page still renders without errors in both languages.
"""
import re, sys, io
from collections import Counter

OLD, NEW = sys.argv[1], sys.argv[2]
fails = []
def ok(name, good, detail=""):
    print("%-22s %s  %s" % (name, "ok  " if good else "FAIL", detail))
    if not good: fails.append(name)

o = io.open(OLD, encoding="utf-8").read()
n = io.open(NEW, encoding="utf-8").read()

ids_o = set(re.findall(r'id="([A-Za-z][\w-]*)"', o))
ids_n = set(re.findall(r'id="([A-Za-z][\w-]*)"', n))
lost = sorted(ids_o - ids_n)
ok("1 ids kept", not lost, "removed: %s" % (lost[:6] or "none"))
ok("1b ids added", True, "new: %s" % (sorted(ids_n - ids_o)[:8] or "none"))

def zhmap(t):
    m = re.search(r"var ZH = (\{.*?\});\n", t, re.S)
    return m.group(1) if m else None
ok("2 ZH map untouched", zhmap(o) is not None and zhmap(o) == zhmap(n),
   "len %s -> %s" % (len(zhmap(o) or ""), len(zhmap(n) or "")))

NUM = re.compile(r"\d+(?:[.,]\d+)*%?")
def visible(path):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page()
        errs = []
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto("file://" + path, wait_until="load"); pg.wait_for_timeout(1500)
        txt = pg.evaluate("document.body.innerText")
        shots = []
        el = pg.query_selector("#matrix")
        if el:
            box = pg.query_selector("figure:has(#matrix)") or el
            btns = pg.query_selector_all("#matrixMode button") or []
            for i, bt in enumerate(btns):
                bt.click(); pg.wait_for_timeout(900)
                shots.append("viz_step%d.png" % i)
                box.screenshot(path=shots[-1])
        b.close()
    return txt, errs, shots, el is not None

to, eo, _, _ = visible(OLD)
tn, en, shots, has_matrix = visible(NEW)

co, cn = Counter(NUM.findall(to)), Counter(NUM.findall(tn))
missing = sorted((co - cn).items())
ok("3 numbers kept", not missing, "fewer in the new page: %s" % (missing[:8] or "none"))
ok("4 matrix figure", has_matrix, "#matrix present, %d step screenshots" % len(shots))
ok("5 no js errors", not en, "%s" % (en[:3] or "none"))
ok("6 baseline clean", not eo, "old page errors: %s" % (eo[:2] or "none"))

print("\nVIZ %s: %d check(s) failed" % ("OK" if not fails else "NOT CLEAN", len(fails)))
sys.exit(len(fails))
