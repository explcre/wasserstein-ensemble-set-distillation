"""Gate for the explainer's language toggle.

Loads the page in headless chromium and proves four things a diff cannot:
  1  English on load, and ZERO console/page errors in either language
  2  the toggle produces Chinese: a large share of the visible text is CJK
  3  toggling back restores the English text EXACTLY (byte-for-byte innerText)
  4  every number token visible in English is still visible in Chinese
Exit status is the number of failed checks.
"""
import re, sys
from playwright.sync_api import sync_playwright

PATH = sys.argv[1]
fails = []
def ok(name, good, detail=""):
    print("%-22s %s  %s" % (name, "ok  " if good else "FAIL", detail))
    if not good: fails.append(name)

NUM = re.compile(r"\d+(?:[.,]\d+)*%?")
CJK = re.compile(r"[一-鿿]")

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page()
    errs = []
    page.on("console", lambda m: errs.append("console:%s:%s" % (m.type, m.text)) if m.type == "error" else None)
    page.on("pageerror", lambda e: errs.append("pageerror:%s" % e))
    page.goto("file://" + PATH, wait_until="load")
    page.wait_for_timeout(1200)

    en0 = page.evaluate("document.body.innerText")
    btn = page.query_selector("#lang")
    ok("0 button exists", btn is not None, "#lang")
    if btn is None:
        b.close(); sys.exit(1)

    # The toggle's own label reads a Chinese word while the page is English -- that is the affordance,
    # not a leak, so it is excluded rather than the threshold being loosened.
    body_en = page.evaluate("(() => {const b=document.getElementById('lang');const s=b.textContent;"
                            "b.textContent='';const t=document.body.innerText;b.textContent=s;return t})()")
    ok("1 english on load", len(CJK.findall(body_en)) == 0,
       "CJK chars on first paint, toggle label excluded: %d" % len(CJK.findall(body_en)))

    btn.click(); page.wait_for_timeout(600)
    zh = page.evaluate("document.body.innerText")
    cjk = len(CJK.findall(zh))
    ok("2 chinese after click", cjk > 1500, "CJK chars: %d" % cjk)
    ok("2b html lang", page.evaluate("document.documentElement.lang") == "zh-CN",
       "lang=%s" % page.evaluate("document.documentElement.lang"))

    # A figure that repaints on every animation frame cannot be translated by the page's observer
    # (it would walk the whole DOM 60 times a second), so it carries data-self-zh and translates its
    # own labels on the zhchange event. Prove that path really runs: its text must be Chinese too.
    selves = page.evaluate("()=>[...document.querySelectorAll('[data-self-zh]')].map(e=>e.id)")
    for sid in selves:
        page.evaluate("id=>document.getElementById(id).scrollIntoView()", sid)
        page.wait_for_timeout(1400)
        txt = page.evaluate("id=>[...document.getElementById(id).querySelectorAll('text')]"
                            ".map(t=>t.textContent).join(' ')", sid)
        latin = [w for w in txt.split() if re.match(r"^[A-Za-z]{3,}$", w)]
        ok("2c self-translating #%s" % sid, bool(CJK.findall(txt)) and not latin,
           "CJK %d, untranslated words %s" % (len(CJK.findall(txt)), latin[:4] or "none"))

    btn.click(); page.wait_for_timeout(600)
    en1 = page.evaluate("document.body.innerText")
    same = en1 == en0
    if not same:
        a, c = en0.split("\n"), en1.split("\n")
        diff = [i for i in range(max(len(a), len(c)))
                if (a[i] if i < len(a) else None) != (c[i] if i < len(c) else None)]
        detail = "%d lines differ, first at %d: %r vs %r" % (
            len(diff), diff[0], a[diff[0]][:60] if diff[0] < len(a) else None,
            c[diff[0]][:60] if diff[0] < len(c) else None)
    else:
        detail = "innerText identical after a round trip (%d chars)" % len(en0)
    ok("3 english restored", same, detail)

    # Multiset, not set: a figure that appears three times in English and twice in Chinese means one
    # translation silently dropped it, and a set difference would call that clean.
    from collections import Counter
    # "2D"/"3D" are words, not measurements: Chinese renders them 二维 / 三维, so drop them from
    # the English side before counting rather than demanding a digit the translation should not have.
    DIM = re.compile(r"\b[23]D\b")
    ce, cz = Counter(NUM.findall(DIM.sub("", en0))), Counter(NUM.findall(zh))
    miss = sorted((ce - cz).items())
    ok("4 numbers kept", not miss, "fewer occurrences in Chinese: %s" % (miss[:8] or "none"))

    ok("5 no js errors", not errs, "%s" % (errs[:3] or "none"))
    b.close()

print("\nI18N %s: %d check(s) failed" % ("OK" if not fails else "NOT CLEAN", len(fails)))
sys.exit(len(fails))
