"""Real-browser page checks with locally installed Microsoft Edge (no new packages).

Requires a local HTTP server on http://localhost:8000 serving this folder.
Checks 1366px, 768px, and 375px widths in verify_layout.html, checks the live page DOM
at http://localhost:8000/, and can save full-page PNG screenshots (--screenshots) into
screenshots_local/ for human visual review.
"""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile


def find_edge():
    env_edge = os.environ.get("EDGE_PATH")
    candidates = []
    if env_edge:
        candidates.append(env_edge)
    which = shutil.which("msedge")
    if which:
        candidates.append(which)
    for var in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(var)
        if base:
            candidates.append(os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"))
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise SystemExit("Microsoft Edge not found; set EDGE_PATH to msedge.exe.")


EDGE = find_edge()


def run_edge(url, budget_ms=40000, window_size=None, screenshot_path=None):
    profile = tempfile.mkdtemp(prefix="tell-llm-edge-profile-")
    args = [
        EDGE, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
        f"--user-data-dir={profile}",
    ]
    if window_size:
        args.append(f"--window-size={window_size[0]},{window_size[1]}")
    if screenshot_path:
        args.append(f"--virtual-time-budget={budget_ms}")
        args.append(f"--screenshot={os.path.abspath(screenshot_path)}")
        args.append(url)
    else:
        args.append(f"--virtual-time-budget={budget_ms}")
        args.append("--dump-dom")
        args.append(url)
    proc = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=120)
    if screenshot_path:
        if not os.path.isfile(screenshot_path) or os.path.getsize(screenshot_path) < 10000:
            raise SystemExit(f"Screenshot missing or too small: {screenshot_path}\n{proc.stderr[-1500:]}")
        return None
    if proc.returncode != 0:
        raise SystemExit(f"Edge failed ({proc.returncode}) for {url}:\n{proc.stderr[-1500:]}")
    return proc.stdout


def check_width(r):
    w = r["requestedWidth"]
    errors = []

    def need(cond, msg):
        if not cond:
            errors.append(msg)

    need(r["noHorizontalPageOverflow"], f"horizontal overflow: {r['uncontainedOverflowSample']}")
    need(r["sectionsFit"], "sections exceed viewport width")
    need(not r["hasFakeText"], "FAKE text rendered")
    need(r["tileCount"] == 90 and r["scoreTableRows"] == 5 and r["catTableRows"] == 3, "wrong row/tile counts")
    need(r["cBelowMiddle"] and r["mapsBelowC"], "section order wrong")
    need(r["bodyBackgroundColor"] == "rgb(247, 244, 237)", f"background colour changed: {r['bodyBackgroundColor']}")
    need(r["bodyTextColor"] == "rgb(29, 29, 27)", f"text colour changed: {r['bodyTextColor']}")
    need(r["headingAColor"] == "rgb(27, 58, 107)", f"A colour changed: {r['headingAColor']}")
    need(r["headingBColor"] == "rgb(14, 107, 107)", f"B colour changed: {r['headingBColor']}")
    need(r["headingCColor"] == "rgb(107, 59, 94)", f"C colour changed: {r['headingCColor']}")

    # Fonts and sizes.
    need(r["nonSerifHeading"] == 0, f"{r['nonSerifHeading']} headings not in Source Serif 4")
    need(r["nonSansHtml"] == 0, f"{r['nonSansHtml']} HTML text elements not in IBM Plex Sans")
    need(r["minHtmlFont"] >= 16, f"HTML font size below 16px: {r['minHtmlFont']}")
    need(r["fontsLoaded"].get("ibmPlexSans") is True, "IBM Plex Sans font not loaded in browser")
    need(r["fontsLoaded"].get("sourceSerif4") is True, "Source Serif 4 font not loaded in browser")

    # Overlap and readability.
    need(r["htmlTextOverlapCount"] == 0, f"{r['htmlTextOverlapCount']} HTML text overlaps: {r['htmlTextOverlapSample']}")
    need(r["tileTextClipped"] == 0, f"{r['tileTextClipped']} grid tiles clip text: {r['tileClipSamples']}")
    need(r["heatmapHeaderClipped"] == 0, f"{r['heatmapHeaderClipped']} heatmap headers clip text: {r['heatClipSamples']}")
    b = r["bChartAll90"]
    need(b["maxTextOverlaps"] == 0, f"B chart text overlaps (max over 90 questions): {b['maxTextOverlaps']} {b['failureSamples']}")
    need(b["maxTextBarOverlaps"] == 0, f"B chart labels touch bars: {b['maxTextBarOverlaps']} {b['failureSamples']}")
    need(b["maxOutOfBounds"] == 0, f"B chart labels out of bounds: {b['maxOutOfBounds']} {b['failureSamples']}")
    need(b["minFont"] >= 12, f"B chart labels below 12px: {b['minFont']}")
    need(b["nonSansCount"] == 0, f"B chart labels not IBM Plex Sans: {b['nonSansCount']}")
    need(b["maxScaleDeviation"] < 0.01, f"B chart SVG scaled (labels shrunk/enlarged): deviation {b['maxScaleDeviation']}")
    c = r["cChart"]
    need(c["textOverlaps"] == 0 and c["outOfBounds"] == 0, f"C chart label overlaps/out-of-bounds: {c}")
    need(c["minFont"] >= 12 and c["nonSans"] == 0, f"C chart label font/size issue: {c}")
    need(abs(c["scaleX"] - 1) < 0.01, f"C chart SVG scaled: {c['scaleX']}")

    if w == 1366:
        need(r["middleColumnCount"] == 2 and r["aLeftOfB"], "1366px should place A left of B")
        need(r["cGridColumnCount"] == 2, "1366px should place C chart and wrong list side by side")
        need(r["mapsColumnCount"] == 2, "1366px should place heatmap and grid side by side")
    else:
        need(r["middleColumnCount"] == 1 and r["bBelowA"], f"{w}px should stack B below A")
        need(r["cGridColumnCount"] == 1, f"{w}px should stack C grid")
        need(r["mapsColumnCount"] == 1, f"{w}px should stack the two maps")
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true",
                        help="Write report and print summary without failing assertions (baseline runs).")
    parser.add_argument("--screenshots", action="store_true",
                        help="Save full-page PNG screenshots at 1366, 768, 375 into screenshots_local/.")
    parser.add_argument("--out", default="layout_verification_summary.json")
    args = parser.parse_args()

    raw = run_edge("http://localhost:8000/verify_layout.html", 60000, window_size=(1440, 1100))
    m = re.search(r'<pre id="report">(.*?)</pre>', raw, re.S)
    if not m:
        raise SystemExit("No <pre id=report> in Edge dump of verify_layout.html")
    data = json.loads(html.unescape(m.group(1)))
    if not data.get("ok"):
        raise SystemExit(f"verify_layout.html reported error: {data}")

    all_errors = {}
    for r in data["results"]:
        errs = check_width(r)
        if errs:
            all_errors[str(r["requestedWidth"])] = errs

    inter = data["interactions"]
    if not all(inter.values()):
        all_errors["interactions"] = [f"interaction failure: {inter}"]

    with open("results.json", encoding="utf-8") as f:
        R = json.load(f)
    assert R["meta"]["fake"] is False
    n_q = R["summary"]["n_questions"]

    praw = run_edge("http://localhost:8000/", 20000, window_size=(1366, 1100))
    assert not re.search(r"FAKE DATA|fake-banner", praw, re.I), "FAKE banner found in real Edge page"
    assert praw.count('class="q-tile') == n_q, f"Expected {n_q} question tiles in Edge DOM"
    expected_vals = [R["methods"][mname][k] for mname in ("A", "B", "C") for k in ("auroc", "precision", "recall")]
    for v in expected_vals:
        assert str(v) in praw, f"Real metric {v} from results.json missing from rendered Edge DOM"
    msub = re.search(r'id="subtitle"[^>]*>(.*?)</p>', praw, re.S)
    assert msub and f"{n_q} questions" in html.unescape(msub.group(1)), "Subtitle not populated in Edge"

    screenshot_files = []
    if args.screenshots:
        os.makedirs("screenshots_local", exist_ok=True)
        for r in data["results"]:
            w = r["requestedWidth"]
            height = min(16000, r["pageScrollHeight"] + 40)
            out_png = os.path.join("screenshots_local", f"page_{w}px.png")
            run_edge(f"http://localhost:8000/?shot={w}", budget_ms=20000, window_size=(w, height), screenshot_path=out_png)
            screenshot_files.append({"path": os.path.abspath(out_png), "width": w,
                                     "window_height": height, "bytes": os.path.getsize(out_png)})

    summary = {
        "widths_checked": [r["requestedWidth"] for r in data["results"]],
        "all_passed": not all_errors,
        "errors": all_errors,
        "interactions": inter,
        "screenshots": screenshot_files,
        "per_width": data["results"],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("REAL-BROWSER EDGE SUMMARY (report written to " + args.out + "):")
    for r in data["results"]:
        w = r["requestedWidth"]
        print(f"  - width {w}px (page scrollWidth={r['scrollWidth']} <= clientWidth={r['clientWidth']}): "
              f"htmlTextOverlaps={r['htmlTextOverlapCount']}, "
              f"B-chart overlaps over 90 Qs (text/text, text/bar, out-of-bounds)="
              f"{r['bChartAll90']['maxTextOverlaps']}/{r['bChartAll90']['maxTextBarOverlaps']}/{r['bChartAll90']['maxOutOfBounds']}, "
              f"B label minFont={r['bChartAll90']['minFont']}px scaleDev={r['bChartAll90']['maxScaleDeviation']}, "
              f"C chart overlaps={r['cChart']['textOverlaps']}, "
              f"tileTextClipped={r['tileTextClipped']}, heatHeaderClipped={r['heatmapHeaderClipped']}")
        print(f"      min HTML font={r['minHtmlFont']}px, nonSerifHeadings={r['nonSerifHeading']}, "
              f"nonSansHtml={r['nonSansHtml']}, fontsLoaded={r['fontsLoaded']}, "
              f"cols (middle/C/maps/grid)={r['middleColumnCount']}/{r['cGridColumnCount']}/"
              f"{r['mapsColumnCount']}/{r['questionGridColumnCount']}")
        if str(w) in all_errors:
            print(f"      ISSUES: {all_errors[str(w)]}")
    print(f"  - Interactions: {inter}")
    if screenshot_files:
        for sf in screenshot_files:
            print(f"  - Screenshot saved: {sf['path']} ({sf['width']}x{sf['window_height']}, {sf['bytes']} bytes)")

    if all_errors and not args.report_only:
        raise SystemExit("LAYOUT/FONT CHECKS FAILED (see errors above and JSON report).")
    print("ALL CHECKS PASSED." if not all_errors else "REPORT-ONLY RUN FINISHED (issues recorded above).")


if __name__ == "__main__":
    sys.exit(main())
