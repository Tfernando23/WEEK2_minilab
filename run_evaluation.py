"""Runs every test group and writes the ACTUAL outcome to evaluation.csv (nothing prefilled)."""
import csv, io, unittest
import test_chat_backend as t

GROUPS = [
 ("T01", t.T01_Validation, "Unknown provider and blank or oversized prompts are rejected."),
 ("T02", t.T02_Conversations, "Two separate histories remain isolated and capped at five turns."),
 ("T03", t.T03_Failures, "A simulated provider failure is visible, and all credentials remain outside source."),
 ("T04", t.T04_Config, "Missing credentials produce a clear local error before any network call."),
 ("T05", t.T05_Streaming, "Three chunks combine; an interrupted stream keeps the partial text."),
 ("T06", t.T06_Tools, "Only the valid tool call is dispatched."),
 ("T07", t.T07_Errors, "401, 429 and 503 map to different actions."),
 ("T08", t.T08_UsageAndReport, "Usage estimate is correct; report holds no prompt or key."),
]
rows = []
for tid, cls, expected in GROUPS:
    res = unittest.TextTestRunner(stream=io.StringIO()).run(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    bad = len(res.failures) + len(res.errors)
    actual = f"{'PASS' if not bad else 'FAIL'}: {res.testsRun} checks run, {bad} failed"
    if bad: actual += " (" + "; ".join(str(x[0]) for x in res.failures + res.errors) + ")"
    rows.append([tid, expected, actual]); print(tid, actual)
with open("evaluation.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Test", "Expected behavior", "Actual behavior"]); w.writerows(rows)
