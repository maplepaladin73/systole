#!/usr/bin/env python3
"""decode_probe.py -- D0 decode/verify breakdown probe (docs/DECODE-BREAKDOWN.md).

Drives one request at a time against a serve4 server started with
`BLOOD_PREFILL_TIMING=on BLOOD_HOST_TIMING=1` (otherwise prod flags), and prints the
server-log lines each request emits while it runs and at its retirement:
  - `lane N spec: verifies=... accepted=... acceptance=...`     (spec lane counters)
  - `lane N prefill-timing: ...`                                 (GPU phase totals)
  - `lane N host-timing: ...` / `host chunk ... w=16: ...`      (host stage walls)
  - `schedule: duty ... a chunk costs ...`                      (scheduler estimate)
Because the server log is shared, the probe records the log size before each request and
only prints the new lines after the response returns (timing lines are written at retirement).

Usage:
  python3 prototype/tools/decode_probe.py --base http://127.0.0.1:8011/v1 --log /tmp/dev.log
  python3 prototype/tools/decode_probe.py --base ... --log ... --cases spec_458,spec_16k
The default case list is the D0 set: eager_1k, spec_458, spec_2158, spec_16k, eager_16k,
spec_natural_1k, spec_natural_2158. Read-only apart from HTTP requests to the given base.

--log is optional; without it only the response fields are printed. Point it at the dev
server's stdout log file (the one BLOOD_PREFILL_TIMING=on BLOOD_HOST_TIMING=1 writes to).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

KEEP = ("lane ", "spec:", "prefill-timing", "host-timing", "host chunk", "schedule:", "prefix pool",
        "chunk costs", "verify")

# name: (prompt_tokens, gen, spec, natural)
CASES = [
    ("eager_1k", 1024, 64, False, False),
    ("spec_458", 458, 64, True, False),
    ("spec_2158", 2158, 64, True, False),
    ("spec_16k", 16384, 32, True, False),
    ("eager_16k", 16384, 16, False, False),
    ("spec_natural_1k", 1024, 64, True, True),
    ("spec_natural_2158", 2158, 32, True, True),
]

FILLER = "The quick brown fox jumps over the lazy dog. "
PARA = ("The history of computing is a long story of small inventions that compounded. "
        "Each generation of machines made the next one cheaper and easier to program. ")


def make_text(prompt_tokens, natural):
    src = PARA if natural else FILLER
    n = prompt_tokens * 4
    return (src * (n // len(src) + 2))[:n]


def log_size(path):
    return os.path.getsize(path) if path and os.path.exists(path) else 0


def run_case(base, log_path, name, prompt_tokens, gen, spec, natural):
    body = {"model": "Muse-Glimmer-1.5-30B-Unbound",
            "messages": [{"role": "user", "content": make_text(prompt_tokens, natural)},
                         {"role": "user", "content": "Reply with exactly: OK"}],
            "max_tokens": gen, "temperature": 0.0}
    if spec:
        body["spec"] = True
    off = log_size(log_path)
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.loads(r.read())
    wall = time.time() - t0
    time.sleep(0.5)
    print(f"\n=== CASE {name}: prompt~{prompt_tokens} spec={spec} natural={natural} gen={gen}", flush=True)
    print(f"    response: ms={j.get('ms', 0):.1f} tok_per_s={j.get('tok_per_s')} "
          f"usage={j.get('usage')} wall={wall:.2f}", flush=True)
    if log_path and log_size(log_path) > off:
        with open(log_path, "rb") as f:
            f.seek(off)
            new = f.read().decode("utf-8", "replace")
        for line in new.splitlines():
            if any(k in line for k in KEEP):
                print("    | " + line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="http://127.0.0.1:8011/v1",
                    help="OpenAI-compatible base URL of the dev server (default :8011/v1)")
    ap.add_argument("--log", default="", help="dev server stdout log file (optional)")
    ap.add_argument("--cases", default="",
                    help="comma-separated case names (default: the D0 set)")
    args = ap.parse_args()
    names = [c.strip() for c in args.cases.split(",") if c.strip()]
    cases = [c for c in CASES if not names or c[0] in names]
    if names:
        unknown = [n for n in names if n not in [c[0] for c in CASES]]
        if unknown:
            print(f"unknown cases: {unknown}; known: {[c[0] for c in CASES]}", file=sys.stderr)
            sys.exit(2)
    for c in cases:
        try:
            run_case(args.base, args.log, *c)
        except Exception as e:  # keep going: one failed case must not hide the rest
            print(f"\n=== CASE {c[0]} FAILED: {e!r}", flush=True)


if __name__ == "__main__":
    main()
