import json, threading, time, http.client, urllib.request

PORT = 8099
results = {}
health = []

def prompt(n, salt):
    return [200 + ((salt * 977 + i * 37) % 12000) for i in range(n)]

REQS = {
    "A": (prompt(20, 1), 6),
    "B": (prompt(200, 2), 10),
    "C": (prompt(60, 3), 4),
    "D": (prompt(12, 4), 8),
}

def ask(name):
    toks, want = REQS[name]
    body = json.dumps({"tokens": toks, "max_tokens": want, "temperature": 0.0, "seed": 1})
    t0 = time.time()
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
        c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        raw = r.read().decode()
        results[name] = (r.status, raw, round(time.time() - t0, 3))
    except Exception as e:
        results[name] = ("EXC", repr(e), round(time.time() - t0, 3))

def poll_health():
    for _ in range(40):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                health.append((round(time.time() - t0all, 1), r.read().decode()))
        except Exception as e:
            health.append(("err", repr(e)))

t0all = time.time()
threads = [threading.Thread(target=ask, args=(n,)) for n in REQS]
mon = threading.Thread(target=poll_health)
mon.start()
for t in threads:
    t.start()
    time.sleep(0.15)
for t in threads:
    t.join()
mon.join(timeout=20)

print("=== responses ===")
for n in REQS:
    st, raw, ms = results.get(n, ("none", "", 0))
    print(f"  {n}: status={st} wall={ms}s  {raw[:200]}")

print("=== health samples ===")
seen = []
for ts, h in health:
    if h not in seen:
        seen.append(h)
        print(f"  t={ts}s {h[:200]}")
