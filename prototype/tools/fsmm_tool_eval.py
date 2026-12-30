#!/usr/bin/env python3
"""FSMM served check (WORKPLAN 2026-12-30 item 4.3): N tool-call chat completions against a served
systole endpoint, concurrency C, temperature 0. Asserts every completion that produced a tool call
has an `arguments` string that parses as JSON (python json), and reports how many completions did so.

Usage: fsmm_tool_eval.py URL MODEL OUT.jsonl [N] [CONCURRENCY] [MAX_TOKENS]
   e.g. fsmm_tool_eval.py http://127.0.0.1:8011 glimmer  /tmp/fsmm_on.jsonl 32 4 96
The URL is the server base; a trailing /v1 is stripped (like bench_prefix_pool.py), so both
http://127.0.0.1:8011 and http://127.0.0.1:8011/v1 work -- requests go to BASE + /v1/chat/completions.
"""
import concurrent.futures as cf, json, sys, time, urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get current weather for a city. Pass the options as an object parameter.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "payload": {"type": "object", "properties": {
                "units": {"type": "string"}, "lang": {"type": "string"}, "alerts": {"type": "boolean"}}}},
        "required": ["city", "payload"]}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Search. Pass the query as an object parameter.",
        "parameters": {"type": "object", "properties": {
            "payload": {"type": "object", "properties": {
                "q": {"type": "string"}, "limit": {"type": "integer"},
                "filters": {"type": "object", "properties": {"kind": {"type": "string"}}}}}},
        "required": ["payload"]}}},
    {"type": "function", "function": {
        "name": "schedule",
        "description": "Schedule an event. Pass the event as an object parameter.",
        "parameters": {"type": "object", "properties": {
            "payload": {"type": "object", "properties": {
                "title": {"type": "string"}, "at": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}}}}},
        "required": ["payload"]}}},
]

ASKS = [
    "Call get_weather for Paris with options {\"units\": \"c\", \"lang\": \"en\"}.",
    "Call get_weather for Tokyo with options {\"units\": \"f\", \"alerts\": true}.",
    "Call search with query {\"q\": \"blood engine\", \"limit\": 5}.",
    "Call search with query {\"q\": \"fsm json masking\", \"limit\": 3, \"filters\": {\"kind\": \"doc\"}}.",
    "Call schedule with event {\"title\": \"sync\", \"at\": \"09:00\", \"tags\": [\"a\", \"b\"]}.",
    "Call schedule with event {\"title\": \"review\", \"at\": \"14:30\"}.",
    "Call get_weather for Berlin with options {\"units\": \"c\", \"lang\": \"de\", \"alerts\": false}.",
    "Call search with query {\"q\": \"structured output\", \"limit\": 10}.",
]


def call(url, model, ask, tool, max_tokens):
    body = {"model": model,
            "messages": [{"role": "user", "content": ask}],
            "tools": [tool],
            "max_tokens": max_tokens, "temperature": 0.0}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            j = json.loads(r.read())
    except Exception as e:
        return {"error": repr(e), "wall": round(time.time() - t0, 2)}
    ch = j["choices"][0]["message"]
    tcs = ch.get("tool_calls") or []
    out = {"content": ch.get("content", ""), "tool_calls": tcs,
           "usage": j.get("usage"), "timings": j.get("timings"), "wall": round(time.time() - t0, 2)}
    args = []
    for tc in tcs:
        a = (tc.get("function") or {}).get("arguments", "")
        try:
            json.loads(a)
            args.append(True)
        except Exception:
            args.append(False)
    out["args_parse"] = args
    return out


def norm_base(b):
    b = b.rstrip("/")
    if b.endswith("/v1"):
        b = b[:-3]
    return b


def main():
    url, model, out = norm_base(sys.argv[1]), sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    conc = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    max_tokens = int(sys.argv[6]) if len(sys.argv) > 6 else 96
    rows = []
    with cf.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(call, url, model, ASKS[i % len(ASKS)], TOOLS[i % len(TOOLS)], max_tokens)
                for i in range(n)]
        for f in cf.as_completed(futs):
            rows.append(f.result())
    calls = sum(len(r.get("tool_calls") or []) for r in rows if "error" not in r)
    parsed = sum(sum(r.get("args_parse") or [False]) for r in rows)
    failed = [r for r in rows if "error" not in r and r.get("tool_calls") and not all(r["args_parse"])]
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print("FSMM_EVAL n=%d completions_with_calls=%d tool_calls=%d args_parse=%d/%d errors=%d"
          % (n, sum(1 for r in rows if r.get("tool_calls")), calls, parsed, calls,
             sum(1 for r in rows if "error" in r)))
    print("PASS" if calls > 0 and parsed == calls and not failed and not any("error" in r for r in rows)
          else "FAIL")
    return 0 if (calls > 0 and parsed == calls) else 1


if __name__ == "__main__":
    sys.exit(main())
