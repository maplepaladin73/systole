# RUNBOOK — production swap: `basalt-muse` → `systole-muse` on the serving host (:8011)

Pre-coded on branch **`vibe/prod-unit`** (merged as PR #83; off `origin/main` 622d017) in the dedicated
worktree **`$HOME/prodwt2`** (the deployment worktree; the unit runs it at the reviewed commit).
Deliverables in this directory:

- `systole-muse.service` — systemd **user** unit, mirrors `~/.config/systemd/user/basalt-muse.service`
- `env.production` — environment file sourced by the unit (`EnvironmentFile=`)
- `RUNBOOK.md` — this file

Target state: systole four-lane serve4 (`blood run blood_inference.main --release`,
WorkingDirectory `$HOME/prodwt2/prototype`) serving
`Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt` on **:8011** (serve4 binds `0.0.0.0:8011`;
reach it locally at `http://127.0.0.1:8011`, or at the host's LAN address), replacing
basalt-muse on the same port. Flag set = the production-pass script `window_s43.sh`
(run on main@622d017, 2026-12-30).

> Nothing in this runbook was executed while writing it. No running service was touched,
> no systemd unit was stopped/started, no process was killed, no `blood test`/`blood run`
> was run by the author. The only command run against the repo was the CPU-only
> `blood check` in `$HOME/prodwt2/prototype` → `ok: check`.

## 0. Pre-flight (read-only — safe at any time)

```sh
# the ComfyUI co-tenant must be alive; NEVER kill it
ps -eo pid,rss,comm,args | grep -i comfy | grep -v grep

# card + current holders (informational)
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

# deployed code is the expected commit, worktree clean, worktree registered
git -C $HOME/prodwt2 log --oneline -1          # expect the deployed commit
git -C $HOME/prodwt2 status --short            # expect empty
git -C $HOME/systole worktree list | grep prodwt2

# what currently owns :8011 (basalt answers its own JSON, e.g. contains "loaded")
curl -s -m 3 http://127.0.0.1:8011/health; echo

# CPU-only build check of the exact code the unit will run
export PATH=$HOME/.blood/bin:$PATH LIBRARY_PATH=/tmp:
cd $HOME/prodwt2/prototype
blood check                                          # expect: ok: check
```

## 1. Stop basalt-muse, free the card

```sh
systemctl --user stop basalt-muse
for i in $(seq 1 20); do
  F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  echo "free=${F}MiB"; [ "$F" -ge 19500 ] && break; sleep 5
done
```

The 19500 MiB gate is window_s43's: the pack upload alone needs ~19.3 GB. If free never
reaches 19500, something else holds the card — find it with
`nvidia-smi --query-compute-apps=pid,used_memory --format=csv` (do **not** kill the ComfyUI co-tenant)
and roll back per §5.

## 2. Verify gates (GPU window — exactly window_s43.sh's gate section)

```sh
cd $HOME/prodwt2/prototype
export PATH=$HOME/.blood/bin:$PATH LIBRARY_PATH=/tmp:
PACK=$HOME/basalt/models/Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt

blood check 2>&1 | head -1
blood build --release 2>&1 | tail -1

# s36 default gate on main
env BLOOD_PACK=$PACK timeout 1500 blood test zz_s36_combined.blood --release --show-output -k "s36" 2>&1 \
  | grep -aE "listed=|fail cases" | tail -3
# s9 spec gates
env BLOOD_PACK=$PACK timeout 2400 blood test zz_s9_spec.blood zz_s9b_deep.blood zz_s9c_sample.blood zz_s9d_temp.blood --release --timeout 300 2>&1 \
  | grep -aE "listed=|fail cases" | tail -2
```

Pass = every gate ends `failed=0` / `fail cases 0` (s43 logs printed
`ok listed=0 picked=8 executed=8 passed=8 failed=0 skipped=0 refused=0`). **Any gate
failure → roll back per §5; do not install the unit.**

## 3. Install and start systole-muse

```sh
install -m 644 $HOME/prodwt2/deploy/systole-muse.service ~/.config/systemd/user/systole-muse.service
systemctl --user daemon-reload
systemctl --user enable --now systole-muse.service
systemctl --user status systole-muse.service --no-pager | head -8
```

The unit sets `PATH` and `BLOOD_PACK` in its `[Service]` section with systemd's `%h` home
specifier, sources **`$HOME/prodwt2/deploy/env.production`** (`EnvironmentFile=`) for the rest,
and runs `ExecStart=%h/.blood/bin/blood run blood_inference.main --release` (`blood run` = build
+ run) with `WorkingDirectory=%h/prodwt2/prototype`, `Restart=on-failure`, `RestartSec=10`.
First start compiles, then loads the pack (~90 s for the 19 GB) before the port binds.
Keep `$HOME/prodwt2` checked out at the deployed commit — do not prune the worktree
while the unit is installed.

## 4. Health check + smoke chat completion with a tool call

```sh
for i in $(seq 1 36); do sleep 5; curl -s -m 3 http://127.0.0.1:8011/health | grep -q lanes_free && break; done
curl -s -m 3 http://127.0.0.1:8011/health; echo
```

Expect (model loaded — the port only binds after the pack upload; tokenizer loaded so text prompts work):

```json
{"ok":true,"engine":"blood","model":"Muse-Glimmer-1.5-30B-Unbound","tokenizer":"loaded","lanes_busy":0,"lanes_free":4,"last_step_ms":...}
```

`lanes_free: 4` is the four-lane readiness signal. Also:
`curl -s -m 3 http://127.0.0.1:8011/v1/models` → `{"object":"list","data":[{"id":"Muse-Glimmer-1.5-30B-Unbound","object":"model"}]}`
(the id is the pack's `meta.name`).

Smoke chat completion **with a tool call**:

```sh
curl -s -m 300 http://127.0.0.1:8011/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "Muse-Glimmer-1.5-30B-Unbound", "max_tokens": 256, "temperature": 0, "seed": 1,
    "messages": [{"role": "user", "content": "What is the weather in Paris right now? You must call the get_weather tool with city=\"Paris\" and then answer from its result."}],
    "tools": [{"type": "function", "function": {"name": "get_weather",
               "description": "Current weather for a city",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
  }' | python3 -m json.tool
```

Success = HTTP 200 with `choices[0].message.tool_calls` non-empty
(`function.name == "get_weather"`, JSON `arguments`) and `finish_reason == "tool_calls"`
— the chat route renders the Harmony-style framing and parses the model's `to=<tool>`
address into `tool_calls` (`prototype/glimmer_chat.blood`). A well-formed 200 with
`choices[0].message` still proves the route if the model answers in text instead; retry
once with a more explicit "you must call the tool" instruction before calling it a failure.

Afterwards confirm the lane was released and record GPU use:

```sh
curl -s -m 3 http://127.0.0.1:8011/health; echo        # lanes_busy back to 0
nvidia-smi --query-gpu=memory.used --format=csv,noheader     # expect ~25-26 GB with comfy
ps -eo pid,args | grep -i comfy | grep -v grep >/dev/null && echo comfy-alive
```

**Leave systole-muse serving. Do not restart basalt-muse.**

## 5. Rollback (any failure in §1-§4)

```sh
systemctl --user stop systole-muse.service
for i in $(seq 1 12); do sleep 4
  F=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  [ "$F" -ge 19500 ] && break
done
systemctl --user start basalt-muse
for i in $(seq 1 20); do sleep 8
  curl -s -m 3 http://127.0.0.1:8011/health 2>/dev/null | grep -q loaded && break
done
curl -s -m 5 http://127.0.0.1:8011/health | head -c 80; echo
ps -eo pid,args | grep -i comfy | grep -v grep >/dev/null && echo comfy-alive
```

basalt-muse is back when `:8011/health` again answers with basalt's JSON containing
`loaded`. If rolling back permanently: `systemctl --user disable systole-muse.service`;
otherwise leave it enabled for the next window.

## 6. GPU co-residency rules (hard rules)

- **the ComfyUI co-tenant must never be killed** — not by hand, not by a script. The only
  sanctioned stops/starts in this runbook are `systemctl --user stop|start basalt-muse` and
  `systemctl --user stop|restart systole-muse`.
- Card: RTX 5090, 32.6 GB. systole-muse at `BLOOD_SERVE4_CTX=262144` is resident at
  **pack ~19.3 GB + KV pair ~5.4 GB (262144 × 4 lanes = 5.35 GB, docs/serve8-design.md)
  + ~0.7 GB scratch ≈ 25.4 GB**; comfy co-resident **~1.3 GB** → ~26.7 GB total, ~5.9 GB
  headroom. (Measured at writing: comfy 824 MiB GPU / 4.7 GB RSS.)
- **If comfy grows past ~11 GB** (check
  `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`), the card cannot hold both:
  edit `$HOME/prodwt2/deploy/env.production` → `BLOOD_SERVE4_CTX=131072`
  (KV pair halves to ~2.7 GB → systole ~22.7 GB) and `systemctl --user restart systole-muse`.
  Do not lower ctx below what clients need: prompt + `max_tokens` must fit ctx, the server
  400s naming the number when it does not.
- Gate before every start (§1): after stopping basalt-muse, free must be ≥ 19500 MiB.

## 7. Reference — what the unit runs

| item | value |
|---|---|
| branch / base | deployment worktree tracks `origin/main` (`9626d0f` at writing) |
| worktree (unit WorkingDirectory) | `$HOME/prodwt2/prototype` (`%h/prodwt2/prototype` in the unit) |
| unit | `deploy/systole-muse.service` → `~/.config/systemd/user/systole-muse.service` |
| env file (EnvironmentFile=) | `$HOME/prodwt2/deploy/env.production` (`%h/...` in the unit) |
| ExecStart | `%h/.blood/bin/blood run blood_inference.main --release` |
| port | 8011 on 0.0.0.0 → `http://127.0.0.1:8011` (or the host's LAN address) |
| pack | `%h/basalt/models/Muse-Glimmer-1.5-30B-Unbound-NVFP4.basalt`, set by `Environment=BLOOD_PACK` (~19.3 GB) |
| lanes / ctx | 4 lanes (`BLOOD_SERVE4_PORT`), ctx 262144 (`BLOOD_SERVE4_CTX`) |
| env | `BLOOD_GLIMMER_DEVICE=1`, `BLOOD_PREFILL_FUSE=on`, `BLOOD_EMBD_BATCH=on`, `BLOOD_HEAD_LAST=on`, `BLOOD_SKIP_IDLE_STEP=on`, `BLOOD_EMBD_GPU=1`, `BLOOD_ROPE_ASYNC=1`, `BLOOD_SPEC_K=16`, `BLOOD_SPEC_W=16`, `BLOOD_SPEC_ALWAYS=1`, `BLOOD_SPEC_FEED=1`, `PATH` incl. `$HOME/.blood/bin`, `LIBRARY_PATH=/tmp:` |
| restart | `Restart=on-failure`, `RestartSec=10`, `TimeoutStopSec=60` |

Endpoints (docs/OPERATING.md): `GET /health` (`ok`, `engine`, `loop`, `tokenizer`,
`lanes_busy`, `lanes_free`, `last_step_ms`), `GET /v1/models`, `POST /v1/completions`,
`POST /v1/chat/completions` (messages + optional `tools`; reply carries `tool_calls` when
the model addresses a tool). Known limits: 4 lanes (5th concurrent → 503), prompt +
`max_tokens` ≤ ctx (else 400 naming the number), body ≤ 16 MB (else 413), no `n>1`/`logprobs`/`echo`, one request per connection.
