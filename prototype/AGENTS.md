This is a Blood package (`package.blood` + `.blood` files).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).
Production code must never live in a file named `*_spec.blood`, `*_tests.blood` or `tests.blood`:
Blood treats those names as test batches, so `blood build` SKIPS them while `blood check` and
`blood test` still see them -- a wrong name only shows up as `[load] rejected unbound_name` in the
build. Speculative decoding lives in `glimmer_draft.blood` (renamed from `glimmer_spec.blood`).
Run `blood build blood_inference.main --release` before trusting a server start: the gates alone do
not prove the binary builds.


This repository is PUBLIC. Never write a username, machine/host name, IP address, home directory
or local model-pack path into code, docs, evidence logs, commit messages, PR bodies or PR comments.
Say "the serving host", "the 5090", "~" instead.
