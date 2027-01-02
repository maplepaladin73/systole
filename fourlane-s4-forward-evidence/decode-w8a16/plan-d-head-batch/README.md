# Plan D: batched 16-row prefill64 head (`BLOOD_HEAD_BATCH`)

`forward_prefill64`'s `head_all` arm is the W=16 verify head path (the W=8 verify head
already uses the batched on-card argmax path from D1a). It previously capped each row
separately: per row, copy the 202,112 logits to `r.o`, run `res_softcap`, and download the
row. `BLOOD_HEAD_BATCH=on` (default off) runs one `res_softcap` over `rows * VOCAB_ROWS`
and one download of the whole matrix. The softcap is elementwise and the kernel body is
unchanged, so the logits are bit-identical.

Evidence: `zz_s63_head_batch.blood`, GPU window 2027-01-01 22:06 EST, clean output in
`20270101.log`.

- Parity: **0 bit mismatches** over 3,233,792 logits (16 rows x 202,112), off vs on.
- Rate, same 16 tokens at pos 0, median of 3 after warm: **29.182 ms -> 28.921 ms**
  (1.009x, 0.26 ms saved per 16-row chunk).
- Production call sites: the three `forward_prefill64` verify arms (`batch_step_duty`,
  `batch_step_duty8`, `batch_step_duty16`) pass `head_batch_on()`; the W=8 verify path is
  untouched because it does not go through `forward_prefill64`.

Reproduce (GPU window, `BLOOD_PACK` pointing at the Muse Glimmer 1.5 30B NVFP4 pack):

```
BLOOD_PACK=<pack> blood test zz_s63_head_batch.blood --release --show-output -k "s63 head batch"
```

The win is small because the head is a small share of a 16-row 52-layer chunk and the
download is the floor; the gain is the 15 fewer copies, caps and synchronous downloads.
This completes the 16-row softcap batching item in the Plan D row; it does not change the
default W=8 serving path. No borrowed technique beyond the existing `res_softcap` and
`download_at` calls in the repo.
