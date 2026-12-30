# 2026-12-30 — NemoChonk HIGH defaults and 2048-token verification

## Shape

FURY: AMD Radeon RX 7900 XTX 24 GB, Ryzen 7 9800X3D, 64 GB RAM, Arch + ROCm 10.2.
The model is Mistral-5-Nano-95B-A7B-Unbound MXFP4_MOE with its MTP draft head and BF16
picture reader. Pyroclast 0.7.1 was rebuilt from source and restarted with
`pyroclast start nano`.

This page records the persistent HIGH-default fix and the benchmark evidence collected
after restarting. No swap or zram was created.

## Persistent fixes

- `src/prompt.rs`: NemoChonk/Tekken server requests now fall back to
  `reasoning_effort=high` instead of `low` when the request omits an effort.
- `src/main.rs`: the CLI chat path now also defaults NemoChonk to HIGH.
- `cargo build --release` completed successfully. The build emitted only the two existing
  dead-code warnings in `store.rs` and `ui/hub.rs`.

The companion benchmark-harness change is in `cwtopel/homelab`:
`local-ai-optimization/benchmarks/benchmark.py` now defaults to 2048 tokens and wraps
quality requests in a proxy that enforces `max(2048, requested_cap)`.

## Default-effort verification

A request with no `reasoning_effort` was compared with explicit LOW and HIGH requests
using the same prompt, seed, temperature, and thinking cap:

| Request | Reasoning chars | Completion tokens |
|---|---:|---:|
| No effort (engine default) | 570 | 194 |
| Explicit LOW | 347 | 115 |
| Explicit HIGH | 570 | 194 |

The default exactly matched HIGH and differed from LOW. After restart, a default
`benchmark.py` quality run recorded `max_tokens: 2048` and scored **20/20**.

## Quality-suite progression

1. Initial harness run with the engine's former LOW default: **19/20**. The only failure
   was lipogram; the answer contained the letter “e” in “cloudless”.
2. Explicit HIGH with the old per-case caps: **19/20**. Lipogram consumed all 1024 tokens
   in reasoning and returned an empty answer.
3. HIGH with 2048 applied to every quality request: **20/20**. Lipogram passed in 398
   completion tokens with: “A vast main rolls in calm, dark surf.”
4. Post-restart default verification: **20/20**, with the engine defaulting to HIGH and
   the harness default recording 2048 tokens.

Raw JSON is canonical in `cwtopel/homelab` under
`local-ai-optimization/benchmarks/raw-results/`:

- `20261230-072201-nemo-unbound-mxfp4-quality-20261230-072138.json`
- `20261230-072742-nemo-unbound-mxfp4-quality-high-20261230-072703.json`
- `20261230-072938-nemo-unbound-mxfp4-quality-high-2048-20261230-072900.json`
- `20261230-073640-verify-nemo-defaults-20261230-073605.json`

## Quick speed check and comparison caveat

A one-repeat speed run at 2048 tokens produced a **197.52 tok/s generation median** and
**0.162 s TTFT median** (prose 197.52, code 178.23, JSON 217.56 tok/s). The previous
NemoChonk speed run used 400 tokens, three repeats, and LOW default thinking: 172.15
tok/s and 0.141 s TTFT. Generation was 14.7% higher numerically, but TTFT was 14.9%
slower; the protocols and thinking defaults were different, so this is not a controlled
A/B comparison.

Raw JSON: `20261230-073755-quick-nemo-speed-20261230-073729.json` in the homelab
`benchmarks/raw-results/` directory.

## Pyroclast bench: why one quick round looked slow

A one-round 4K bench produced **4,135 read tok/s** and **194.5 write tok/s**. It was not
comparable to the earlier nine-round 8K median of 224.7 write / 5,268 read tok/s.
`pyroclast bench` generates directly from source text and does not use the chat prompt
builder, so the HIGH-default change is not responsible for this difference.

A comparable 8K, three-round run produced:

| Round | Write tok/s | Read tok/s |
|---|---:|---:|
| 1 | 279.2 | 5,051 |
| 2 | 164.6 | 5,255 |
| 3 | 229.7 | 5,302 |
| **Median** | **229.7** | **5,255** |

This matches the earlier 224.7 / 5,268 median within normal variation. Round 1 is
normally fastest, round 2 slowest, and round 3 intermediate because speculative-draft
acceptance cycles with round position. A single round is not a representative median.

Evidence logs in this directory:

- `quick-4k-round1.log`
- `comparable-8k-rounds1-3.log`

## Reproduce

```bash
pyroclast stop
# Poll until VRAM used is below 2 GiB. Parse the final numeric field of the
# "VRAM Total Used Memory (B)" rocm-smi line, not the field label.
cd ~/projects/Pyroclast
PYROCLAST_ROCM=/opt/rocm ./target/release/pyroclast bench \
  --model ../models/Mistral-5-Nano-95B-A7B-Unbound-GGUF/MXFP4_MOE/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf \
  --draft ../models/Mistral-5-Nano-95B-A7B-Unbound-GGUF/MTP/mtp-Mistral-5-Nano-95B-A7B-Unbound-MXFP4.gguf \
  --eyes ../models/Mistral-5-Nano-95B-A7B-Unbound-GGUF/mmproj-BF16.gguf \
  --kv int8 --reserve 4 --guess 3 --pp 8000 --tg 256 --rounds 3
pyroclast start nano
```

Use multiple rounds and a median for representative speculative-decoding numbers. The
nano server and UI were running again after verification; swap and zram remained absent.
