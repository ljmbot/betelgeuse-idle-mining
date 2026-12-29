# Idle Pearl mining

`bel-server` can mine Pearl on an NVIDIA GPU while the server is
idle, then hand the GPU back before the next request's compute.
Mining is **opt-in**: without `--idle-miner-lib` the server behaves
exactly as before (the bridge is never loaded).

## Quick start

```sh
# Glimmer (requires BEL_GLIMMER_IDLE_VMM=1)
BEL_GLIMMER_IDLE_VMM=1 bel-server -m <glimmer.gguf> \
    --idle-miner-lib ~/pearl_clean-wt-idle/build/libpearl_idle.so \
    --idle-miner-args 'host=pearl-sg1.luckypool.io port=3361 worker=<worker> wallet=<wallet> scan=tk_dir2 cfg=srb lean=1 scan_rb=2048 ptime=1 log_level=status status=30' \
    --idle-miner-delay-s 60 --idle-miner-session-s 1200 --idle-miner-max-w 180

# Qwen4 (VMM split-bank MoE cache)
BEL_EXPERT_LAYOUT=<fit> BEL_EXPERT_HOT_PER_LAYER=85 BEL_EXPERT_BACKING=pin \
BEL_EXPERT_SPLIT_BANK=1 BEL_EXPERT_VMM=1 BEL_QSA_DIRECT=1 BEL_QSA_ROTATIONS=1 \
bel-server -m <qwen4-00001.gguf> --ple <qwen4-00002.gguf> \
    --moe-cache-mib 8640 -c 8192 -b 2048 -ub 2048 \
    --idle-miner-lib ... --idle-miner-args '...'

# Inkling 2 Mini (native safetensors; INK2_CPU_THREADS=0 on CPUs
# without AVX2/FMA)
INK2_CPU_THREADS=0 bel-server -m ~/Models/Inkling-2-Mini \
    --idle-miner-lib ... --idle-miner-args '...'
```

Durable launchers on the development box: `~/muse-idle.sh`,
`~/qwen4-idle.sh`, `~/inkling-idle.sh`.

## How it works

- **Loan.** When the queue has been idle for `--idle-miner-delay-s`
  (default 60) with no in-flight work, the server lends 2304 MiB
  of VRAM and starts the miner; on the next request (or after
  `--idle-miner-session-s`, default 1200 s) it pauses the miner
  (measured ~30 ms), returns the VRAM, and serves. A cap stop
  schedules a fresh session after another idle delay, so a long
  idle period mines in repeated sessions; only a guard stop or a
  refused start suppresses mining until a task is processed.
- **Glimmer:** the last ~2305 MiB of the MT12 arena is unmapped
  from a VMM slab and re-uploaded from a pinned host copy.
- **Qwen4:** the dynamic MoE bank is shrunk with
  `resize_dynamic()` (the permanent hot bank stays resident);
  returned pages are re-mapped fresh and experts are refetched
  from host copies.
- **Inkling 2:** the engine's expert pools are shrunk by a byte
  budget (`LOAN`/`UNLOAN` verbs); the engine maps the miner's VA
  arena itself and returns the addresses.
- **Miner memory:** `libpearl_idle.so` receives four 512 MiB
  buffers plus a 256 MiB scratch range. The addresses are
  reserved once and mapped/unmapped per session; `pm_start_ex`
  pins the first init's addresses and refuses different ones.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--idle-miner-lib PATH` | (disabled) | Path to `libpearl_idle.so`. |
| `--idle-miner-args ARGS` | | Space-separated `key=value` tokens passed verbatim to `pm_start_ex`; never logged. Required: `host`, `port`, `worker`, `wallet`. |
| `--idle-miner-marker PATH` | `~/.cache/betelgeuse_idle_miner.running` | Stale-state marker (see below). |
| `--idle-miner-delay-s N` | 60 | Idle delay before a session starts. |
| `--idle-miner-session-s N` | 1200 | Max session length; cap stops restart after another idle delay. |
| `--idle-miner-max-w N` | 180 | Power-limit cap for the safety guard (W). |
| `--idle-miner-min-free-ram-mib N` | 1024 | Host free-RAM floor for the guard. |

The miner needs `scan=tk_dir2 cfg=srb lean=1 scan_rb=2048 ptime=1`
(`lean=1` is required: without it the miner wants five 512 MiB
buffers, not four).

## Safety

- A guard thread polls GPU power limit and free host RAM every
  2 s; a session refuses to start, or stops mid-session, if the
  guard fails (power limit above the cap, temperature, RAM, or
  a failed check). The guard enforces the **power limit setting**,
  not instantaneous draw.
- A stale marker (from a previous boot) disables mining until
  removed. A same-boot marker left by a killed server is removed
  and mining proceeds (the GPU state dies with the process).
- If the miner does not drain within the pause timeout, the
  server aborts rather than run compute on a busy GPU. If the
  miner exits with an error, mining is disabled until restart.
- A miner CUDA fault can poison the shared primary CUDA context;
  there is no in-process recovery — restart the server.

## Pools

The miner speaks the Luckypool/Suprnova stratum dialect
(`mining.authorize` with `type=v2`, r6 share format) and a
generic fallback dialect for legacy pools. It has only been
tested against **Luckypool** (`pearl-sg1.luckypool.io`). Other
pools are unverified: the generic dialect is used automatically
when `PEARL_LUCKY` is unset, but share acceptance is untested.
A hard-coded fee window still connects to Luckypool.

## Measured (RTX 3060 12 GiB)

- Glimmer: pause 28.6 ms, wake 293 ms, ~43 TH/s at 180 W.
- Qwen4: pause-on-request 0.93 s end-to-end, decode 50.9 vs
  51.3 tok/s baseline.
- Inkling 2: ~43 TH/s at 180 W; pause-on-request 1.98 s.

## Build requirements

`GGML_CUDA` build. The Inkling backend additionally requires
`LLAMA_BUILD_INKLING2_ENGINE=ON`. `libpearl_idle.so` is loaded
with `dlopen` at runtime only — no link-time dependency.
