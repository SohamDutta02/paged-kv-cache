# paged-kv-cache

A vLLM PagedAttention-inspired KV cache memory manager, built from scratch in Rust: block allocator, block table, copy-on-write for beam search, a continuous-batching scheduler, and a CUDA backend. It is split across a three-crate workspace, with a CPU reference backend that serves as a numerical oracle.

**Live demo:** [paged-kv-cache.onrender.com](https://paged-kv-cache.onrender.com) — the real scheduler running on a 64-block pool, with a live block grid and event feed. If it's been idle, the first load may take a moment while the instance wakes up.

---

## The problem

Naive KV cache implementations pre-allocate a contiguous buffer sized for each sequence's *maximum* possible length. Most of that buffer sits empty for most of a sequence's life. This was the single biggest source of wasted GPU memory in early LLM serving stacks, and it's why batch sizes stayed small even on large GPUs.

PagedAttention (vLLM, 2023) borrows the fix operating systems have used for virtual memory since the 1960s: don't reserve a contiguous slab up front. Split the cache into small fixed-size physical blocks, and give each sequence a *logical* block table mapping its token positions onto whichever physical blocks it currently owns. A sequence only consumes blocks for tokens it has actually generated. Two sequences that share a prefix (a system prompt, or a beam-search fork) can point at the same physical blocks instead of duplicating them, and only pay for a copy the moment one of them diverges.

[![CI](https://github.com/SohamDutta02/paged-kv-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/SohamDutta02/paged-kv-cache/actions/workflows/ci.yml)
[![GPU check: open in Colab](https://img.shields.io/badge/GPU_check-open_in_Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/SohamDutta02/paged-kv-cache/blob/main/notebooks/gpu_check.ipynb)
[![Qwen2.5 check: open in Colab](https://img.shields.io/badge/Qwen2.5_check-open_in_Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/SohamDutta02/paged-kv-cache/blob/main/notebooks/qwen_check.ipynb)

A vLLM PagedAttention-inspired KV cache memory manager, built from scratch in Rust: block allocator, block table, copy-on-write for beam search, prefix caching, paged attention, a continuous-batching scheduler, and a CUDA backend. It runs a real model, Qwen2.5-0.5B, with every layer's K/V in its blocks, and generates the same tokens as candle's reference implementation and as Hugging Face `transformers` on PyTorch. It is usable from Python (`import paged_kv`) and served over an OpenAI-compatible HTTP API with Prometheus metrics. The workspace has six crates, with a CPU reference backend that serves as a numerical oracle, plus a React and TypeScript dashboard that runs the real scheduler live.

**Live demo:** [paged-kv-cache.onrender.com](https://paged-kv-cache.onrender.com). Each visitor gets their own session: pause and step the scheduler, add requests with or without a shared system prompt, fork sequences, switch prefix caching off to compare, and trace a sequence's block table through the pool. If the instance has been idle, the first load may take a moment.

**Evaluating this project?** The [15-minute guide](docs/evaluating.md) shows what to look at, what to run, and what is and isn't verified. The [API docs](https://sohamdutta.dev/paged-kv-cache/) are rebuilt on every merge.

---

## The problem

Naive KV cache implementations pre-allocate a contiguous buffer sized for each sequence's *maximum* possible length. Most of that buffer sits empty for most of a sequence's life. This was the single biggest source of wasted GPU memory in early LLM serving stacks, and it's why batch sizes stayed small even on large GPUs.

PagedAttention (vLLM, 2023) borrows the fix operating systems have used for virtual memory since the 1960s: don't reserve a contiguous slab up front. Split the cache into small fixed-size physical blocks, and give each sequence a *logical* block table mapping its token positions onto whichever physical blocks it currently owns. A sequence only consumes blocks for tokens it has actually generated. Two sequences that share a prefix (a system prompt, or a beam-search fork) can point at the same physical blocks instead of duplicating them, and only pay for a copy the moment one of them diverges.

```
 seq A block table          physical pool                seq B block table
 (parent)                   (refcounted)                 (forked from A)

 logical 0 ──────────────►  block 7   rc=2  ◄──────────── logical 0
 logical 1 ──────────────►  block 2   rc=2  ◄──────────── logical 1
 logical 2 ──────────────►  block 11  rc=1                logical 2 ─┐
                            block 4   rc=1  ◄────────────────────────┘
                                         ▲
                     B wrote into the shared tail block, so it got a
                     private copy (CoW). Earlier blocks stay shared.
```

This project implements that idea from first principles, in Rust, with a CUDA kernel layer wired in behind a device-agnostic trait.

## Architecture


This project implements that idea from first principles, in Rust, with a CUDA kernel layer wired in behind a device-agnostic trait.

## Paged vs. contiguous buffers

`cargo run --release -p paged-kv-core --example contiguous_baseline` sends one request stream through four allocators sharing an 8,192-token pool. Three give each sequence a contiguous buffer, placed first-fit so external fragmentation counts; the fourth is the paged scheduler. Prompts are 32–512 tokens. Every request may generate up to 512 tokens, but most stop well short, as real traffic does at end-of-sequence. The batch is capped at 64 and the queue kept 8 deep, for 5,000 steps.

| Allocator | Mean batch | Requests finished | Reserved memory holding tokens | Prompt tokens prefilled per request |
|---|---|---|---|---|
| Contiguous, reserving the model's maximum length (2,048) | 4.0 | 113 | 21% | 281 |
| Contiguous, reserving prompt + max new tokens | 8.5 | 236 | 53% | 273 |
| Contiguous, reserving the exact final length (an oracle) | 12.0 | 317 | 73% | 272 |
| Paged, 16-token blocks | 18.5 | 509 | 98% | 444 |

Paging runs 4.6× the batch of maximum-length reservation, and 1.5× that of an oracle that knows every output length in advance, because a sequence wastes at most part of its last block and free blocks never fragment. Under maximum-length reservation only 21% of reserved memory holds tokens, in line with the 20–38% the vLLM paper measured in earlier serving systems.

The cost is preemption. Paging admits a request without knowing how far it will grow, so when the pool runs out the newest sequence is evicted and its tokens are recomputed later: 293 preemptions here, and 63% more prefill per finished request. The simulator charges every step the same, so that recompute doesn't reduce requests finished; on a GPU it would cost prefill time. Swapping preempted blocks to CPU memory instead of recomputing them is the standard fix, and it is next on the roadmap.

## Architecture

```mermaid
flowchart TB
    requests(["Requests"]) --> engine

    subgraph model["paged-kv-model"]
        direction LR
        engine["Engine<br/>batching, greedy sampling, stop tokens"]
        qwen["PagedQwen2<br/>Qwen2 layers in candle"]
        engine -- "forward(batch)" --> qwen
    end

    subgraph core["paged-kv-core: no dependencies"]
        direction LR
        sched["Scheduler<br/>FIFO admission, decode headroom,<br/>newest-first preemption"]
        tables["BlockTable per sequence<br/>logical to physical, copy-on-write"]
        alloc["BlockAllocator<br/>refcounted blocks"]
        prefix["Prefix cache<br/>exact-match index + LRU"]
        sched --> tables --> alloc <--> prefix
    end

    subgraph backends["K/V storage: the KvBackend trait"]
        direction LR
        cpu["CpuBackend<br/>host memory, the reference"]
        gpu["CudaBackend<br/>from paged-kv-cuda:<br/>NVRTC kernels, paged_attention"]
    end

    subgraph demo["Live demo"]
        direction LR
        web["Dashboard<br/>React + TypeScript"] <-- "snapshots, commands" --> server["paged-kv-server<br/>a simulation per WebSocket"]
    end

    engine -- "step()" --> sched
    qwen -- "write K/V, paged_attention" --> backends
    server --> sched
```

One step of the engine, from scheduling to sampling:

```mermaid
sequenceDiagram
    participant E as Engine
    participant S as Scheduler
    participant A as BlockAllocator
    participant B as KvBackend
    participant M as PagedQwen2

    E->>S: step()
    S->>A: admit in FIFO order: reuse cached prefix blocks, allocate the rest
    S->>A: one slot per running sequence, copying a shared tail block first
    Note over S,A: Out of blocks? Preempt the newest sequence, to be recomputed later.
    S-->>E: admitted (and how much came from cache), slots, copies, preempted
    E->>B: copy_blocks(copy-on-write pairs)
    E->>M: forward(the new tokens of every running sequence)
    loop every layer
        M->>B: write_kv_batch(K and V at their slots)
        M->>B: paged_attention(queries, block tables)
        B-->>M: attention output
    end
    M-->>E: logits for each sequence's last token
    Note over E: sample greedily, append the token
    E->>S: finish_sequence(id) at the token limit or a stop token
```

The crates and their main files:

```
crates/
├── paged-kv-core/          device-agnostic memory management (zero dependencies)
│   ├── types.rs            BlockId / SeqId / PhysicalSlot newtypes
│   ├── config.rs           pool geometry, stride math, memory accounting
│   ├── allocator.rs        BlockAllocator: refcounted free-list pool
│   ├── allocator.rs        BlockAllocator: refcounted free-list pool, prefix cache
│   ├── prefix_cache.rs     PrefixIndex: exact-match index of cached prompt blocks
│   ├── lru.rs              O(1) LRU of cached blocks with no owner
│   ├── block_table.rs      BlockTable: logical→physical resolution, CoW fork
│   ├── scheduler.rs        Scheduler: admission, batching, preemption, fork
│   ├── backend.rs          KvBackend trait: the CPU/CUDA seam
│   ├── cpu.rs              CpuBackend: reference implementation, numerical oracle
│   └── error.rs            CacheError
│
├── paged-kv-cuda/          CUDA backend, feature-gated (--features cuda)
│   ├── kernels/kernels.cu  reshape_and_cache, copy_blocks, zero_block
│   └── src/backend.rs      cudarc FFI layer implementing KvBackend
│
└── paged-kv-server/        systems demo: axum server + live dashboard
    ├── src/main.rs         wraps Scheduler in an HTTP API + background loop
    └── static/index.html   live block-grid / event-feed dashboard
```

`paged-kv-core` has **zero dependencies**, on purpose. Every allocation-policy, copy-on-write, and scheduling decision is pure Rust bookkeeping. None of it needs a GPU, so all of it is testable on a laptop with no NVIDIA hardware and no CUDA toolkit. Device-specific work sits entirely behind the `KvBackend` trait.

## Design decisions worth knowing about

**Copy-on-write is lazy and block-granular, not sequence-granular.** Forking a sequence (`BlockTable::fork`) increfs every block it owns; zero bytes are copied. The copy only happens inside `append`, only for the *tail* block, and only if that block is still shared at the moment of the write. A beam-search fork that diverges late still shares almost its entire prefix in memory, and earlier blocks can stay shared indefinitely.

**Preemption sacrifices the newest arrival, not the current one.** When the scheduler can't get a block, it evicts the *most recently admitted* running sequence. That may be the sequence currently failing to get a block, if it is itself the newest. This matches vLLM's default recompute policy: the newest arrival has the least invested work to lose. A preempted sequence is requeued at the front of the waiting queue with its current context length, and resumes once blocks free up.

**`CpuBackend` is a numerical oracle, not a fallback.** It uses the exact same physical addressing formula as the CUDA kernels:

```
(((layer * num_blocks + block) * block_size + slot) * entry_elems) + i
```

Any behavioral difference between the two backends is a kernel bug, not a design choice. This is what the CUDA backend's (pending) test suite compares against.

**Admission is strict FIFO.** If the request at the front of the waiting queue doesn't fit right now, the scheduler doesn't skip ahead to smaller requests behind it, even if those would fit. This prevents large requests from starving indefinitely behind a stream of small ones, at the cost of occasionally idle blocks.

## Status

| Component | Status |
|---|---|
| `paged-kv-core` (allocator, block table, scheduler) | **45 tests passing.** Fully verified, including a 2,000-iteration randomized churn test and hand-traced preemption/CoW scenarios. |
| `paged-kv-cuda` (kernels + FFI) | **Written, unverified.** Kernel addressing is hand-proven equivalent to `CpuBackend`'s formula. The `cudarc` API surface was confirmed against live documentation and a working scratch build, but not run; the first real compile happens on rented GPU hardware. Oracle-comparison tests exist and have never executed. |
| `paged-kv-server` (demo + dashboard) | **Fully tested.** Built, run, curled, and load-tested locally during development; now live in production. |
| `paged_attention` (real attention over the cache) | **Not yet implemented.** Deliberately left off the trait: its signature (score dtype, chunked-prefill state) wasn't decided when the rest of the trait was designed. |

## Running it

```bash
# core logic: fast, no GPU needed
cargo test -p paged-kv-core

# the live demo, locally
cargo run --bin paged-kv-server
# → http://localhost:8080

# same thing, containerized
docker build -t paged-kv-demo .
docker run -p 8080:8080 paged-kv-demo

# CUDA backend: requires an NVIDIA GPU + driver
cargo test -p paged-kv-cuda --features cuda
# no GPU? open notebooks/gpu_check.ipynb in Colab with a T4 runtime
```

The server binds to `$PORT` if set (as on Render), otherwise 8080. `STATIC_DIR` overrides where the built dashboard is served from; the Docker image sets it. `GET /api/health` returns `ok`.

### How the dashboard works

Each WebSocket connection to `/api/ws` gets its own simulation: the real `Scheduler` over a 64-block pool (8 tokens per block, batch of 6, queue of 24), stepping every 400 ms. A traffic generator adds a request every 3 ticks, three in four of them starting with one of three shared system prompts (40, 56 and 24 tokens), and forks a running sequence every 5. You can turn it off and drive the scheduler yourself. Prefix caching is on by default; in the block pool, a dashed outline marks a cached block with no owner, free to be evicted but still reusable, and a dot marks a prompt block in the cache.

The server pushes a snapshot every tick. The browser sends commands (`add_request`, `fork`, `pause`, `resume`, `step`, `reset`, `set_traffic`, `set_prefix_caching`), each with an id that the server echoes in its acknowledgement, along with a reason when it rejects one. The message types live in `crates/paged-kv-server/src/protocol.rs`; `cargo test` regenerates their TypeScript in `web/src/api/generated/`, and CI fails if the committed copies are stale.

Sessions are capped at 100; past that, new connections are closed with code 1013 and asked to retry. A session also closes after 30 minutes without input.

## Roadmap

- Swap preempted blocks to CPU memory instead of recomputing them
- A faster attention kernel: tiled, online softmax, half precision
- Run the whole model on the GPU, then measure throughput against a contiguous cache

## License

MIT
