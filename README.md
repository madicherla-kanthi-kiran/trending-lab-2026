# Trending Lab 2026

[![CI](https://github.com/madicherla-kanthi-kiran/trending-lab-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/madicherla-kanthi-kiran/trending-lab-2026/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
Six small, tested mini-systems covering tool-calling agents, retrieval
evaluation, edge vision profiling, Kubernetes manifest scanning, data
quality/drift, and a quantum-classical hybrid loop. Everything runs on
the Python standard library alone: no installs, no API keys, no network.

These are learning-scale implementations with measured behaviour and
stated limits, not production systems.

## Systems

| Module | What it does | Key idea |
| --- | --- | --- |
| `mcp_toolkit` | MCP-style tool server/client over JSON-RPC 2.0 | Tool discovery, schema validation, structured error codes |
| `rag_evaluator` | Agentic retrieval with quality metrics | Chunk, TF-IDF retrieve, extractive answer, reformulate on low confidence, score recall@k / MRR / faithfulness |
| `vision_profiler` | Edge vision latency profiler | Grayscale, box blur, Sobel edges on synthetic frames; mean/p50/p95 latency |
| `k8s_scanner` | Kubernetes manifest risk scanner | Privileged/root/host-namespace/unpinned-image/limits/probe rules with a weighted risk score |
| `data_quality` | Data quality and drift pipeline | Missing/duplicate profiling, PSI and KS drift, pass/fail gate with reasons |
| `quantum_hybrid` | Quantum-classical hybrid benchmark | Exact statevector simulator (H, Ry, CNOT), seeded sampling, variational search checked against brute force |

## Architecture

```text
examples/demo.py            one end-to-end example per system
benchmarks/run_benchmarks.py  measures each system, writes results.json
tests/test_trending_lab.py  19 unit tests (unittest, stdlib)
src/trending_lab/
  mcp_toolkit.py    ToolServer.handle(JSON-RPC) <-> ToolClient (JSON round-trip)
  rag_evaluator.py  Document -> chunk -> TfidfIndex -> AgenticRag -> evaluate()
  vision_profiler.py synthetic_frame -> grayscale -> blur -> Sobel -> profile()
  k8s_scanner.py    YAML-subset/JSON -> pod spec -> rules -> ScanReport
  data_quality.py   rows -> profile_columns -> PSI/KS drift -> assess() gate
  quantum_hybrid.py statevector gates -> sample() / variational_search()
```

Each module is independent and importable on its own. Shared conventions:
dataclass reports, deterministic seeds where randomness is used, and
errors raised or returned explicitly instead of silent defaults.

## Run it

```bash
python3 examples/demo.py
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

Requires Python 3.10+. No dependencies to install.

## Measured results

From `benchmarks/results.json`, measured on the machine that produced
this snapshot (Python 3.12.3, Linux x86_64). Re-run the benchmark script
to get numbers for your own machine; timings vary by hardware and load.

| Check | Measured result |
| --- | --- |
| Tool call (JSON round-trip, 2000 calls) | 0.02 ms per call |
| RAG evaluation (200 synthetic docs, 20 cases) | recall@3 = 1.0, MRR = 1.0, faithfulness = 1.0, 0.3867 ms mean latency |
| Vision 96x72 (30 frames) | mean 14.6327 ms, p95 15.3617 ms, 68.34 fps at mean |
| Vision 160x120 (20 frames) | mean 40.2203 ms, p95 41.8013 ms, 24.86 fps at mean |
| Vision 320x240 (10 frames) | mean 168.4892 ms, p95 195.8391 ms, 5.94 fps at mean |
| K8s scan of `examples/risky-deployment.yaml` | risk score 89/100, 8 findings, 0.0385 ms per scan |
| Data quality (5000 rows, 3 columns, with drift check) | 68.051 ms, quality score 100.0, gate passed |
| Variational hybrid search (2 qubits) | expectation -1.5 in 0.5815 ms, matched brute-force optimum |
| Test suite | 25 tests, all passing |

The RAG benchmark uses synthetic documents with a unique marker per
document, so it is a correctness/latency sanity check, not evidence of
retrieval quality on a real corpus. The vision numbers show the cost of
pure-Python per-pixel loops: latency grows roughly with pixel count and
320x240 is far from real-time, which is exactly what the profiler is for.

## Limits (read before reusing)

- **Tool server:** in-process demo of the discovery/validation/calling
  pattern. No transport, authentication, or full protocol compliance.
  The calculator tool only accepts an arithmetic character set.
- **RAG evaluator:** TF-IDF lexical retrieval and extractive answers.
  No embeddings, no language model, no semantic understanding.
  Faithfulness is token overlap with retrieved context, a coarse proxy.
- **Vision profiler:** synthetic frames and a classical pipeline on CPU.
  No camera input, no neural model, no accelerator measurements.
- **K8s scanner:** parses JSON and a YAML subset (mappings, lists,
  scalars, multi-document files). Anchors, flow mappings, and multiline
  strings are unsupported. Rules are heuristics; a clean scan is not a
  security audit.
- **Data quality:** PSI/KS thresholds are configurable heuristics, not
  statistical guarantees. Drift is checked on numeric columns only.
- **Quantum hybrid:** exact statevector simulation capped at 10 qubits
  (state size doubles per qubit). No quantum hardware, no noise model,
  and no claim of quantum advantage; the 2-qubit problem is trivially
  solved by brute force, which is used as the correctness check.

## What I learned building this

- Structured errors and argument validation matter as much as the tool
  itself once a client calls tools it did not write.
- Retrieval quality claims need labelled cases and denominators:
  recall@k only means something when the relevant set is defined.
- Profiling percentiles (p50/p95) says more than a single average,
  especially when frame cost scales with resolution.
- Drift metrics need a stable reference and explicit thresholds before
  a gate can fail a pipeline for a stated reason.
- A variational loop is only trustworthy when checked against an exact
  classical answer on a problem small enough to enumerate.

## Zero-cost mode

Result caching, bundled offline sample datasets, and an offline-mode
flag — see [docs/FREE_TIER.md](docs/FREE_TIER.md).
