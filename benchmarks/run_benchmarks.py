"""Measure each mini-system on this machine and write results.json.

Numbers are wall-clock measurements of these stdlib implementations on
the machine that ran this script. They are not comparisons against
other libraries, hardware, or production systems.
"""
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trending_lab import data_quality, k8s_scanner, mcp_toolkit, quantum_hybrid, rag_evaluator, vision_profiler


def timed(fn, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return round((time.perf_counter() - start) * 1000 / repeats, 4)


def main() -> None:
    results: dict = {"python": platform.python_version(), "platform": platform.platform()}

    client = mcp_toolkit.ToolClient(mcp_toolkit.build_demo_server())
    results["mcp_tool_call_ms_per_call"] = timed(
        lambda: client.call("text_stats", text="hello world from the tool server"), 2000)

    topics = ["kubernetes pods containers nodes", "retrieval generation citations documents",
              "qubits superposition entanglement measurement", "gradient descent loss optimisation",
              "drift monitoring data quality pipelines"]
    docs = [rag_evaluator.Document(f"doc{i}", f"{topics[i % len(topics)]} marker{i} details and examples")
            for i in range(200)]
    index = rag_evaluator.TfidfIndex(docs)
    # Each query names one specific document (unique marker), so
    # recall@3 has a denominator of 1 relevant document per case.
    cases = [rag_evaluator.EvalCase(f"{topics[idx % len(topics)]} marker{idx}", {f"doc{idx}"})
             for idx in range(0, 200, 10)]
    report = rag_evaluator.evaluate(index, cases, k=3)
    results["rag"] = {"documents": 200, "cases": report.cases, "recall_at_3": report.recall_at_k,
                      "mrr": report.mrr, "mean_faithfulness": report.mean_faithfulness,
                      "mean_latency_ms": report.mean_latency_ms}

    results["vision"] = {f"{w}x{h}": asdict(vision_profiler.profile(w, h, frames=frames))
                         for w, h, frames in [(96, 72, 30), (160, 120, 20), (320, 240, 10)]}

    manifest = Path(__file__).resolve().parents[1] / "examples" / "risky-deployment.yaml"
    text = manifest.read_text()
    scan = k8s_scanner.scan_text(text)
    results["k8s"] = {"risk_score": scan.risk_score, "findings": len(scan.findings),
                      "ms_per_scan": timed(lambda: k8s_scanner.scan_text(text), 500)}

    reference = [{"id": str(i), "x": str(float(i % 50)), "y": str(float(i % 7))} for i in range(5000)]
    current = [{"id": str(i), "x": str(float((i + 1) % 50)), "y": str(float(i % 7))} for i in range(5000)]
    start = time.perf_counter()
    quality = data_quality.assess(current, reference)
    results["data_quality"] = {"rows": 5000, "elapsed_ms": round((time.perf_counter() - start) * 1000, 3),
                               "quality_score": quality.quality_score, "gate_passed": quality.gate_passed,
                               "drift": quality.drift}

    hybrid = quantum_hybrid.variational_search()
    results["quantum_hybrid"] = asdict(hybrid)
    results["quantum_hybrid"]["thetas"] = list(hybrid.thetas)
    results["quantum_hybrid"]["best_bits"] = list(hybrid.best_bits)
    results["quantum_hybrid"]["brute_bits"] = list(hybrid.brute_bits)

    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
