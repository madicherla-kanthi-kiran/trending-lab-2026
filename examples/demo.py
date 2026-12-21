"""Run one small end-to-end example per mini-system. Stdlib only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trending_lab import data_quality, k8s_scanner, mcp_toolkit, quantum_hybrid, rag_evaluator, vision_profiler


def main() -> None:
    client = mcp_toolkit.ToolClient(mcp_toolkit.build_demo_server())
    print("tools:", [t["name"] for t in client.list_tools()])
    print("calculator (12+8)*3 =", client.call("calculator", expression="(12+8)*3"))

    docs = [
        rag_evaluator.Document("k8s", "Kubernetes schedules containers onto nodes. Pods are the smallest deployable unit."),
        rag_evaluator.Document("rag", "Retrieval augmented generation grounds answers in retrieved documents and citations."),
        rag_evaluator.Document("quantum", "Qubits can exist in superposition and entanglement links measurement outcomes."),
    ]
    index = rag_evaluator.TfidfIndex(docs)
    print("rag:", json.dumps(rag_evaluator.AgenticRag(index).answer("what is a pod in kubernetes?"), indent=2))

    print("vision:", vision_profiler.profile(96, 72, frames=20))
    print("k8s risky scan:", k8s_scanner.scan_text(
        "kind: Pod\nmetadata:\n  name: demo\nspec:\n  containers:\n"
        "    - name: app\n      image: nginx:latest\n").to_dict())

    reference = [{"id": str(i), "x": str(float(i % 50))} for i in range(200)]
    current = [{"id": str(i), "x": str(float(100 + i % 50))} for i in range(200)]
    report = data_quality.assess(current, reference)
    print("data gate passed:", report.gate_passed, "| drift:", report.drift, "| reasons:", report.reasons)

    print("bell sample (seed 42):", quantum_hybrid.sample(quantum_hybrid.bell_state(), 200, seed=42))
    print("variational:", quantum_hybrid.variational_search())


if __name__ == "__main__":
    main()
