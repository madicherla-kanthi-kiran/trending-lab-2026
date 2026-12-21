import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trending_lab import data_quality, k8s_scanner, mcp_toolkit, quantum_hybrid, rag_evaluator, vision_profiler


class McpToolkitTests(unittest.TestCase):
    def setUp(self):
        self.client = mcp_toolkit.ToolClient(mcp_toolkit.build_demo_server())

    def test_discovery_and_calls(self):
        names = [t["name"] for t in self.client.list_tools()]
        self.assertEqual(names, ["calculator", "sha256", "text_stats"])
        self.assertEqual(self.client.call("calculator", expression="(2+3)*4"), 20.0)
        self.assertEqual(self.client.call("text_stats", text="Hello world. Hello!")["words"], 3)
        self.assertEqual(len(self.client.call("sha256", text="abc")), 64)

    def test_validation_errors(self):
        with self.assertRaises(RuntimeError):
            self.client.call("calculator")  # missing required argument
        with self.assertRaises(RuntimeError):
            self.client.call("calculator", expression=42)  # wrong type
        with self.assertRaises(RuntimeError):
            self.client.call("nope")
        with self.assertRaises(RuntimeError):
            self.client.call("calculator", expression="__import__('os')")

    def test_parse_error_code(self):
        server = mcp_toolkit.build_demo_server()
        self.assertIn("-32700", server.handle_json("not json"))


class RagEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            rag_evaluator.Document("k8s", "Kubernetes schedules containers onto nodes. Pods are the smallest deployable unit."),
            rag_evaluator.Document("rag", "Retrieval augmented generation grounds answers in retrieved documents and citations."),
            rag_evaluator.Document("quantum", "Qubits can exist in superposition and entanglement links their measurement outcomes."),
        ]
        self.index = rag_evaluator.TfidfIndex(self.docs)

    def test_retrieval_ranks_relevant_first(self):
        results = self.index.search("how are containers scheduled in kubernetes", k=2)
        self.assertEqual(results[0].doc_id, "k8s")

    def test_evaluation_metrics(self):
        cases = [
            rag_evaluator.EvalCase("kubernetes pods containers", {"k8s"}),
            rag_evaluator.EvalCase("retrieval generation citations", {"rag"}),
            rag_evaluator.EvalCase("qubit superposition entanglement", {"quantum"}),
        ]
        report = rag_evaluator.evaluate(self.index, cases, k=3)
        self.assertEqual(report.cases, 3)
        self.assertGreaterEqual(report.recall_at_k, 0.99)
        self.assertGreater(report.mean_faithfulness, 0.9)
        self.assertGreaterEqual(report.mean_latency_ms, 0)

    def test_chunking_overlap_validation(self):
        with self.assertRaises(ValueError):
            rag_evaluator.chunk_text("a b c", size=2, overlap=2)
        self.assertEqual(rag_evaluator.chunk_text("", size=5, overlap=1), [])


class VisionProfilerTests(unittest.TestCase):
    def test_pipeline_detects_edges(self):
        frame = vision_profiler.synthetic_frame(48, 36, seed=1)
        result = vision_profiler.process_frame(frame)
        self.assertEqual((result["width"], result["height"]), (48, 36))
        self.assertGreater(result["edge_pixels"], 0)

    def test_profile_percentiles(self):
        report = vision_profiler.profile(48, 36, frames=10)
        self.assertLessEqual(report.p50_ms, report.p95_ms)
        self.assertGreater(report.fps_at_mean, 0)

    def test_flat_frame_has_no_edges(self):
        gray = [[100] * 10 for _ in range(10)]
        self.assertEqual(vision_profiler.sobel_edge_count(gray), 0)


RISKY_YAML = """
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  template:
    spec:
      hostNetwork: true
      containers:
        - name: app
          image: nginx:latest
          securityContext:
            privileged: true
"""

SAFE_YAML = """
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  template:
    spec:
      securityContext:
        runAsNonRoot: true
      containers:
        - name: app
          image: nginx:1.27.3
          securityContext:
            allowPrivilegeEscalation: false
            runAsNonRoot: true
          resources:
            limits:
              cpu: 500m
              memory: 256Mi
          livenessProbe:
            httpGet:
              path: /healthz
              port: 80
          readinessProbe:
            httpGet:
              path: /readyz
              port: 80
"""


class K8sScannerTests(unittest.TestCase):
    def test_risky_manifest_flagged(self):
        report = k8s_scanner.scan_text(RISKY_YAML)
        rules = {f.rule for f in report.findings}
        self.assertTrue({"host-network", "privileged", "unpinned-image", "runs-as-root"} <= rules)
        self.assertGreater(report.risk_score, 50)

    def test_safe_manifest_clean(self):
        report = k8s_scanner.scan_text(SAFE_YAML)
        self.assertEqual(report.findings, [])
        self.assertEqual(report.risk_score, 0)

    def test_json_manifest(self):
        report = k8s_scanner.scan_text(
            '{"kind": "Pod", "metadata": {"name": "p"}, "spec": {"containers": '
            '[{"name": "c", "image": "redis"}]}}')
        self.assertIn("unpinned-image", {f.rule for f in report.findings})


class DataQualityTests(unittest.TestCase):
    def test_profile_and_gate_failure(self):
        rows = [{"age": "30", "city": "Hyd"}, {"age": "", "city": "Hyd"},
                {"age": "30", "city": "Hyd"}, {"age": "41", "city": ""}]
        report = data_quality.assess(rows)
        self.assertFalse(report.gate_passed)
        self.assertTrue(any("missing" in r for r in report.reasons))
        age = next(p for p in report.columns if p.name == "age")
        self.assertEqual(age.missing, 1)
        self.assertTrue(age.numeric)

    def test_drift_detected_and_stable_not(self):
        reference = [{"id": str(i), "x": str(float(i % 50))} for i in range(200)]
        stable = [{"id": str(i), "x": str(float((i + 1) % 50))} for i in range(200)]
        shifted = [{"id": str(i), "x": str(float(100 + i % 50))} for i in range(200)]
        self.assertTrue(data_quality.assess(stable, reference).gate_passed)
        drifted = data_quality.assess(shifted, reference)
        self.assertFalse(drifted.gate_passed)
        self.assertGreater(drifted.drift["x"]["psi"], 0.2)
        self.assertGreater(drifted.drift["x"]["ks"], 0.9)

    def test_csv_roundtrip(self):
        rows = data_quality.read_csv("a,b\n1,2\n3,4\n")
        self.assertEqual(len(rows), 2)


class QuantumHybridTests(unittest.TestCase):
    def test_bell_state_probabilities(self):
        probs = quantum_hybrid.probabilities(quantum_hybrid.bell_state())
        self.assertAlmostEqual(probs[0], 0.5, places=9)
        self.assertAlmostEqual(probs[3], 0.5, places=9)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_seeded_sampling_reproducible(self):
        state = quantum_hybrid.bell_state()
        first = quantum_hybrid.sample(state, 200, seed=42)
        second = quantum_hybrid.sample(state, 200, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(sum(first.values()), 200)
        self.assertTrue(set(first) <= {"00", "11"})

    def test_variational_matches_brute_force(self):
        result = quantum_hybrid.variational_search()
        self.assertTrue(result.matched_brute_force)
        self.assertAlmostEqual(result.expectation, result.brute_cost, places=3)

    def test_qubit_limit(self):
        with self.assertRaises(ValueError):
            quantum_hybrid.zero_state(11)


if __name__ == "__main__":
    unittest.main()
