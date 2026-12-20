"""Unit tests for the pluggable dependency detector architecture (Parts 1-8)."""

import json
import logging
import os
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from database import Base, get_detector_cache, set_detector_cache
from detectors.contract import (
    Dependency,
    DetectorContext,
    DetectorResult,
    RequirementRecord,
)
from detectors.hf_local_nli import HFLocalNLIDetector
from detectors.ollama_local import OllamaLocalDetector
from detectors.registry import merge_detector_results, run_dependency_detectors
from detectors.remote_llm import RemoteLLMDetector
from traceability_service import build_nxn_matrix


class FakeSecondDetector:
    name = "fake_second"
    version = "0.1.0"
    required_capabilities = ("text",)

    def analyze(self, requirements, context):
        return DetectorResult(
            detector_name=self.name,
            detector_version=self.version,
            config_hash=context.config_hash,
            status="ok",
            dependencies=[
                Dependency(
                    source_id=requirements[0].id,
                    target_id=requirements[1].id,
                    type="mandatory",
                    method="test",
                    detector_name=self.name,
                    detector_version=self.version,
                    evidence_source="alpha",
                    evidence_target="beta",
                )
            ],
            warnings=[],
            elapsed_ms=1.0,
            error=None,
        )


class FailingDetector:
    name = "failing_det"
    version = "0.1.0"
    required_capabilities = ("text",)

    def analyze(self, requirements, context):
        raise RuntimeError("boom in detector")


class SlowDetector:
    name = "slow_det"
    version = "0.1.0"
    required_capabilities = ("text",)

    def analyze(self, requirements, context):
        time.sleep(0.4)
        return DetectorResult(
            detector_name=self.name,
            detector_version=self.version,
            config_hash=context.config_hash,
            status="ok",
            dependencies=[],
        )


class TestDependencyArchitecture(unittest.TestCase):
    def setUp(self):
        self.reqs = [
            RequirementRecord(id="REQ-001", text="The system shall record an entry.", normalized_text="the system shall record an entry."),
            RequirementRecord(id="REQ-002", text="The system shall view the recorded entry.", normalized_text="the system shall view the recorded entry."),
        ]

    def test_fake_second_detector_changes_only_that_cell(self):
        rule_only = [
            {
                "name": "rule_needs_produces",
                "enabled": True,
                "class": "detectors.rule_needs_produces.RuleNeedsProducesDetector",
                "version": "1.0.0",
                "settings": {"timeout_sec": 60.0},
            }
        ]
        _, base_merged = run_dependency_detectors(self.reqs, entries=rule_only)
        base_matrix = build_nxn_matrix(
            ["REQ-001", "REQ-002"],
            base_merged["direct_dependencies"],
            base_merged["transitive_dependencies"],
            evaluated=base_merged["evaluated"],
        )

        with_fake = rule_only + [
            {
                "name": "fake_second",
                "enabled": True,
                "class": "tests.test_dependency_architecture.FakeSecondDetector",
                "version": "0.1.0",
                "settings": {"timeout_sec": 5.0},
            }
        ]
        _, merged2 = run_dependency_detectors(self.reqs, entries=with_fake)
        mat2 = build_nxn_matrix(
            ["REQ-001", "REQ-002"],
            merged2["direct_dependencies"],
            merged2["transitive_dependencies"],
            evaluated=merged2["evaluated"],
        )

        self.assertEqual(base_matrix["rows"][0]["cells"][1][0], "0")
        self.assertEqual(mat2["rows"][0]["cells"][1][0], "1")
        self.assertTrue(
            any(m.get("method") == "test" for d in merged2["direct_dependencies"] for m in (d.get("methods") or []))
        )
        self.assertTrue(
            any(d.get("evidence_source") == "alpha" for d in merged2["direct_dependencies"])
        )
        self.assertIn("REQ-001", mat2["rows"][0]["cells"][1][2])
        self.assertIn("REQ-002", mat2["rows"][0]["cells"][1][2])
        self.assertEqual(base_matrix["rows"][1]["cells"][0][0], mat2["rows"][1]["cells"][0][0])

    def test_failing_detector_does_not_stop_others(self):
        entries = [
            {
                "name": "failing_det",
                "enabled": True,
                "class": "tests.test_dependency_architecture.FailingDetector",
                "version": "0.1.0",
                "settings": {"timeout_sec": 5.0},
            },
            {
                "name": "fake_second",
                "enabled": True,
                "class": "tests.test_dependency_architecture.FakeSecondDetector",
                "version": "0.1.0",
                "settings": {"timeout_sec": 5.0},
            },
        ]
        results, merged = run_dependency_detectors(self.reqs, entries=entries)
        self.assertEqual(results[0].status, "failed")
        self.assertIn("boom in detector", results[0].error)
        self.assertEqual(results[1].status, "ok")
        self.assertTrue(merged["evaluated"])
        self.assertEqual(len(merged["direct_dependencies"]), 1)

    def test_disabled_and_missing_model_show_disabled_and_not_evaluated(self):
        entries = [
            {
                "name": "hf_local_nli",
                "enabled": True,
                "class": "detectors.hf_local_nli.HFLocalNLIDetector",
                "version": "1.0.0",
                "settings": {"model_name": "nonexistent/model-xyz", "models_dir": "D:/nonexistent_dir", "timeout_sec": 5.0},
            },
            {
                "name": "remote_llm",
                "enabled": False,
                "class": "detectors.remote_llm.RemoteLLMDetector",
                "version": "1.0.0",
                "settings": {"allow_outbound": False},
            },
        ]
        results, merged = run_dependency_detectors(self.reqs, entries=entries)
        self.assertEqual(results[0].status, "disabled")
        self.assertEqual(results[1].status, "disabled")
        self.assertFalse(merged["evaluated"])
        matrix = build_nxn_matrix(["REQ-001", "REQ-002"], [], [], evaluated=merged["evaluated"])
        self.assertEqual(matrix["rows"][0]["cells"][1][0], "NE")

    def test_cache_hit_skips_backend_call(self):
        calls = {"nli": 0, "ollama": 0}
        cache_store = {}

        def nli_backend(a, b):
            calls["nli"] += 1
            return (a.startswith("The system shall view"), 0.91)

        det = HFLocalNLIDetector(backend=nli_backend)
        ctx = DetectorContext(
            settings={},
            config_hash="abc",
            cache_get=cache_store.get,
            cache_set=lambda k, v: cache_store.__setitem__(k, v),
        )
        res1 = det.analyze(self.reqs, ctx)
        res2 = det.analyze(self.reqs, ctx)
        self.assertEqual(calls["nli"], 2)
        self.assertEqual(len(res1.dependencies), len(res2.dependencies))

        def ollama_backend(payload, timeout_sec):
            calls["ollama"] += 1
            return {"message": {"content": json.dumps({"answer": "no", "type": "none"})}}

        odet = OllamaLocalDetector(backend=ollama_backend)
        octx = DetectorContext(
            settings={"host": "http://127.0.0.1:11434"},
            config_hash="def",
            cache_get=cache_store.get,
            cache_set=lambda k, v: cache_store.__setitem__(k, v),
        )
        odet.analyze(self.reqs, octx)
        odet.analyze(self.reqs, octx)
        self.assertEqual(calls["ollama"], 2)

    def test_timeout_sets_timeout_status(self):
        entries = [
            {
                "name": "slow_det",
                "enabled": True,
                "class": "tests.test_dependency_architecture.SlowDetector",
                "version": "0.1.0",
                "settings": {"timeout_sec": 0.05},
            },
            {
                "name": "fake_second",
                "enabled": True,
                "class": "tests.test_dependency_architecture.FakeSecondDetector",
                "version": "0.1.0",
                "settings": {"timeout_sec": 5.0},
            },
        ]
        results, merged = run_dependency_detectors(self.reqs, entries=entries)
        self.assertEqual(results[0].status, "timeout")
        self.assertEqual(results[1].status, "ok")
        self.assertTrue(merged["evaluated"])

    def test_migration_preserves_old_rows(self):
        fd, db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            eng = create_engine(f"sqlite:///{db_path}")
            with eng.begin() as conn:
                conn.execute(text("CREATE TABLE legacy_notes (id INTEGER PRIMARY KEY, note TEXT)"))
                conn.execute(text("INSERT INTO legacy_notes (note) VALUES ('keep-me')"))
            Base.metadata.create_all(bind=eng)
            Session = sessionmaker(bind=eng)
            s = Session()
            set_detector_cache(s, "k1", {"ok": True})
            s.commit()
            self.assertEqual(get_detector_cache(s, "k1"), {"ok": True})
            s.close()
            with eng.connect() as conn:
                cnt = conn.execute(text("SELECT COUNT(*) FROM legacy_notes")).scalar()
                self.assertEqual(cnt, 1)
            eng.dispose()
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)

    def test_network_blocked_and_remote_llm_never_logs_text(self):
        with patch.object(socket, "create_connection", side_effect=OSError("network disabled")):
            # Reject non-loopback host in ollama_local
            odet = OllamaLocalDetector()
            res = odet.analyze(self.reqs, DetectorContext(settings={"host": "http://example.com:11434"}))
            self.assertEqual(res.status, "disabled")

            # remote_llm disabled by default and never logs text even when enabled with fake backend
            rdet = RemoteLLMDetector(backend=lambda a, b, k: {"answer": "no", "type": "none"})
            with patch.dict(os.environ, {"REQVERIFY_REMOTE_LLM_KEY": "secret-key"}):
                with self.assertLogs("detectors.remote_llm", level="INFO") as cm:
                    rres = rdet.analyze(
                        self.reqs,
                        DetectorContext(settings={"allow_outbound": True, "api_key_env": "REQVERIFY_REMOTE_LLM_KEY"}),
                    )
            self.assertEqual(rres.status, "ok")
            joined_logs = "\n".join(cm.output)
            self.assertNotIn("record an entry", joined_logs)

    def test_allow_x_to_verb_cross_domain(self):
        recs = [
            RequirementRecord(
                id="REQ-001",
                text="The system shall allow a technician to calibrate a sensor.",
                normalized_text="the system shall allow a technician to calibrate a sensor.",
            ),
            RequirementRecord(
                id="REQ-002",
                text="The system shall allow a calibrated sensor to stream telemetry.",
                normalized_text="the system shall allow a calibrated sensor to stream telemetry.",
            ),
        ]
        entries = [
            {
                "name": "rule_needs_produces",
                "enabled": True,
                "class": "detectors.rule_needs_produces.RuleNeedsProducesDetector",
                "version": "1.0.0",
                "settings": {"timeout_sec": 60.0},
            }
        ]
        results, merged = run_dependency_detectors(recs, entries=entries)
        self.assertEqual(results[0].status, "ok")
        pairs = {(d["source_id"], d["target_id"]) for d in merged["direct_dependencies"]}
        self.assertEqual(pairs, {("REQ-002", "REQ-001")})

    def test_core_modules_contain_no_domain_words(self):
        root = Path(__file__).resolve().parent.parent
        forbidden = ("patient", "doctor", "hospital", "insurance", "campus", "tuition", "advisor", "cart", "checkout")
        files = list((root / "detectors").glob("*.py")) + [root / "dependency_detector.py", root / "traceability_service.py"]
        for fpath in files:
            content = fpath.read_text(encoding="utf-8").lower()
            for word in forbidden:
                self.assertNotIn(word, content, f"Forbidden domain word '{word}' found in {fpath}")


if __name__ == "__main__":
    unittest.main()
