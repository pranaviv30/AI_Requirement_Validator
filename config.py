"""Shared rules and settings for ReqVerify."""

import os
import yaml

def _load_app_config():
    yaml_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    return {}


_APP_CFG = _load_app_config()

MAX_REQUIREMENTS = 1000
MAX_WORDS = 30
DUPLICATE_SIMILARITY_DEFAULT = float(_APP_CFG.get("DUPLICATE_SIMILARITY_DEFAULT", 0.68))
SEMANTIC_THRESHOLD = DUPLICATE_SIMILARITY_DEFAULT
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
MAX_NLI_PAIRS = int(os.environ.get("REQVERIFY_MAX_NLI_PAIRS", _APP_CFG.get("MAX_NLI_PAIRS", 200)))
NLI_CONTRADICTION_THRESHOLD = float(_APP_CFG.get("NLI_CONTRADICTION_THRESHOLD", 0.70))
OCR_ENABLED = bool(_APP_CFG.get("ocr_enabled", True))
USE_REFERENCE_DATA = bool(_APP_CFG.get("use_reference_data", False))
USE_KNOWN_RESULTS = bool(_APP_CFG.get("use_known_results", False))
RULE_VERSION = str(_APP_CFG.get("rule_version", "2026-12-19.1"))

# Dependency Judge (Ollama - active)
DEPENDENCY_JUDGE_ENABLED = bool(_APP_CFG.get("dependency_judge_enabled", False))
DEPENDENCY_JUDGE_BACKEND = str(_APP_CFG.get("dependency_judge_backend", "ollama"))
DEPENDENCY_JUDGE_HOST = str(_APP_CFG.get("dependency_judge_host", "http://127.0.0.1:11434"))
DEPENDENCY_JUDGE_MODEL = str(_APP_CFG.get("dependency_judge_model", "qwen2.5:1.5b"))
DEPENDENCY_JUDGE_TEMPERATURE = float(_APP_CFG.get("dependency_judge_temperature", 0))
DEPENDENCY_JUDGE_MAX_TOKENS = int(_APP_CFG.get("dependency_judge_max_tokens", 200))

# Previous Transformers settings (disabled unless DEPENDENCY_JUDGE_BACKEND == "transformers")
# DEPENDENCY_JUDGE_TRANSFORMERS_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# DEPENDENCY_JUDGE_TRANSFORMERS_DTYPE = "float32"
# DEPENDENCY_JUDGE_TRANSFORMERS_DEVICE = "cpu"

# Initial admin credentials loaded from environment variables (never hard-coded)
DEVELOPMENT_USERNAME = os.environ.get("REQVERIFY_ADMIN_USER", "")
DEVELOPMENT_PASSWORD = os.environ.get("REQVERIFY_ADMIN_PASSWORD", "")

AMBIGUOUS_WORDS = {
    "fast": "Replace 'fast' with a measurable response time (e.g. '< 2 seconds').",
    "quickly": "Replace 'quickly' with a measurable response time.",
    "easy": "Define measurable usability criteria or task completion rate.",
    "efficient": "Add a measurable resource or latency target.",
    "efficiently": "Add a measurable efficiency target.",
    "simple": "Define concrete usability or interaction criteria.",
    "beautiful": "Describe concrete visual or design system standards.",
    "user-friendly": "Specify usability criteria or accessibility standards (e.g. WCAG 2.1 AA).",
    "adequate": "Specify an exact numeric limit or threshold.",
    "flexible": "Specify supported configuration parameters and variations.",
    "robust": "Specify fault tolerance and error recovery metrics.",
    "seamless": "Define exact integration protocols and latency requirements.",
    "intuitive": "Specify acceptable task completion times for first-time users.",
    "clean": "Define explicit architectural or visual styling guidelines.",
    "modern": "Specify target standards, versions, or supported browser environments.",
    "scalable": "Specify expected concurrent users and peak transaction rates.",
    "optimal": "Specify exact performance thresholds or optimization targets.",
    "appropriate": "Specify the explicit decision criteria or rules.",
    "state-of-the-art": "Specify exact algorithms, standards, or performance benchmarks.",
    "superior": "Define measurable competitive or comparative benchmarks.",
    "reliable": "Specify MTBF (Mean Time Between Failures) or uptime SLA percentage.",
    "quick": "Replace 'quick' with a measurable duration or latency bound.",
    "rapid": "Define concrete execution or response time constraints.",
    "convenient": "Define concrete operational workflows or user steps.",
    "customizable": "List specific configurable parameters and persistence behavior.",
    "transparent": "Specify what telemetry, logs, or status data must be exposed.",
    "responsive": "Define target response times across specified device screen widths.",
    "seamlessly": "Define explicit handover protocols and data synchronicity.",
    "effectively": "Specify measurable success criteria and precision metrics.",
    "gracefully": "Define concrete degradation behavior and fallback error responses.",
    "as needed": "Specify the exact triggering conditions and schedules.",
    "etc": "Replace 'etc.' with an exhaustive list of acceptable entities or actions.",
    "and/or": "Disambiguate into distinct, testable requirements or explicit conjunctions.",
    "suitable": "Define specific criteria for suitability.",
    "sufficient": "Specify exact quantitative minimums.",
    "proper": "Specify the authoritative standard or validation rule.",
    "reasonable": "Define explicit numeric upper and lower bounds.",
    "satisfactory": "Define measurable acceptance criteria.",
    "high-performance": "Specify throughput (req/sec) and 95th percentile latency.",
    "minimal": "Specify the maximum allowable resource or delay ceiling.",
    "instant": "Specify concrete response time limit in milliseconds.",
}

WEAK_MODALS = ["should", "may", "might", "could", "would", "can"]
UNRESOLVED_PRONOUNS = ["it", "they", "them", "their", "this", "these", "those"]
PLACEHOLDER_TERMS = [
    "tbd", "todo", "???", "xxx", "to be determined", "to be decided",
    "as appropriate", "as required", "later", "pending", "fixme"
]

ACTORS = {
    "student", "faculty", "admin", "administrator", "user", "users",
    "customer", "customers", "system", "application", "software", "platform",
    "website", "service", "client", "server", "operator", "agent",
    "manager", "reviewer", "auditor", "device", "scheduler",
}

FUNCTIONAL_KEYWORDS = {
    "login", "logout", "register", "signup", "apply", "approve", "reject",
    "upload", "uploads", "download", "create", "delete", "update", "submit",
    "generate", "view", "display", "displays", "show", "add", "remove",
    "edit", "search", "calculate", "send", "receive", "change", "reset",
    "save", "select", "check", "verify", "manage", "notify", "export",
    "import", "authenticate", "authorize", "validate", "process", "record",
}

NON_FUNCTIONAL_KEYWORDS = {
    "Performance": {"performance", "response", "seconds", "speed", "latency", "load", "fast", "quickly", "throughput", "bandwidth"},
    "Security": {"password", "encrypt", "authentication", "authorization", "otp", "secure", "securely", "hash", "token", "ssl", "tls", "rbac"},
    "Usability": {"interface", "ui", "accessible", "user-friendly", "usability", "beautiful", "intuitive", "navigation"},
    "Reliability": {"uptime", "availability", "recovery", "failure", "failover", "backup", "disaster", "mtbf", "fault"},
    "Scalability": {"concurrent", "users", "requests", "scalable", "scalability", "horizontal", "vertical", "cluster"},
}

OPTIONAL_OBJECT_VERBS = {
    "login", "log in", "signin", "sign in", "sign on",
    "logout", "log out", "signout", "sign out",
    "register", "start", "stop", "arrive",
    "exit", "continue", "begin", "finish", "proceed", "reboot",
}

# Rule Catalog (Penalties aligned with Thesis Table 3.2)
RULE_DEFINITIONS = {
    "AMB-01": {"name": "Ambiguity", "severity": "medium", "default_penalty": 3, "dimension": "clarity", "description": "Vague or subjective terminology without measurable bounds."},
    "AMB-02": {"name": "Weak Modal", "severity": "low", "default_penalty": 1, "dimension": "clarity", "description": "Non-mandatory modal auxiliary indicating optionality or ambiguity."},
    "AMB-03": {"name": "Unresolved Pronoun", "severity": "medium", "default_penalty": 2, "dimension": "clarity", "description": "Ambiguous pronoun reference with unclear antecedent."},
    "TBD-01": {"name": "Placeholder Term", "severity": "high", "default_penalty": 4, "dimension": "clarity", "description": "Incomplete draft marker or placeholder (TBD, TODO)."},
    "COM-01": {"name": "Missing Actor", "severity": "medium", "default_penalty": 3, "dimension": "completeness", "description": "Requirement lacks an explicit subject or initiating entity."},
    "COM-02": {"name": "Missing Action", "severity": "high", "default_penalty": 4, "dimension": "completeness", "description": "Requirement lacks an operational predicate or active verb."},
    "COM-03": {"name": "Missing Object", "severity": "medium", "default_penalty": 3, "dimension": "completeness", "description": "Transitive verb lacks a direct grammatical object."},
    "COM-04": {"name": "Incomplete Acceptance Criteria", "severity": "low", "default_penalty": 2, "dimension": "completeness", "description": "Missing operational context, boundary, or trigger condition."},
    "TST-01": {"name": "Vague Non-Functional Requirement", "severity": "high", "default_penalty": 3, "dimension": "testability", "description": "Non-functional requirement without quantifiable verification metric."},
    "TST-02": {"name": "Missing Observable Outcome", "severity": "medium", "default_penalty": 2, "dimension": "testability", "description": "Missing concrete verification result or observable state change."},
    "ATO-01": {"name": "Multiple Actions", "severity": "medium", "default_penalty": 3, "dimension": "atomicity", "description": "Compound requirement specifying multiple independent functional actions."},
    "ATO-02": {"name": "Word Limit", "severity": "low", "default_penalty": 2, "dimension": "atomicity", "description": "Requirement length exceeds recommended threshold (>30 words)."},
    "DUP-EXACT": {"name": "Exact Duplicate", "severity": "high", "default_penalty": 4, "dimension": "uniqueness", "description": "Normalized text is identical to an earlier requirement (charged to higher ID)."},
    "DUP-SEMANTIC": {"name": "Semantic Duplicate", "severity": "medium", "default_penalty": 0, "dimension": "uniqueness", "description": "Embedding similarity indicates potential duplicate requiring human review."},
    "CNF-RULE": {"name": "Conflict", "severity": "high", "default_penalty": 6, "dimension": "consistency", "description": "Direct specification rule contradiction (charged to both requirements)."},
    "CNF-NLI": {"name": "Conflict", "severity": "high", "default_penalty": 6, "dimension": "consistency", "description": "Contradiction confirmed by NLI model (charged to both requirements)."},
}

# Authoritative penalty weights and severities aligned with scoring.yaml / RULE_DEFINITIONS
PENALTY_WEIGHTS = {
    "Ambiguity": RULE_DEFINITIONS["AMB-01"]["default_penalty"],
    "Weak Modal": RULE_DEFINITIONS["AMB-02"]["default_penalty"],
    "Unresolved Pronoun": RULE_DEFINITIONS["AMB-03"]["default_penalty"],
    "Placeholder Term": RULE_DEFINITIONS["TBD-01"]["default_penalty"],
    "Missing Actor": RULE_DEFINITIONS["COM-01"]["default_penalty"],
    "Missing Action": RULE_DEFINITIONS["COM-02"]["default_penalty"],
    "Missing Object": RULE_DEFINITIONS["COM-03"]["default_penalty"],
    "Multiple Actions": RULE_DEFINITIONS["ATO-01"]["default_penalty"],
    "Word Limit": RULE_DEFINITIONS["ATO-02"]["default_penalty"],
    "Vague Non-Functional Requirement": RULE_DEFINITIONS["TST-01"]["default_penalty"],
    "Zero Target": RULE_DEFINITIONS["TST-01"]["default_penalty"],
    "Missing Observable Outcome": RULE_DEFINITIONS["TST-02"]["default_penalty"],
    "Incomplete Acceptance Criteria": RULE_DEFINITIONS["COM-04"]["default_penalty"],
    **{k: v["default_penalty"] for k, v in RULE_DEFINITIONS.items()},
}

SEVERITIES = {
    "Ambiguity": RULE_DEFINITIONS["AMB-01"]["severity"],
    "Weak Modal": RULE_DEFINITIONS["AMB-02"]["severity"],
    "Unresolved Pronoun": RULE_DEFINITIONS["AMB-03"]["severity"],
    "Placeholder Term": RULE_DEFINITIONS["TBD-01"]["severity"],
    "Missing Actor": RULE_DEFINITIONS["COM-01"]["severity"],
    "Missing Action": RULE_DEFINITIONS["COM-02"]["severity"],
    "Missing Object": RULE_DEFINITIONS["COM-03"]["severity"],
    "Multiple Actions": RULE_DEFINITIONS["ATO-01"]["severity"],
    "Word Limit": RULE_DEFINITIONS["ATO-02"]["severity"],
    "Vague Non-Functional Requirement": RULE_DEFINITIONS["TST-01"]["severity"],
    "Zero Target": RULE_DEFINITIONS["TST-01"]["severity"],
    "Missing Observable Outcome": RULE_DEFINITIONS["TST-02"]["severity"],
    "Incomplete Acceptance Criteria": RULE_DEFINITIONS["COM-04"]["severity"],
    **{k: v["severity"] for k, v in RULE_DEFINITIONS.items()},
}


def load_scoring_config():
    """Load scoring dimensions and weights from scoring.yaml."""
    yaml_path = os.path.join(os.path.dirname(__file__), "scoring.yaml")
    if os.path.exists(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception:
            pass
    # Fallback structure
    return {
        "dimensions": {
            "clarity": {"weight": 0.20, "name": "Clarity", "rules": ["AMB-01", "AMB-02", "AMB-03", "TBD-01"]},
            "completeness": {"weight": 0.25, "name": "Completeness", "rules": ["COM-01", "COM-02", "COM-03", "COM-04"]},
            "testability": {"weight": 0.20, "name": "Testability", "rules": ["TST-01", "TST-02"]},
            "atomicity": {"weight": 0.10, "name": "Atomicity", "rules": ["ATO-01", "ATO-02"]},
            "uniqueness": {"weight": 0.10, "name": "Uniqueness", "rules": ["DUP-EXACT", "DUP-SEMANTIC"]},
            "consistency": {"weight": 0.15, "name": "Consistency", "rules": ["CNF-RULE", "CNF-NLI"]},
        },
        "penalties": {k: v["default_penalty"] for k, v in RULE_DEFINITIONS.items()},
        "grades": {"A": 90.0, "B": 80.0, "C": 70.0, "D": 60.0, "F": 0.0},
    }
