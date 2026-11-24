"""Shared rules and settings for ReqVerify."""

import os
import yaml

MAX_REQUIREMENTS = 1000
MAX_WORDS = 30
SEMANTIC_THRESHOLD = 0.85
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

# Default seed credentials (hashed on first launch in database.py / auth_service.py)
DEVELOPMENT_USERNAME = "student"
DEVELOPMENT_PASSWORD = "student@123"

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
    "login", "logout", "register", "start", "stop", "arrive",
    "exit", "continue", "begin", "finish", "proceed", "reboot",
}

# Rule Catalog
RULE_DEFINITIONS = {
    "AMB-01": {"name": "Ambiguity", "severity": "medium", "default_penalty": 15, "dimension": "clarity", "description": "Vague or subjective terminology without measurable bounds."},
    "AMB-02": {"name": "Weak Modal", "severity": "low", "default_penalty": 5, "dimension": "clarity", "description": "Non-mandatory modal auxiliary indicating optionality or ambiguity."},
    "AMB-03": {"name": "Unresolved Pronoun", "severity": "medium", "default_penalty": 10, "dimension": "clarity", "description": "Ambiguous pronoun reference with unclear antecedent."},
    "TBD-01": {"name": "Placeholder Term", "severity": "high", "default_penalty": 20, "dimension": "clarity", "description": "Incomplete draft marker or placeholder (TBD, TODO)."},
    "COM-01": {"name": "Missing Actor", "severity": "medium", "default_penalty": 20, "dimension": "completeness", "description": "Requirement lacks an explicit subject or initiating entity."},
    "COM-02": {"name": "Missing Action", "severity": "high", "default_penalty": 25, "dimension": "completeness", "description": "Requirement lacks an operational predicate or active verb."},
    "COM-03": {"name": "Missing Object", "severity": "medium", "default_penalty": 15, "dimension": "completeness", "description": "Transitive verb lacks a direct grammatical object."},
    "COM-04": {"name": "Incomplete Acceptance Criteria", "severity": "low", "default_penalty": 10, "dimension": "completeness", "description": "Missing operational context, boundary, or trigger condition."},
    "TST-01": {"name": "Unmeasurable NFR", "severity": "high", "default_penalty": 20, "dimension": "testability", "description": "Non-functional requirement without quantifiable verification metric."},
    "TST-02": {"name": "Missing Observable Outcome", "severity": "medium", "default_penalty": 10, "dimension": "testability", "description": "Missing concrete verification result or observable state change."},
    "ATO-01": {"name": "Multiple Actions", "severity": "medium", "default_penalty": 20, "dimension": "atomicity", "description": "Compound requirement specifying multiple independent functional actions."},
    "ATO-02": {"name": "Word Limit Exceeded", "severity": "low", "default_penalty": 10, "dimension": "atomicity", "description": "Requirement length exceeds recommended threshold (>30 words)."},
    "DUP-EXACT": {"name": "Exact Duplicate", "severity": "high", "default_penalty": 40, "dimension": "uniqueness", "description": "Normalized text is identical to another requirement."},
    "DUP-SEMANTIC": {"name": "Semantic Duplicate", "severity": "medium", "default_penalty": 25, "dimension": "uniqueness", "description": "Embedding cosine similarity exceeds configured threshold."},
    "CNF-RULE": {"name": "Rule Conflict", "severity": "high", "default_penalty": 30, "dimension": "consistency", "description": "Direct specification rule or numerical constraint contradiction."},
    "CNF-NLI": {"name": "NLI Semantic Conflict", "severity": "high", "default_penalty": 35, "dimension": "consistency", "description": "High contradiction probability verified by cross-encoder NLI model."},
}

# Backward compatible penalty weights and severities by rule name and ID
PENALTY_WEIGHTS = {
    "Ambiguity": 3,
    "Weak Modal": 1,
    "Unresolved Pronoun": 2,
    "Placeholder Term": 4,
    "Missing Actor": 3,
    "Missing Action": 4,
    "Missing Object": 3,
    "Multiple Actions": 3,
    "Word Limit": 2,
    "Vague Non-Functional Requirement": 3,
    "Incomplete Acceptance Criteria": 2,
    **{k: v["default_penalty"] for k, v in RULE_DEFINITIONS.items()},
}

SEVERITIES = {
    "Ambiguity": "medium",
    "Weak Modal": "low",
    "Unresolved Pronoun": "medium",
    "Placeholder Term": "high",
    "Missing Actor": "medium",
    "Missing Action": "high",
    "Missing Object": "medium",
    "Multiple Actions": "medium",
    "Word Limit": "low",
    "Vague Non-Functional Requirement": "medium",
    "Incomplete Acceptance Criteria": "low",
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
