from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

EXPECTED_ENV_VARS = [
    "RAS_MODE",
    "RAS_MODEL_ROUTER",
    "RAS_MODEL_AGENT",
    "RAS_BASE_URL",
    "RAS_API_KEY",
    "RAS_MAX_STEPS",
    "RAS_MAX_TOKENS",
    "RAS_MAX_CONTEXT_TOKENS",
    "RAS_MAX_WALL_SECONDS",
    "RAS_MAX_COST_USD",
    "RAS_APPROVAL_THRESHOLD_CENTS",
    "RAS_MAX_REFUND_CENTS",
    "RAS_MAX_RUN_REFUND_CENTS",
    "RAS_WRITES_PER_RUN",
    "RAS_WRITE_RATE_LIMIT_PER_MIN",
    "RAS_APPROVAL_TTL_SECONDS",
    "RAS_WRITES_DISABLED",
    "RAS_LEDGER_PENDING_TTL_SECONDS",
    "RAS_DB_PATH",
    "RAS_TRACE_DIR",
    "RAS_COMMERCE_URL",
    "RAS_COMMERCE_DB",
    "RAS_RECORD_FIXTURES",
]


def test_env_example_lists_every_ras_variable_without_secrets() -> None:
    for path in (ROOT / ".env.example", ROOT / "infra" / "docker" / ".env.example"):
        text = path.read_text()
        for key in EXPECTED_ENV_VARS:
            assert f"{key}=" in text
        assert "sk-" not in text
        assert "RAS_API_KEY=\n" in text or text.rstrip().endswith("RAS_API_KEY=")
        assert "RAS_MODE=scripted" in text
        assert "RAS_MAX_STEPS=12" in text
        assert "RAS_WRITES_DISABLED=false" in text


def test_docker_and_compose_packaging_files_exist() -> None:
    for name in (
        "commerce-mock.Dockerfile",
        "agent-runtime.Dockerfile",
        "evals.Dockerfile",
    ):
        dockerfile = ROOT / "infra" / "docker" / name
        assert dockerfile.exists()
        text = dockerfile.read_text()
        assert "FROM python:3.13-slim" in text
        assert "uv sync --all-packages --frozen --no-dev" in text
    compose = (ROOT / "infra" / "docker" / "compose.yaml").read_text()
    for service in ("commerce-mock:", "agent-runtime:", "evals:"):
        assert service in compose
    assert "healthcheck:" in compose
    assert "COMPOSE_COMMERCE_PORT" in compose
    assert ":8001" in compose
    assert (ROOT / ".dockerignore").exists()


def test_readme_and_demo_script_cover_required_artifact() -> None:
    readme = (ROOT / "README.md").read_text()
    assert "```mermaid" in readme
    assert "Failure to box map" in readme
    assert "just bootstrap" in readme
    assert "just demo" in readme
    assert "pass^5" in readme
    assert "routed_without_agent" in readme
    assert "RAS_MODE=live" in readme
    assert "trace-viewer.svg" in readme
    assert "just trace-view" in readme
    assert (ROOT / "docs" / "assets" / "trace-viewer.svg").exists()
    demo_script = (ROOT / "docs" / "demo-script.md").read_text()
    assert "just demo" in demo_script
    assert "just evals" in demo_script
    assert "just demo-route" in demo_script
    assert "just trace-view" in demo_script


def test_justfile_has_demo_and_compose_recipes() -> None:
    justfile = (ROOT / "justfile").read_text()
    for recipe in (
        "bootstrap:",
        "test:",
        "lint:",
        "evals",
        "demo:",
        "up:",
        "down:",
        "trace-view",
        "demo-route:",
    ):
        assert recipe in justfile
    assert "scripts/demo.py" in justfile
    demo = (ROOT / "scripts" / "demo.py").read_text()
    assert "docker" in demo
    assert "Stop:" in demo
    assert "Turn " in demo
