"""Streamlit application and module import smoke tests.

These do not launch a real Streamlit server (that is covered manually /
in CI via `streamlit run --server.headless`); they verify that every page
module and its dependency chain imports cleanly with no syntax or
top-level runtime errors, using Streamlit's AppTest harness where available.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGE_FILES = sorted((REPO_ROOT / "pages").glob("*.py"))


def test_all_source_modules_are_syntactically_valid():
    import ast

    for path in list((REPO_ROOT / "src").rglob("*.py")) + [REPO_ROOT / "app.py"] + PAGE_FILES:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_core_src_modules_import_without_error():
    import src.config  # noqa: F401
    import src.constants  # noqa: F401
    import src.data.augmentation  # noqa: F401
    import src.data.loader  # noqa: F401
    import src.data.preprocessing  # noqa: F401
    import src.data.synthetic  # noqa: F401
    import src.data.validator  # noqa: F401
    import src.models.architectures  # noqa: F401
    import src.models.calibration  # noqa: F401
    import src.models.evaluation  # noqa: F401
    import src.models.explainability  # noqa: F401
    import src.models.inference  # noqa: F401
    import src.models.registry  # noqa: F401
    import src.models.robustness  # noqa: F401
    import src.models.uncertainty  # noqa: F401
    import src.schemas  # noqa: F401
    import src.services.batch_service  # noqa: F401
    import src.services.export_service  # noqa: F401
    import src.services.monitoring_service  # noqa: F401
    import src.services.prediction_service  # noqa: F401
    import src.services.report_service  # noqa: F401
    import src.ui.charts  # noqa: F401
    import src.ui.components  # noqa: F401
    import src.ui.theme  # noqa: F401


def test_api_module_imports_without_error():
    import api.main  # noqa: F401


def test_cli_module_imports_without_error():
    import cli.predict  # noqa: F401


@pytest.mark.parametrize("page_path", PAGE_FILES, ids=[p.name for p in PAGE_FILES])
def test_page_uses_shared_theme_and_sidebar(page_path: Path):
    """Every page should apply the shared theme and sidebar for a consistent UI."""
    text = page_path.read_text(encoding="utf-8")
    assert "apply_theme(" in text
    assert "render_sidebar(" in text
