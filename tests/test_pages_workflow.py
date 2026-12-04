"""The Pages deploy must wait until its uploaded artifact is listed before deploying.

deploy-pages looks the artifact up once, right after the upload; GitHub's listing can lag, which
failed three deploys on 2026-12-03 with "No artifacts named github-pages were found".
"""
import re
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "pages.yml"


def test_wait_step_sits_between_upload_and_deploy():
    text = WORKFLOW.read_text()
    upload = text.index("actions/upload-pages-artifact")
    wait = text.index("name: Wait until the uploaded artifact is listed")
    deploy = text.index("actions/deploy-pages")
    assert upload < wait < deploy
    assert "actions/runs/$GITHUB_RUN_ID/artifacts?name=github-pages" in text


def test_workflow_can_read_its_own_artifacts():
    assert re.search(r"^\s*actions:\s*read\s*$", WORKFLOW.read_text(), re.M)
