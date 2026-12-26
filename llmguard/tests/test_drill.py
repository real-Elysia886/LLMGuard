import json

from click.testing import CliRunner

from llmguard.cli import main


def test_drill_is_replayable_and_renders(tmp_path):
    raw = tmp_path / "drill.json"
    result = CliRunner().invoke(
        main, ["drill", "--workers", "2", "--rounds", "2", "--output", str(raw)]
    )
    assert result.exit_code == 0, result.output
    checked = CliRunner().invoke(main, ["verify", str(raw)])
    assert checked.exit_code == 0, checked.output
    html = tmp_path / "drill.html"
    rendered = CliRunner().invoke(main, ["report", "--input", str(raw), "--output", str(html)])
    assert rendered.exit_code == 0, rendered.output
    assert "事务中断与并发演练" in html.read_text(encoding="utf8")
    assert json.loads(raw.read_text(encoding="utf8"))["race"]["duplicates"] == 3
