import pytest

from analyst.cli import main


def test_top_level_help_renders_all_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "trap-variance" in output
    assert "scorecard" in output
    assert "heldout-eval" in output
    assert "heldout-scorecard" in output
    assert "gen-heldout-data" in output
    assert "predictive-benchmark" in output
    assert "export-report" in output


def test_generate_heldout_data_command(tmp_path, capsys):
    output = tmp_path / "heldout"

    result = main(["gen-heldout-data", "--out", str(output), "--seed", "123"])

    assert result == 0
    assert len(list(output.glob("*.csv"))) == 6
    assert (tmp_path / "heldout.metadata.json").exists()
    assert "6 held-out tables" in capsys.readouterr().out


def test_ask_explains_setup_problems_without_a_traceback(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ANALYST_SANDBOX", "subprocess")
    monkeypatch.setenv("ANALYST_LLM_PROVIDER", "replay")
    assert main(["ask", "how many?", "--data", str(tmp_path), "--no-memory"]) == 1
    assert "error: No CSV files" in capsys.readouterr().err


def test_json_output_keeps_caveats_when_exported_as_a_report(tmp_path, capsys, monkeypatch):
    import json

    data = tmp_path / "data"
    data.mkdir()
    (data / "t.csv").write_text("a\n1\n2\n")
    code = "```python\nimport json\njson.dump({'answer': '2 rows'}, open('result.json', 'w'))\n```"
    script = tmp_path / "script.json"
    script.write_text(json.dumps({
        "planner": [{"text": '{"tasks": [{"id": "t1", "goal": "count"}]}'}],
        "executor": [{"text": code}],
        "validator": [{"text": '{"claims": [{"task_id": "t1", "claim": "2 rows", '
                               '"verdict": "caveat", "note": "tiny sample"}]}'}],
    }))
    monkeypatch.setenv("ANALYST_SANDBOX", "subprocess")
    monkeypatch.setenv("ANALYST_LLM_PROVIDER", "replay")
    monkeypatch.setenv("ANALYST_CASSETTE_SCRIPT", str(script))

    monkeypatch.setenv("ANALYST_RUNS_DIR", str(tmp_path / "runs"))
    ask = ["ask", "how many rows?", "--data", str(data), "--no-memory"]

    assert main(ask) == 0  # the readable form also saves the run, where configured
    assert str(tmp_path / "runs" / "last_run.json") in capsys.readouterr().out
    assert json.loads((tmp_path / "runs" / "last_run.json").read_text())["claims"]

    assert main([*ask, "--json"]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["claims"][0]["note"] == "tiny sample"

    saved, report = tmp_path / "run.json", tmp_path / "report.json"
    saved.write_text(json.dumps(state))
    assert main(["export-report", str(saved), "--out", str(report)]) == 0
    assert json.loads(report.read_text())["claims"][0]["verdict"] == "caveat"
