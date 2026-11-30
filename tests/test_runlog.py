"""Run logs are written beside the outputs and are not replaced."""

import importlib.util
from pathlib import Path

from tankextract.cli import main
from tankextract.runlog import RunLog, allocate_log_path


def _gui_entry():
    path = Path(__file__).resolve().parents[1] / "packaging" / "windows" / "gui_entry.py"
    spec = importlib.util.spec_from_file_location("tankextract_gui_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _only_log(directory: Path) -> Path:
    logs = list(directory.glob("提取日志_*.txt"))
    assert len(logs) == 1, logs
    return logs[0]


def test_log_is_flushed_before_the_run_ends(tmp_path):
    with RunLog(tmp_path, ["tankextract", "--output", str(tmp_path)]) as record:
        print("正在读取瓦片", flush=True)
        partial = record.path.read_text(encoding="utf-8")
        assert "正在读取瓦片" in partial
        assert "开始时间:" in partial
        assert "命令:" in partial
        record.exit_code = 0
    text = record.path.read_text(encoding="utf-8")
    assert "结束时间:" in text
    assert "退出码: 0" in text
    assert f"日志文件: {record.path}" in text


def test_a_second_run_keeps_the_earlier_log(tmp_path):
    first = allocate_log_path(tmp_path, "20261130_102200")
    second = allocate_log_path(tmp_path, "20261130_102200")
    assert first.name == "提取日志_20261130_102200.txt"
    assert second.name == "提取日志_20261130_102200_2.txt"
    first.write_text("第一次\n", encoding="utf-8")
    assert first.read_text(encoding="utf-8") == "第一次\n"


def test_cli_log_records_a_run_that_finds_no_tanks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("tankextract.cli.run", lambda *_a, **_k: [])
    output = tmp_path / "输出"
    code = main(["--input", str(tmp_path), "--output", str(output), "--no-blender"])
    assert code == 0
    text = _only_log(output).read_text(encoding="utf-8")
    assert "--no-blender" in text
    assert str(output) in text
    assert "没有检测到圆罐" in text
    assert "退出码: 0" in text
    assert "日志文件:" in text
    captured = capsys.readouterr()
    assert "日志文件:" in captured.out


def test_cli_log_records_a_failed_export(tmp_path, monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError("Blender 导出失败")

    monkeypatch.setattr("tankextract.cli.run", fail)
    output = tmp_path / "输出"
    code = main(["--input", str(tmp_path), "--output", str(output)])
    assert code == 1
    text = _only_log(output).read_text(encoding="utf-8")
    assert "错误: Blender 导出失败" in text
    assert "退出码: 1" in text
    assert text.startswith("开始时间:")


def test_gui_launch_failure_writes_a_separate_log(tmp_path):
    kept = tmp_path / "提取日志_20261130_102200.txt"
    kept.write_text("不要覆盖\n", encoding="utf-8")
    path = _gui_entry().write_launch_log(
        tmp_path, ["tankextract.exe", "--output", str(tmp_path)], "无法启动：找不到程序", stamp="20261130_102200",
    )
    assert path != kept
    assert kept.read_text(encoding="utf-8") == "不要覆盖\n"
    text = path.read_text(encoding="utf-8")
    assert path.name.startswith("提取日志_")
    assert "无法启动：找不到程序" in text
    assert "tankextract.exe" in text
    assert "退出码: 1" in text
    assert f"日志文件: {path}" in text
