import json
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "src.cli", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture()
def photo_file(tmp_path, photo_and_corners):
    photo, _ = photo_and_corners
    path = tmp_path / "photo.png"
    cv2.imwrite(str(path), photo)
    return path


def test_cli_scan(tmp_path, photo_file):
    out = tmp_path / "scan.png"
    result = run_cli("scan", str(photo_file), "--output", str(out), "--mode", "bw")
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout.split("Saved scan")[0])
    assert summary["detected"] is True
    assert out.exists()


def test_cli_scan_missing_file(tmp_path):
    result = run_cli("scan", str(tmp_path / "nope.png"))
    assert result.returncode == 1


def test_cli_batch(tmp_path, photo_file):
    out_dir = tmp_path / "scans"
    result = run_cli("batch", str(tmp_path), "--output-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    assert (out_dir / "photo_scan.png").exists()


def test_cli_demo(tmp_path):
    result = run_cli("demo", "--output-dir", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "demo_photo.png").exists()
    assert (tmp_path / "demo_scan.png").exists()
