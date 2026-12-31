from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_release_license_files_and_metadata() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["version"] == "1.0.0"
    assert project["license"] == "Apache-2.0"
    assert project["authors"] == [{"name": "TheRealBillyB"}]
    assert set(project["license-files"]) == {"LICENSE", "LICENSE-DATA", "NOTICE"}
    classifiers = set(project["classifiers"])
    assert "Private :: Do Not Upload" not in classifiers
    assert "Development Status :: 5 - Production/Stable" in classifiers

    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Version 2.0, January 2004" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    data_license = (ROOT / "LICENSE-DATA").read_text(encoding="utf-8")
    assert "CC BY 4.0" in data_license
    assert "creativecommons.org/licenses/by/4.0/legalcode" in data_license
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Copyright 2026 TheRealBillyB" in notice


def test_readme_and_licensing_doc_reflect_adopted_licenses() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Apache License 2.0" in readme
    assert "Creative Commons Attribution 4.0" in readme
    assert "TheRealBillyB" in readme
    licensing = (ROOT / "docs" / "LICENSING.md").read_text(encoding="utf-8")
    assert "Pillow" in licensing
    assert "MIT-CMU" in licensing
    assert "CC-BY-4.0" in licensing
