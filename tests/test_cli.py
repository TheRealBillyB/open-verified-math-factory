from __future__ import annotations

from mathfactory.cli import main
from mathfactory.seeding import derive_seed


def test_seed_derivation_is_stable_and_scoped() -> None:
    first = derive_seed(7, "generator-a", 3)
    assert first == derive_seed(7, "generator-a", 3)
    assert first != derive_seed(7, "generator-b", 3)
    assert first != derive_seed(7, "generator-a", 4)
    assert 0 <= first < (1 << 63)


def test_cli_list_plugins(capsys) -> None:
    assert main(["list-plugins"]) == 0
    output = capsys.readouterr().out
    assert "msc15_linear_system_v1" in output
    assert "msc15_linear_system_verifier_v1" in output
