import pytest

from volplatform.contracts import payoff_binary


def pytest_collection_modifyitems(config, items):
    exe = payoff_binary()
    if exe is None or not exe.exists():
        skip = pytest.mark.skip(reason="OCaml payoff binary not built (product/ocaml/build.sh)")
        for item in items:
            if "ocaml" in item.keywords:
                item.add_marker(skip)
