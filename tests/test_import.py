import importlib


def test_package_imports() -> None:
    module = importlib.import_module("conditional_misaligment")
    assert module.__name__ == "conditional_misaligment"
