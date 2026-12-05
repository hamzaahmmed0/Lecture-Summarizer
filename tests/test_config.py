import pytest

from lecture_qa.config import load_config
from lecture_qa.registry import Registry


def test_default_config_loads():
    cfg = load_config()
    assert cfg.summarizer.name == "textrank"
    assert cfg.retriever.top_k == 5
    assert cfg.qa.max_seq_len == 384


def test_unknown_key_is_an_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("retriever:\n  name: bm25\n  top_kk: 5\n")
    with pytest.raises(TypeError):
        load_config(bad)


def test_registry_lookup_and_helpful_error():
    reg = Registry("thing")

    @reg.register("a")
    def a():
        return 1

    assert reg.get("a")() == 1
    with pytest.raises(KeyError, match="Available"):
        reg.get("b")
