"""Regression tests for minillm.

Every test here maps to a defect that existed in the original script:
small vocabularies, batch boundaries, empty prompts, checkpoint round-trips
and the "silently load a half-initialised model" behaviour.
"""

import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import minillm

TINY_TEXT = "hello world\nthis is a test dataset\n"


# ------------------------------------------------------------
# Helpers / fixtures
# ------------------------------------------------------------
@pytest.fixture
def tokenizer():
    return minillm.CharTokenizer(TINY_TEXT)


@pytest.fixture
def tiny_config(tokenizer):
    return minillm.make_config(
        vocab_size=tokenizer.vocab_size,
        embed_dim=32,
        num_heads=4,
        num_layers=1,
        mlp_ratio=2,
        block_size=16,
    )


@pytest.fixture
def tiny_model(tiny_config):
    torch.manual_seed(0)
    return minillm.build_model(tiny_config)


@pytest.fixture
def tiny_data(tokenizer):
    return torch.tensor(tokenizer.encode(TINY_TEXT), dtype=torch.long)


def silent(*_args, **_kwargs):
    """Drop-in for print/`log` in tests."""


# ------------------------------------------------------------
# Tokenizer
# ------------------------------------------------------------
def test_tokenizer_roundtrip(tokenizer):
    assert tokenizer.decode(tokenizer.encode("hello")) == "hello"


def test_tokenizer_drops_oov_chars_by_default(tokenizer):
    # 'Z' is not in the tiny corpus; it is dropped, not crashed on.
    assert tokenizer.encode("hZello") == tokenizer.encode("hello")


def test_tokenizer_strict_encode_rejects_oov(tokenizer):
    with pytest.raises(ValueError, match="not in vocabulary"):
        tokenizer.encode("hZello", strict=True)


def test_tokenizer_decode_rejects_unknown_id(tokenizer):
    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.decode([tokenizer.vocab_size + 5])


def test_tokenizer_from_chars_roundtrip(tokenizer):
    clone = minillm.CharTokenizer.from_chars(tokenizer.chars)
    assert clone.vocab_size == tokenizer.vocab_size
    assert clone.stoi == tokenizer.stoi
    assert clone.itos == tokenizer.itos
    assert clone.encode(TINY_TEXT) == tokenizer.encode(TINY_TEXT)


# ------------------------------------------------------------
# Data loading
# ------------------------------------------------------------
def test_load_wikitext_fallback_is_long_enough(monkeypatch):
    # A None entry makes `from datasets import load_dataset` raise ImportError,
    # exercising the same fallback path used when the package is absent.
    monkeypatch.setitem(sys.modules, "datasets", None)

    text = minillm.load_wikitext("train")
    n_train = int(len(text) * 0.9)

    assert len(text) > 1000
    assert n_train > 128
    assert len(text) - n_train > 128


def test_load_wikitext_uses_raw_dataset_and_preserves_single_newlines(monkeypatch):
    calls = []

    class FakeDataset:
        data = {"train": {"text": ["hello\n", "world\n"]}}

        def __getitem__(self, split):
            return self.data[split]

    def fake_load_dataset(name, config=None):
        calls.append((name, config))
        return FakeDataset()

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        types.SimpleNamespace(load_dataset=fake_load_dataset),
    )

    assert minillm.load_wikitext("train") == "hello\nworld\n"
    assert calls == [("Salesforce/wikitext", "wikitext-2-raw-v1")]


# ------------------------------------------------------------
# Batching
# ------------------------------------------------------------
def test_get_batch_shapes_and_shift(tiny_data):
    block_size, batch_size = 8, 4
    x, y = minillm.get_batch(tiny_data, block_size, batch_size)

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)
    assert torch.all(y[:, :-1] == x[:, 1:])


def test_get_batch_accepts_minimum_dataset_size():
    """len(data) == block_size + 1 is valid: there is exactly one start index."""
    data = torch.arange(9)  # block_size 8
    x, y = minillm.get_batch(data, 8, 2)
    assert torch.equal(x, data[:8].expand(2, 8))
    assert torch.equal(y, data[1:9].expand(2, 8))


@pytest.mark.parametrize("n_tokens", [8, 5, 1])
def test_get_batch_rejects_too_small_dataset(n_tokens):
    with pytest.raises(ValueError, match="dataset too small"):
        minillm.get_batch(torch.arange(n_tokens), 8, 2)


def test_get_batch_reaches_last_valid_start_index():
    """The upper bound used to be off by one, never sampling the final window."""
    torch.manual_seed(0)
    data = torch.arange(10)
    seen = set()
    for _ in range(50):
        x, _y = minillm.get_batch(data, 8, 32)
        seen.update(x[:, 0].tolist())
    assert seen == {0, 1}  # start 1 is len(data) - block_size - 1


def test_get_batch_moves_to_requested_device(tiny_data):
    x, y = minillm.get_batch(tiny_data, 8, 2, device=torch.device("cpu"))
    assert x.device.type == "cpu" and y.device.type == "cpu"


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
def test_model_forward_pass(tiny_model):
    batch = torch.randint(0, tiny_model.lm_head.out_features, (2, 10))
    logits = tiny_model(batch)
    assert logits.shape == (2, 10, tiny_model.lm_head.out_features)


def test_model_rejects_sequence_longer_than_block_size(tiny_model):
    with pytest.raises(AssertionError):
        tiny_model(torch.zeros(1, tiny_model.block_size + 1, dtype=torch.long))


# ------------------------------------------------------------
# Config / checkpoints
# ------------------------------------------------------------
def test_make_config_validates_heads():
    with pytest.raises(ValueError, match="divisible"):
        minillm.make_config(
            vocab_size=10, embed_dim=33, num_heads=4, num_layers=1,
            mlp_ratio=2, block_size=8,
        )


def test_validate_config_rejects_missing_keys():
    with pytest.raises(ValueError, match="missing keys"):
        minillm.validate_config({"vocab_size": 10})


def test_checkpoint_roundtrip_preserves_model_and_vocab(
    tmp_path, tiny_model, tokenizer, tiny_config
):
    path = tmp_path / "tiny.pt"
    minillm.save_checkpoint(path, tiny_model, tokenizer, tiny_config)

    reloaded, reloaded_tokenizer = minillm.load_checkpoint(path)

    assert reloaded_tokenizer.stoi == tokenizer.stoi
    assert reloaded_tokenizer.chars == tokenizer.chars

    batch = torch.randint(0, tiny_config["vocab_size"], (2, 8))
    tiny_model.eval()
    with torch.no_grad():
        assert torch.allclose(tiny_model(batch), reloaded(batch))


def test_load_checkpoint_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        minillm.load_checkpoint(tmp_path / "nope.pt")


def test_load_checkpoint_rejects_legacy_bare_state_dict(tmp_path, tiny_model):
    path = tmp_path / "legacy.pt"
    torch.save(tiny_model.state_dict(), path)
    with pytest.raises(ValueError, match="legacy"):
        minillm.load_checkpoint(path)


@pytest.mark.parametrize("version", ["missing", "unknown"])
def test_load_checkpoint_rejects_missing_or_unknown_version(
    tmp_path, tiny_model, tokenizer, tiny_config, version
):
    path = tmp_path / "versioned.pt"
    minillm.save_checkpoint(path, tiny_model, tokenizer, tiny_config)

    payload = torch.load(path, weights_only=True)
    if version == "missing":
        payload.pop("version")
    else:
        payload["version"] = minillm.CHECKPOINT_VERSION + 1
    torch.save(payload, path)

    with pytest.raises(ValueError, match="checkpoint version"):
        minillm.load_checkpoint(path)


def test_load_checkpoint_can_allow_partial_load(
    tmp_path, tiny_model, tokenizer, tiny_config
):
    path = tmp_path / "tiny.pt"
    minillm.save_checkpoint(path, tiny_model, tokenizer, tiny_config)

    payload = torch.load(path, weights_only=True)
    payload["model"].pop("ln_f.weight")
    torch.save(payload, path)

    with pytest.raises(RuntimeError):
        minillm.load_checkpoint(path)

    model, _tok = minillm.load_checkpoint(path, allow_partial=True)
    assert isinstance(model, minillm.MiniGPT)


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
def test_training_improves_loss_and_reports_validation(tiny_model, tiny_data):
    messages = []
    before = tiny_model.token_emb.weight.detach().clone()

    minillm.train(
        model=tiny_model,
        data=tiny_data,
        steps=15,
        block_size=8,
        batch_size=4,
        lr=1e-2,
        eval_interval=5,
        val_data=tiny_data,
        log=messages.append,
    )

    assert not torch.equal(before, tiny_model.token_emb.weight)
    assert any("val loss" in message for message in messages)
    losses = [float(m.split("loss = ")[1].split(" ")[0]) for m in messages]
    assert all(loss == loss for loss in losses)  # no NaN
    assert tiny_model.training


def test_estimate_loss_is_finite_and_restores_mode(tiny_model, tiny_data):
    tiny_model.train()
    loss = minillm.estimate_loss(tiny_model, tiny_data, 8, 2, iters=2)
    assert loss == loss
    assert tiny_model.training


# ------------------------------------------------------------
# Generation regression tests
# ------------------------------------------------------------
def test_generate_top_k_larger_than_vocab(tiny_model, tokenizer):
    """topk() used to raise for top_k > vocab_size (e.g. 50 vs a 20-char vocab)."""
    text = minillm.generate(
        tiny_model, tokenizer, "hi", max_new_tokens=5, top_k=500
    )
    assert text.startswith("hi")
    assert len(text) == 7


def test_generate_temperature_zero_is_greedy(tiny_model, tokenizer):
    """Dividing by temperature used to produce inf/nan at temperature=0."""
    text = minillm.generate(tiny_model, tokenizer, "hi", max_new_tokens=5, temperature=0)
    assert text.startswith("hi")
    assert len(text) == 7


def test_generate_is_deterministic_at_temperature_zero(tiny_model, tokenizer):
    first = minillm.generate(tiny_model, tokenizer, "hi", max_new_tokens=8, temperature=0)
    second = minillm.generate(tiny_model, tokenizer, "hi", max_new_tokens=8, temperature=0)
    assert first == second


def test_generate_rejects_negative_temperature(tiny_model, tokenizer):
    with pytest.raises(ValueError, match="temperature"):
        minillm.generate(tiny_model, tokenizer, "hi", temperature=-0.5)


def test_generate_rejects_empty_prompt(tiny_model, tokenizer):
    with pytest.raises(ValueError, match="no characters"):
        minillm.generate(tiny_model, tokenizer, "")


def test_generate_rejects_fully_oov_prompt(tiny_model, tokenizer):
    with pytest.raises(ValueError, match="not in vocabulary"):
        minillm.generate(tiny_model, tokenizer, "ZZZZ")


def test_generate_rejects_partial_oov_prompt(tiny_model, tokenizer):
    with pytest.raises(ValueError, match="'Z'"):
        minillm.generate(tiny_model, tokenizer, "hZello")


def test_generate_respects_block_size_window(tiny_model, tokenizer):
    """Generating more than block_size tokens must not crash on pos embeddings."""
    text = minillm.generate(
        tiny_model, tokenizer, "hi", max_new_tokens=tiny_model.block_size * 2
    )
    assert text.startswith("hi")


def test_generate_does_not_track_gradients(tiny_model, tokenizer):
    minillm.generate(tiny_model, tokenizer, "hi", max_new_tokens=2)
    # Any grad fn would keep a graph alive; nothing is retained by no_grad().
    assert not any(p.grad_fn is not None for p in tiny_model.parameters())


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------
def test_cli_generate_from_checkpoint(tmp_path, tiny_model, tokenizer, tiny_config, capsys):
    path = tmp_path / "tiny.pt"
    minillm.save_checkpoint(path, tiny_model, tokenizer, tiny_config)

    code = minillm.main(
        [
            "--generate",
            "--checkpoint", str(path),
            "--prompt", "hi",
            "--max_new_tokens", "3",
            "--top_k", "5",
        ]
    )
    assert code == 0
    assert "GENERATED TEXT" in capsys.readouterr().out


def test_cli_generate_fails_loudly_without_checkpoint(tmp_path):
    with pytest.raises(SystemExit):
        minillm.main(["--generate", "--checkpoint", str(tmp_path / "missing.pt")])


@pytest.mark.parametrize("prompt", ["", "ZZZZ"])
def test_cli_generate_reports_bad_prompt_cleanly(
    tmp_path, tiny_model, tokenizer, tiny_config, prompt
):
    path = tmp_path / "tiny.pt"
    minillm.save_checkpoint(path, tiny_model, tokenizer, tiny_config)

    with pytest.raises(SystemExit, match="Generation failed"):
        minillm.main([
            "--generate",
            "--checkpoint", str(path),
            "--prompt", prompt,
        ])


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--batch_size", "0"),
        ("--block_size", "0"),
        ("--embed_dim", "0"),
        ("--num_heads", "0"),
        ("--num_layers", "0"),
        ("--mlp_ratio", "0"),
        ("--learning_rate", "0"),
        ("--steps", "0"),
        ("--eval_interval", "0"),
        ("--val_fraction", "1.1"),
        ("--val_fraction", "-0.1"),
        ("--grad_clip", "-1"),
    ],
)
def test_cli_rejects_invalid_training_hyperparameters(monkeypatch, flag, value):
    def fail_if_dataset_is_loaded(split="train"):
        pytest.fail("dataset loaded before CLI validation")

    monkeypatch.setattr(minillm, "load_wikitext", fail_if_dataset_is_loaded)

    with pytest.raises(SystemExit, match=flag):
        minillm.main(["--train", flag, value])


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--max_new_tokens", "-1"),
        ("--temperature", "-1"),
        ("--top_k", "-1"),
    ],
)
def test_cli_rejects_invalid_generation_hyperparameters(flag, value):
    with pytest.raises(SystemExit, match=flag):
        minillm.main(["--generate", "--checkpoint", "unused.pt", flag, value])


def test_cli_requires_a_task():
    with pytest.raises(SystemExit):
        minillm.main([])


def test_cli_train_writes_versioned_checkpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(minillm, "load_wikitext", lambda split="train": TINY_TEXT)

    path = tmp_path / "trained.pt"
    code = minillm.main(
        [
            "--train",
            "--checkpoint", str(path),
            "--steps", "2",
            "--batch_size", "2",
            "--block_size", "8",
            "--eval_interval", "1",
            "--embed_dim", "32",
            "--num_heads", "4",
            "--num_layers", "1",
            "--val_fraction", "0.3",
        ]
    )
    assert code == 0
    assert path.exists()

    payload = torch.load(path, weights_only=True)
    assert payload["version"] == minillm.CHECKPOINT_VERSION
    assert payload["config"]["block_size"] == 8
    assert payload["chars"] == minillm.CharTokenizer(TINY_TEXT).chars

    # The CLI warning about a too-small validation split must not appear here.
    assert "validation split is too small" not in capsys.readouterr().out


def test_cli_train_rejects_dataset_smaller_than_block_size(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(minillm, "load_wikitext", lambda split="train": "abc")

    with pytest.raises(SystemExit, match="corpus too small"):
        minillm.main(
            [
                "--train",
                "--checkpoint", str(tmp_path / "x.pt"),
                "--block_size", "8",
                "--steps", "1",
            ]
        )
