# MiniLM — a character-level GPT in one readable file

MiniLM is an educational implementation of a GPT-style (decoder-only) transformer
language model that works at the **character level**. The whole thing lives in
[`minillm.py`](minillm.py) — tokenizer, model, training loop, generation and CLI —
so you can read it top to bottom and see how a modern language model is built.

The code is intentionally small, heavily commented and dependency-light. It is
**not** a production LLM: there is no KV-cache, no mixed precision, no distributed
training and no tokenizer beyond "one character = one token".

---

## Repository layout

| Path | What it is |
| --- | --- |
| `minillm.py` | Tokenizer, `MiniGPT` model, training loop, sampling, CLI, checkpoint I/O |
| `tests/test_main.py` | Regression tests for the model, batching, checkpoints and CLI |
| `requirements.txt` | `torch`, optional `datasets`, `pytest` |
| `minilm.pt` | Default checkpoint path (created by `--train`, git-ignored) |

---

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

If you only need CPU PyTorch (smaller download):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`datasets` is optional. Without it (or without network access) the script falls
back to a tiny built-in sample text and prints a warning — training still runs,
but the model will only ever learn those few characters.

Python 3.9+ is required (PyTorch 2.x).

---

## Quick start

### Train

```bash
python minillm.py --train --steps 500
```

This downloads WikiText-2, holds out 10% for validation, trains, and writes a
self-describing checkpoint to `minilm.pt`:

```
[INFO] Using device: cpu
[INFO] Loaded WikiText (train) with 10918110 characters.
[step 0] loss = 3.4211 | val loss = 3.4188
[step 50] loss = 2.2044 | val loss = 2.1903
...
[INFO] Checkpoint saved to minilm.pt
```

Train a bigger model:

```bash
python minillm.py --train --steps 1000 \
    --embed_dim 256 --num_layers 4 --num_heads 8 --batch_size 64
```

### Generate

```bash
python minillm.py --generate --prompt "The quick brown fox" --max_new_tokens 300
```

Generation only needs the checkpoint — the dataset is **not** loaded and the
network is **not** used, because the checkpoint stores its own architecture and
character vocabulary.

Deterministic (greedy) sampling:

```bash
python minillm.py --generate --prompt "The" --temperature 0
```

---

## CLI reference

| Flag | Default | Meaning |
| --- | --- | --- |
| `--train` | off | Run the training loop and write `--checkpoint` |
| `--generate` | off | Sample text from `--checkpoint` |
| `--prompt` | `Hello:` | Conditioning text for generation |
| `--batch_size` | `32` | Sequences per training step |
| `--block_size` | `128` | Context window (max sequence length) |
| `--embed_dim` | `128` | Model width |
| `--num_heads` | `4` | Attention heads (must divide `embed_dim`) |
| `--num_layers` | `2` | Transformer blocks |
| `--mlp_ratio` | `4` | MLP hidden expansion factor |
| `--learning_rate` | `3e-4` | AdamW learning rate |
| `--steps` | `200` | Training iterations |
| `--eval_interval` | `50` | Report train/val loss every N steps |
| `--val_fraction` | `0.1` | Fraction of the corpus held out for validation |
| `--grad_clip` | `1.0` | Max gradient norm (`0` disables clipping) |
| `--max_new_tokens` | `200` | Tokens to sample |
| `--temperature` | `1.0` | `0` = greedy decoding |
| `--top_k` | `50` | Keep the k most likely tokens (`0` disables). Clamped to vocab size |
| `--checkpoint` | `minilm.pt` | Checkpoint file used for both saving and loading |
| `--allow_partial` | off | Tolerate missing/unexpected tensors when loading |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0`, `mps`, … |
| `--seed` | `0` | Seed for `torch.manual_seed` (batch sampling + sampling) |

`--train --generate` trains and then samples from the model it just trained.

---

## Checkpoints

`--train` saves a dictionary, not a bare `state_dict`:

```python
{
    "version": 2,
    "config": {"vocab_size": 42,      # == len(chars)
               "embed_dim": 128, "num_heads": 4, "num_layers": 2,
               "mlp_ratio": 4, "block_size": 128},
    "chars": ["\n", " ", "!", ...],   # the tokenizer vocabulary
    "model": {"token_emb.weight": ..., ...},
}
```

Loading therefore rebuilds the exact architecture and vocabulary, and any
mismatch raises instead of quietly producing garbage. Loading is strict by
default: `--allow_partial` is only useful for hand-edited files.

Older `checkpoint.pt` files that contain a bare `state_dict` are **rejected**
with an explanatory error, because they do not record the config or the
character→id mapping. Retrain to produce a versioned checkpoint.

`torch.load` is called with `weights_only=True`, so checkpoints cannot execute
arbitrary code.

---

## How it works

**Tokenizer (`CharTokenizer`)** — vocabulary is the sorted set of characters in
the training text. Unknown characters are dropped by default (`encode(..., strict=True)`
raises); decoding an unknown id raises a clear `ValueError`.

**Model (`MiniGPT`)** — token embeddings + learned position embeddings → N
pre-norm `TransformerBlock`s → final `LayerNorm` → linear LM head.

**Attention (`SelfAttention`)** — multi-head causal self-attention:
`softmax(QKᵀ / √d_head)` with a lower-triangular mask, implemented explicitly so
you can see the mask, the scale factor and the head reshaping.

**Training (`train`)** — random windows sampled by `get_batch`, next-token
cross-entropy, AdamW, gradient clipping, and periodic validation loss. Batches
are moved to the model's device automatically.

**Generation (`generate`)** — autoregressive sampling from the last `block_size`
tokens, with temperature, top-k, and greedy decoding at `temperature=0`. Runs
under `torch.no_grad()`; no KV-cache (so it is O(T²) per token).

The theory in one paragraph: scaled dot-product attention lets every position
gather information from earlier positions; multiple heads let it do so in
several subspaces at once; the causal mask enforces that position *t* only sees
`0..t`, which makes next-token prediction a valid self-supervised objective; the
MLP refines each position independently; residual connections and pre-norm
LayerNorm keep deep stacks trainable. Character-level modelling needs no
tokenizer training and has no out-of-vocabulary problem, at the cost of long
sequences and slower learning.

---

## Sampling knobs

| Setting | Effect |
| --- | --- |
| `--temperature 0` | Greedy: always the most likely token |
| `--temperature 0.5` | Focused, repetitive |
| `--temperature 1.0` | The model's own distribution |
| `--temperature 1.5` | Creative / incoherent |
| `--top_k 1` | Equivalent to greedy |
| `--top_k 50` | Default; reasonable variety |
| `--top_k 0` | No filtering (small char vocabularies get noisy) |

---

## Tests

```bash
pytest -q
```

The suite covers tokenizer round-trips and OOV handling, batch boundaries
(including the "dataset exactly one token longer than `block_size`" case), model
shapes, config validation, checkpoint round-trips and legacy rejection, training
with validation, and the `top_k`/`temperature=0`/empty-prompt generation
regressions, plus the CLI end to end. Tests write only to `tmp_path`.

---

## Troubleshooting

**"dataset too small: N tokens, needs more than block_size=..."**
Your corpus (often the offline fallback) is shorter than the context window.
Lower `--block_size` or install `datasets`/get network access.

**"prompt ... contains no characters from the model vocabulary"**
The prompt has no character in common with the training corpus. Use different
text, or train on data that covers it.

**"No matching distribution found for torch"**
You are probably on a platform without a default wheel; use the CPU index URL
shown in *Install*.

**Training loss is NaN**
Keep `--grad_clip` at its default (1.0) and lower `--learning_rate`.

**Garbage output right after training**
A few hundred steps at `embed_dim 128` will not produce fluent text. Train
longer, or enlarge the model, before judging the samples.

**`--generate` on a machine without the training corpus**
Fine: the checkpoint carries the vocabulary. Only `--train` needs the dataset.

---

## License & acknowledgements

Educational project; see [`LICENSE`](LICENSE) (MIT).

- Vaswani et al., *Attention Is All You Need* (2017)
- Karpathy's `nanoGPT`, which this is a heavily commented descendant of
- Dataset: WikiText-2 (`Salesforce/wikitext`)
