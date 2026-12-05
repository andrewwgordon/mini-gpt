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

This downloads WikiText-2 (`wikitext-2-raw-v1`), reserves the final 10% of
the training split for validation, trains, and writes a self-describing
checkpoint to `minilm.pt`:

```
[INFO] Using device: cpu
[INFO] Loaded WikiText (train) with ... characters.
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

Every prompt character must exist in that vocabulary. An out-of-vocabulary
prompt fails with a clean error instead of silently dropping characters; use
text similar to the training corpus.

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
| `--val_fraction` | `0.1` | Fraction of the **training split** held out as validation |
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
character→id mapping. The recorded `version` is also checked: missing or
unknown versions are rejected rather than loaded as if the layout matched.
Retrain to produce a current versioned checkpoint.

`torch.load` is called with `weights_only=True`, so checkpoints cannot execute
arbitrary code.

---

## How it works

The one-sentence version: **MiniLM is an autocomplete engine for characters.**
You show it some text, it predicts the next character. Do that in a loop and you
get generated text.

Everything else in `minillm.py` exists to make that prediction good. The file runs
top to bottom in the same order as the pipeline:

```
text ──▶ CharTokenizer ──▶ MiniGPT ──▶ logits ──▶ loss ──▶ update weights
         (chars → ids)      (predict)   (scores)   (feedback)
```

The same pipeline as a flowchart, including the feedback loop that makes it
learning rather than just inference:

```mermaid
flowchart LR
    T["Text corpus"] --> TK["CharTokenizer<br/>characters to ids"]
    TK --> D["Token tensor<br/>one id per character"]
    D --> B["get_batch<br/>random (B, T) windows"]
    B --> M["MiniGPT forward pass"]
    M --> L["Logits<br/>(B, T, vocab_size)"]
    L --> LOSS["Cross-entropy loss"]
    LOSS --> BP["Backpropagation"]
    BP --> UP["AdamW weight update"]
    UP -.->|"next training step"| B
    UP --> DONE["Training loop finished"]
    DONE --> CK["Checkpoint<br/>weights + config + vocabulary"]
```

### 1. Data loading — the reading material

`load_wikitext()` downloads WikiText-2 (`wikitext-2-raw-v1`), a pile of
Wikipedia articles. If the `datasets` package or the network is missing, it
falls back to one sentence repeated to roughly 8.3k characters — enough to run
the default training configuration end to end, not enough to learn anything.
Think of it as a cookbook: you need real ingredients before the recipe means
anything.

```mermaid
flowchart TD
    A["load_wikitext('train')"] --> B{"datasets installed<br/>and network reachable?"}
    B -->|yes| C["WikiText-2 raw<br/>Wikipedia articles"]
    B -->|no| D["Fallback text<br/>one sentence, roughly 8.3k chars"]
    C --> E["One long character corpus"]
    D --> E
    E --> F["First 90%<br/>train_data"]
    E --> G["Last 10%<br/>val_data"]
    F --> H{"longer than block_size?"}
    G --> I{"longer than block_size?"}
    H -->|no| J["Error: corpus too small"]
    H -->|yes| K["Training can start"]
    I -->|no| L["Warn: train without validation"]
    I -->|yes| M["Validation loss available"]
```

### 2. Tokenizer (`CharTokenizer`) — turning text into numbers

The network only understands numbers, so each character gets an ID. The
vocabulary is just the **sorted set of characters** found in the corpus, so
`' '` might be `0`, `'!'` is `1`, and so on. It is like a Scrabble set where every
tile has a fixed number printed on it:

```python
encode("hello")  # -> [7, 4, 11, 11, 14]
decode([7, 4, 11, 11, 14])  # -> "hello"
```

The tokenizer is a two-way lookup table built from the corpus:

```mermaid
flowchart LR
    C["Training corpus"] --> V["Sorted set of characters"]
    V --> M["Vocabulary<br/>stoi: char to id<br/>itos: id to char"]
    M --> ENC["encode(text)"]
    M --> DEC["decode(ids)"]
    ENC --> R{"Unknown character?"}
    R -->|"no"| IDS["Integer ids"]
    R -->|"yes, strict=False"| DROP["Drop the character"]
    R -->|"yes, strict=True"| ERR["ValueError"]
    IDS --> DEC
    DEC --> TXT["Reconstructed text"]
```

Because the mapping is arbitrary but fixed, it is saved inside the checkpoint —
otherwise a future run could not read the model's output. Characters the model
has never seen are dropped by default; `strict=True` makes that an error instead.

### 3. Embeddings — identity and seat number

An ID alone is meaningless to a neural network, so `MiniGPT` converts it into a
learned vector (a list of numbers learned during training). Two embeddings are
added together:

| Embedding | Question it answers | Analogy |
| --- | --- | --- |
| **Token embedding** | *What character am I?* | A name tag |
| **Position embedding** | *Where in the line am I?* | A seat number |

Attention has no built-in sense of order — without the seat number, "dog bites
man" and "man bites dog" would look identical. Adding the vectors gives each
token a representation of *who it is and where it sits*.

```mermaid
flowchart LR
    ID["Token id<br/>e.g. 7"] --> TE["Token embedding<br/>What character am I?"]
    POS["Position index<br/>0, 1, 2, ..."] --> PE["Position embedding<br/>Where in the line am I?"]
    TE --> ADD(("+"))
    PE --> ADD
    ADD --> X["x<br/>(B, T, embed_dim)"]
    X --> BLK["Transformer block stack"]
```

### 4. Attention (`SelfAttention`) — the group conversation

This is the heart of the transformer, and it is best seen as a Q&A session:

- every token asks a **query** ("what am I looking for?"),
- every token offers a **key** ("what do I contain?"), and
- every token carries a **value** ("here is the information I can share").

```mermaid
flowchart LR
    X["x (B, T, C)"] --> Q["Query projection<br/>what am I looking for?"]
    X --> K["Key projection<br/>what do I contain?"]
    X --> V["Value projection<br/>what can I share?"]
    Q --> S["Scores<br/>Q x K^T / sqrt(head_dim)"]
    K --> S
    S --> MASK["Causal mask<br/>future positions = -inf"]
    MASK --> SOFT["Softmax<br/>weights sum to 1"]
    SOFT --> BLEND["Weighted sum of values"]
    V --> BLEND
    BLEND --> CAT["Concatenate heads"]
    CAT --> PROJ["Output projection"]
    PROJ --> OUT["Context-aware x"]
```

Comparing a query with every key gives a relevance score, `softmax(QKᵀ / √d)`
turns the scores into weights that sum to 1, and the output is a weighted blend
of the values. In plain terms: *each character looks back over the text and
decides which earlier characters matter right now* — which is how the model
learns that a `q` is usually followed by a `u`, or that a quote needs closing.

Two details keep it honest:

- **Causal mask** — a lower-triangular mask sets all future positions to `-inf`
  before the softmax, so nobody can peek at the answer. It is a classroom rule:
  *you may only talk to people seated to your left.* Without it the model would
  "predict" the next character by reading it.
- **Scaling by `√d`** — a volume knob. Without it, dot products grow with the
  vector size, softmax becomes a hard 0/1 switch, and gradients vanish.

**Multi-head** attention simply runs several of these conversations in parallel
on slices of the embedding (default: 4 heads over 128 dims = 32 dims each).
Think of a panel of specialists — one tracks punctuation, one tracks word
endings, one tracks spacing — whose notes are concatenated and mixed by a final
linear layer.

```mermaid
flowchart LR
    X["x (B, T, C)"] --> SPLIT["Split C into H heads"]
    SPLIT --> H1["Head 1<br/>C/H dims"]
    SPLIT --> H2["Head 2<br/>C/H dims"]
    SPLIT --> H3["Head H<br/>C/H dims"]
    H1 --> CAT["Concatenate"]
    H2 --> CAT
    H3 --> CAT
    CAT --> PROJ["Project back to C"]
    PROJ --> Y["Output (B, T, C)"]
```

### 5. The MLP — private thinking

After the conversation, each position passes through a small feedforward network
(`Linear → ReLU → Linear`, hidden size `mlp_ratio × dim`).

If attention is *talking to neighbours*, the MLP is *thinking alone*: the same
network is applied to each token independently, with no new information from
anyone else. The 4× expansion is like spreading your notes out on a bigger table
before condensing them back into a summary.

```mermaid
flowchart LR
    X["x per position<br/>dim"] --> L1["Linear<br/>dim to mlp_ratio x dim"]
    L1 --> R["ReLU"]
    R --> L2["Linear<br/>mlp_ratio x dim to dim"]
    L2 --> Y["Output<br/>same shape as input"]
```

### 6. Residuals and LayerNorm — the safety rails

Each block wraps both parts in two cheap tricks:

```python
x = x + attention(norm(x))   # keep the original, add the edit
x = x + mlp(norm(x))
```

```mermaid
flowchart TD
    X["Block input x"] --> N1["LayerNorm"]
    X --> R1(("+"))
    N1 --> A["Multi-head causal<br/>self-attention"]
    A --> R1
    R1 --> N2["LayerNorm"]
    R1 --> R2(("+"))
    N2 --> M["MLP<br/>Linear -> ReLU -> Linear"]
    M --> R2
    R2 --> OUT["Block output"]
```

- **Residual connection** — the `+ x` is *track changes* in a document: the
  original draft always survives, and the layer only contributes a correction.
  It also gives gradients a direct path backwards, which is what makes many
  stacked layers trainable at all.
- **LayerNorm (pre-norm)** — a volume leveler that rescales activations to a
  stable range before every sublayer, so no layer's output can drown out the
  rest. Normalizing *before* the sublayer is the more forgiving of the two
  orderings, especially for small models.

One `TransformerBlock` = attention + MLP, each with its rails. `num_layers`
stacks these; think of an assembly line where each station refines the same
representation without ever discarding it.

The complete model is that assembly line from token ids to next-character logits:

```mermaid
flowchart TD
    I["Token ids<br/>(B, T)"] --> TE["Token embedding"]
    I --> PE["Position embedding<br/>positions 0 to T-1"]
    TE --> ADD(("+"))
    PE --> ADD
    ADD --> B1["TransformerBlock 1"]
    B1 --> B2["TransformerBlock 2"]
    B2 --> B3["..."]
    B3 --> BN["TransformerBlock num_layers"]
    BN --> LN["Final LayerNorm"]
    LN --> HEAD["LM head<br/>embed_dim to vocab_size"]
    HEAD --> O["Logits<br/>(B, T, vocab_size)"]
```

### 7. The LM head — turning thoughts into odds

After the final `LayerNorm`, a linear layer (`lm_head`) maps each position's
vector to one score per character in the vocabulary. These raw scores are
**logits** — betting odds, not probabilities. Softmax (inside the loss during
training, explicitly during sampling) turns them into a distribution over what
comes next.

### 8. Training (`get_batch` + `train`) — learning from the text itself

No labels are needed, because the text supplies its own answers:

```text
text:     h e l l o   w o r l d
input x:  h e l l o   w o r l
target y: e l l o   w o r l d
```

`get_batch()` picks random `block_size`-long windows, so `y` is just `x` shifted
by one character. That single trick creates thousands of fill-in-the-blank
exercises from one article. Each training step then:

1. **Forward pass** — predict next characters for a batch of windows.
2. **Loss** — cross-entropy scores the predictions. Lower is better; a perfect
   model scores ~0, and a model guessing uniformly scores ~`ln(vocab_size)`.
   It is the red pen on the homework: *how surprised were you by the truth?*
3. **Backward pass** — backpropagation assigns blame to every weight.
4. **Gradient clipping** — a speed limiter. One weird batch can produce a huge
   gradient; clipping caps it so the model does not leap off a cliff into `NaN`.
5. **AdamW step** — each weight nudges in the direction that lowers the loss,
   with per-parameter step sizes and weight decay.

The loop in diagram form:

```mermaid
flowchart TD
    A["get_batch<br/>random x windows"] --> B["y = x shifted by one character"]
    B --> C["Forward pass<br/>logits = model(x)"]
    C --> D["Cross-entropy loss<br/>compare logits with y"]
    D --> E["opt.zero_grad()"]
    E --> F["loss.backward()<br/>compute gradients"]
    F --> G{"grad_clip > 0?"}
    G -->|yes| H["Clip gradient norm"]
    G -->|no| I["opt.step()<br/>AdamW update"]
    H --> I
    I --> J{"step 0, eval_interval,<br/>or final step?"}
    J -->|yes| K["Log train loss<br/>and validation loss"]
    J -->|no| L{"more steps left?"}
    K --> L
    L -->|yes| A
    L -->|no| M["save_checkpoint"]
```

Every `eval_interval` steps the loop also measures loss on a held-out 10% of the
text. That is the difference between the practice exam and the final exam:
if training loss keeps dropping while validation loss stops, the model has
started memorizing instead of learning.

### 9. Generation (`generate`) — writing one character at a time

Generation is training in reverse, and it is a loop:

1. Encode the prompt.
2. Keep only the last `block_size` characters — the model's entire memory is
   its context window, like a conversation you can only remember the last page
   of.
3. Run the forward pass and look at the logits for the *final* position only.
4. Pick a character: `temperature = 0` takes the argmax (greedy and fully
   deterministic); otherwise temperature reshapes the distribution and `top_k`
   shortlists the k most likely characters before sampling.
5. Append the character and repeat — each new character becomes part of the
   context for the next one. This is *autoregressive* generation: the model
   improvises, then reads its own improvisation and continues.

```mermaid
flowchart TD
    P["Prompt text"] --> E["Encode with strict vocabulary check"]
    E --> W["Keep last block_size tokens"]
    W --> F["Forward pass"]
    F --> L["Logits for the final position only"]
    L --> T{"temperature == 0?"}
    T -->|yes| G["argmax<br/>greedy, deterministic"]
    T -->|no| D["Divide logits by temperature"]
    D --> K{"top_k > 0?"}
    K -->|yes| F2["Keep k highest logits<br/>rest = -inf"]
    K -->|no| S["Softmax"]
    F2 --> S
    S --> M["multinomial sample"]
    G --> A["Append character to context"]
    M --> A
    A --> Q{"max_new_tokens reached?"}
    Q -->|no| W
    Q -->|yes| O["Decode full sequence<br/>prompt + generated text"]
```

Two practical notes from the code:

- `temperature` is a creativity dial, and `top_k` is a shortlist. Low values
  produce safe, repetitive text; high values produce surprises. See the
  [sampling knobs](#sampling-knobs) table.
- There is **no KV-cache**, so every step re-reads the whole window and costs
  O(T²) in attention. That is fine for a teaching model and is exactly what a
  real inference engine would optimize first.

### 10. Checkpoints — shipping the recipe, not just the cake

`save_checkpoint()` writes the weights, the architecture config and the
character vocabulary together. A plain `state_dict` would be a cake with no
recipe: you could not rebuild a matching model or tokenizer. Because the
vocabulary travels with the weights, `--generate` needs neither the dataset nor
the original hyperparameters — and a mismatch raises instead of silently
producing gibberish.

```mermaid
flowchart LR
    subgraph SAVE["save_checkpoint()"]
        W["Model weights"] --> CK[("minilm.pt")]
        CFG["Architecture config"] --> CK
        VOC["Character vocabulary"] --> CK
    end
    CK --> READ["load_checkpoint()"]
    subgraph LOAD["Validation and rebuild"]
        READ --> V{"Supported version?"}
        V -->|no| ERR["Reject file"]
        V -->|yes| C2["Validate config"]
        C2 --> M2["Rebuild MiniGPT"]
        C2 --> T2["Rebuild CharTokenizer"]
        M2 --> READY["Model + tokenizer ready"]
        T2 --> READY
    end
```

### Why this design works

The short version: attention lets positions *communicate*, the MLP lets each
position *think*, residuals and pre-norm let deep stacks *stay trainable*, and
the causal mask makes next-character prediction a valid self-supervised game.
Modelling characters means no tokenizer training and no out-of-vocabulary
problem, at the cost of longer sequences and slower learning than subword
tokenization. That is the whole trade-off, and it is a good one for a file you
can read in one sitting.

```mermaid
flowchart LR
    AT["Self-attention"] --> COM["Positions communicate"]
    ML["MLP"] --> THINK["Each position thinks alone"]
    RN["Residuals + pre-norm"] --> DEEP["Deep stacks stay trainable"]
    CM["Causal mask"] --> GAME["Legal next-character<br/>prediction game"]
    COM --> GPT["Trainable MiniGPT"]
    THINK --> GPT
    DEEP --> GPT
    GAME --> GPT
```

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
shapes, config validation, checkpoint round-trips/version checks/legacy
rejection, fallback corpus length, raw-line joining, training with validation,
CLI hyperparameter validation, and the
`top_k`/`temperature=0`/empty-prompt/OOV-prompt generation regressions, plus the
CLI end to end. Tests write only to `tmp_path`.

---

## Troubleshooting

**"dataset too small: N tokens, needs more than block_size=..."**
Your corpus is shorter than the context window. The built-in fallback is long
enough for the default `--block_size 128`, but a custom larger block size may
not fit. Lower `--block_size` or install `datasets`/get network access.

**"characters not in vocabulary: '...'"**
The prompt contains characters that never appeared in the training corpus.
Use different text, or train on data that covers it. The offline fallback is
lowercase-oriented, so prompts such as `Hello:` may need the real dataset.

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
- Dataset: WikiText-2 raw (`Salesforce/wikitext`, `wikitext-2-raw-v1`)
