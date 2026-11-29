# WallStreetBets GPT

A GPT-style language model I built from scratch in PyTorch and trained on r/wallstreetbets
posts. I wrote every core component by hand (the tokenizer, attention, positional encoding,
normalization, mixture-of-experts layer, and training loop) instead of using library versions.
No pretrained weights: the model starts from random initialization and learns only from the
subreddit's posts.

## What I built

### Byte-level BPE tokenizer: `src/tokenizer.py`
- Trains byte-pair-encoding merges from raw text: repeatedly counts adjacent token pairs and
  merges the most frequent one until the vocabulary reaches 5,000 tokens
- Encodes by applying learned merges in rank order; decodes back to UTF-8 bytes
- Special tokens encode post structure (`<|startoftext|>`, `<|title|>`, `<|body|>`,
  `<|endoftext|>`), so the model learns to generate a title followed by a body

### Data pipeline: `src/tokenizer.py`, `src/utils.py`, `runner.ipynb`
- Cleans the Kaggle CSV (drops posts missing a title or body), shuffles with a fixed seed,
  wraps each post in the special tokens, and splits the text 90/10 into train/validation
  (~8.7M / ~1M tokens)
- Sliding-window dataset (256-token context, stride 128) producing input/target pairs
  shifted by one token; tokenized data is cached to disk because encoding the full corpus
  is slow

### Causal multi-head self-attention: `src/architecture/attention.py`
- Q/K/V projections split across 8 heads, scaled dot-product attention with a causal mask,
  dropout, and an output projection

### Rotary position embeddings (RoPE): `src/architecture/attention.py`
- Rotates queries and keys by position-dependent angles using complex-number rotation
  (`torch.polar`, `torch.view_as_complex`), as in LLaMA-style models

### RMSNorm: `src/architecture/norm.py`
- Root-mean-square layer normalization with a learned scale, implemented from scratch

### Transformer block and GPT model: `src/architecture/transformer.py`, `gpt.py`
- Pre-norm residual blocks with a GELU feed-forward layer (4x expansion)
- 8 layers, 512-dim, final RMSNorm and output head: ~30M parameters

### Sparse mixture-of-experts: `src/architecture/moe.py`
- Noisy top-k router with a learned noise scale, top-k masking, and softmax over the selected
  experts; dispatches each token to its chosen experts and combines their weighted outputs
- Built as a drop-in replacement for the feed-forward layer (the trained model uses the dense
  layer)

### Training and generation: `src/utils.py`
- AdamW (β = 0.9/0.95, weight decay 0.1) with periodic train/validation loss evaluation and
  sample generation during training
- Top-k sampling (k = 50) with temperature 0.8, stopping at the end-of-post token
- All settings in `config.yml`

## Results

Trained for 2 epochs (~34M tokens, 78 minutes on an Apple-silicon GPU):

| | Cross-entropy (nats/token) |
|---|---|
| Uniform guessing over 5,000 tokens | 8.52 |
| **Validation loss after 2 epochs** | **4.44** |
| Training loss after 2 epochs | 4.35 |

<p align="center">
  <img src="assets/loss_curve.png" width="640" alt="Training and validation loss fall from about 8.6 to 4.35 and 4.44 over two epochs and are still decreasing">
</p>

Train and validation loss stay close together (no overfitting) and are still falling at
the end, so longer training would likely help.

### Sample generations
Generated from just the start-of-post and title tokens, with temperature 0.6 and top-k 20.

> **Title: Moon**
> There's some other people on WSB and all are trying to do with GME in AMC and GME to buy AMC and NOK and BB

> **Title: A Squeeze of Services**
> Is there any people have bought some shares. I think it is still at an average volume and we will probably get a big position and sell a share of GME or AMC on Friday at $100 a share?
>
> *(excerpt: opening of a longer post)*

At 30M parameters the model picks up the subreddit's style (tickers, options talk, post
structure) but not coherent reasoning. Lower temperatures make sentences cleaner but cause
more repetition, such as long runs of the same ticker.

### Limitations and safety
This model is trained on raw, unfiltered Reddit posts, and it reproduces what it sees: the
subreddit's profanity and slurs, made-up prices and "buy at $300" claims, and fake image
links. Nothing in a base model like this one filters or corrects that. Making a model like
this safe to deploy would take cleaner training data, fine-tuning toward helpful and honest
behavior (for example instruction tuning or RLHF), and filtering of outputs. Its output is
not financial advice.

## Setup and training
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Download `reddit_wsb.csv` from
[Kaggle](https://www.kaggle.com/datasets/gpreda/reddit-wallstreetsbets-posts) into `data/`,
then run `runner.ipynb` from the repo root, top to bottom. The first run tokenizes the whole
corpus and caches it, which takes a while.

## Project structure
```
src/
  architecture/   attention + RoPE, RMSNorm, MoE, transformer block, GPT model
  tokenizer.py    byte-level BPE tokenizer
  utils.py        data loading, training loop, sampling
config.yml        model and training settings
runner.ipynb      training and generation notebook
tokenizer.pkl     trained tokenizer (5,000 tokens)
assets/           loss curve for this README
```

## Resources I learned from
- Attention Is All You Need
- Build a Large Language Model (From Scratch); Build a DeepSeek Model (From Scratch)
- Neural Networks from Scratch in Python
- [RMSNorm explainer](https://jvgd.medium.com/rms-norm-acc968eeac1f)
- [makeMoE from scratch](https://huggingface.co/blog/AviSoori1x/makemoe-from-scratch)
- [Understanding RoPE](https://medium.com/@saeed.mehrang/understanding-rotary-position-embeddings-rope-a-visual-guide-ef8319353ddb)
- [BPE from scratch (Raschka)](https://sebastianraschka.com/blog/2025/bpe-from-scratch.html)
- [karpathy/minbpe](https://github.com/karpathy/minbpe)
- [GPT-2 on Hugging Face](https://huggingface.co/openai-community/gpt2)

## License
Code: MIT (see `LICENSE`). The dataset is not included; see its Kaggle page for its terms.
