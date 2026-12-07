# qwen4-mtp-chaintune

Fine-tune the built-in MTP (multi-token prediction) draft layer of **Qwen4-35B-A3B** by self-distillation, so its *chained* drafts get accepted more often. Result on one RTX 3090 Ti with [Strata](https://github.com/Niko1221/Strata) and Unsloth's UD-Q4_K_XL: **+9-10 % decode speed**, output unchanged.

Weights: **https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned** (Strata runtime directories + GGUFs).

## Update 2026-12-06: v5 head + a Strata lookup fix

Current single-3090-Ti numbers (alesha-pro/Strata fork 6328e2f + the lookup fix below, UD-Q4_K_XL, 256K context): **~270 tok/s** on short prompts, **~248 tok/s** on the 120 held-out prompts (half with thinking), **~480 tok/s** on file rewrites (up to 545 on code), prompt reading 3,600-3,750 tok/s.

**v5** = v3 trained once more with quantization-aware training (`train.py --qat --runtime-gguf ... --draft-vocab ...`): the projections Strata rewrites as Q4_0 under `--mtp-q4 all` are fake-quantized (straight-through), the experts and the draft-vocab output head are Q4_0, and the token embedding / output head come from the main model the engine actually runs. Evaluated the way Strata runs it (Q4_0), expected acceptance at drafts 2 / 3 / 4:

| | English | Chinese |
|---|---|---|
| v3 | 68.0 / 59.7 / 52.7 % | 61.8 / 54.2 / 48.0 % |
| **v5** | **69.0 / 61.8 / 56.1 %** | **63.1 / 56.3 / 51.2 %** |

On the 3090 Ti (same config, separate server starts): held-out 247.5-249.4 tok/s vs 244.3-245.8 for v3, short prompts 266-278 vs 260-270. Use v5 with `--mtp-q4 all`; v3 stays in the repo.

**Lookup fix** (`patches/strata-209be8e6-lookup-probe.patch`, reported as [Niko1221/Strata#8501](https://github.com/Niko1221/Strata/issues/8501)): Strata's draft policy only updates its prompt-lookup statistics when it takes a lookup. Chat answers that quote a phrase of the prompt and move on can push a match-length bucket's rate below the point where the lookup is ever taken again, for the rest of the process; a later file rewrite then runs on the MTP alone. Across server runs, rewrite speed ranged 350-482 tok/s with the same config and head (we first misread this as "v5 is slower on edits"). The patch takes a long lookup proposal once after 16 declined ones in a row (`STRATA_LOOKUP_PROBE`, 0 = off). Deterministic replay of upstream's policy: stuck at 303 tok/s without it, back to 740 within 15 rounds with it. Live: rewrites 475-478, chat unchanged (the forced round fired 1-2 times per 129 requests). The patch is against upstream main; alesha's fork needs the same change in `choose()` (it also adds `--lookup-long-match` and per-size caps, which make the lock more frequent).

## Results

RTX 3090 Ti (300 W), Strata engine 0.1.75.1, UD-Q4_K_XL, `--spec 4 --spec-min-p 0.35`, held-out prompts (half with thinking, 800 tokens, T=1.0 / top-p 0.95 / top-k 20), separate server starts interleaved:

| MTP head | tok/s, all | English | Chinese | copy-heavy edits | drafts accepted |
|---|---:|---:|---:|---:|---:|
| stock | 216.2 / 216.9 / 216.8 | 218-221 | 214-215 | 372-376 | 56-61 % |
| 1-step fine-tune (v1) | 217.1 | | | | 59 % |
| 2-step chained (v2) | 235.9 / 236.2 / 236.7 | 241-243 | 231-234 | 386 | 61-63 % |
| **4-step chained (v3)** | **239.4 / 236.8** | **243-246** | **232-234** | **389-391** | **63-64 %** |

The whole gain comes from training the **chained** steps. The stock head is fine at draft 1 (78 % expected acceptance) but falls to ~47 % at draft 2 and ~20-30 % at drafts 3-4, where it reads its own residual instead of the target's. v3 holds 70 / 62 / 56 % at drafts 2 / 3 / 4.

Things that did **not** help on this card: a step-1-only fine-tune; a bigger draft vocabulary; `--spec 5/6` (slower than 4); the RadixArk DFlash2 drafter (Strata PR #7927 build: 223-230 tok/s vs 237-239 for v3, ahead only on English reasoning).

## On Apple Silicon (oMLX)

The v3 head also speeds up [oMLX](https://github.com/jundot/omlx) with [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp): on a Mac Studio M5 Ultra (oMLX 0.8.5, sampled, one request at a time) chat 244 → 259 tok/s (+6 %), agent contexts with tools 231 → 261 tok/s (+13 %), MTP acceptance 70.5 → 73.9 %, tokens per verify 2.16 → 2.51. Ready-made shards: **https://huggingface.co/zjj1993/Qwen4-35B-A3B-oQ4e-mtp-ChainTuned**. To convert your own head: `tools/gguf_mtp_to_omlx.py` (MLX stores RMSNorm weights as `w - 1`; the script handles it). On oMLX's 8-bit projections v3 beats the quantization-aware v5.

## How it works

1. **Generate** (`train/gen.py`): Qwen4 answers ~3K English / Chinese / code prompts through `llama-server`; exact token ids are kept.
2. **Dump** (`tools/mtp-dump.cpp`, a llama.cpp example): for every position, the target's 8192-wide hyper-connection state the MTP reads (`h_nextn`, bf16), the target's top-20 next-token distribution, and llama.cpp's own MTP output (for parity).
3. **Port** (`train/mtp_torch.py`): the MTP block in PyTorch (hyper-connection mix/combine, gated QSA attention with partial NeoX RoPE, 256-expert softmax top-8 MoE + gated shared expert, head mix), reading tensors straight from the GGUF so the trained weights go back without any HF<->GGUF mapping. Parity with llama.cpp (`train/parity.py`): top-1 identical on 100 % of short and 98.5 % of 2K-token positions; every mismatch is a near-tie.
4. **Train** (`train/train.py`): soft cross-entropy against the target's top-20. `--chain` / `--steps K` trains K chained draft steps the way the engine runs them: step *j* at position *q* reads token *q* and the step-*(j-1)* residual at *q-1*, and attends to step-1 keys at positions ≤ *q-j+1*, its own chain, and itself. Loss weight `beta^(j-1)` (FastMTP). Experts, embedding and output head frozen (52M trainable).
5. **Export** (`train/export.py`): writes the weights in place into a copy of the MTP GGUF (same tensor types and sizes). For Strata, build the runtime with Strata's `tools/qwen4_mtp_rt.py --experts q4_0` and add a `draft_vocab.bin` (`train/mkvocab.py` extends a base vocab with the tokens your corpus generates).

Recipe used for v3: v2 = `--chain --epochs 3 --lr 5e-5 --accum 8`; v3 = `--steps 4 --beta 0.6 --epochs 1 --lr 3e-5`, initialised from v2's GGUF. v5 = `--steps 4 --beta 0.6 --epochs 1 --lr 2e-5 --accum 8 --qat --runtime-gguf Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --draft-vocab draft_vocab.bin`, initialised from v3's GGUF, exported into a copy of the stock MTP GGUF (only the trained tensors are written). Each run is under an hour on one RTX 3090.

```bash
# build the dump tool inside llama.cpp (tested at 59b716523): copy tools/mtp-dump.cpp to examples/simple/,
# apply patches/llama.cpp-59b716523-mtp-dump-and-qwen4-dflash2-tap.patch (CMake target + an optional DFlash2 tap fix)
llama-mtp-dump -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -i seqs.txt -o dump.bin -c 2048 --n-cpu-moe 2
GGUF_PY=~/llama.cpp/gguf-py python train/train.py mtp-Qwen4-35B-A3B-Q8_0.gguf dump.bin meta.jsonl run_v2 --chain --epochs 3 --lr 5e-5 --accum 8
python train/export.py mtp-Qwen4-35B-A3B-Q8_0.gguf run_v2/mtp_trained.pt mtp-v2-Q8_0.gguf
```

Memory: training with frozen experts fits a 24 GB card. Unfreezing the experts (857M trainable) did not fit 24 GB even with logits recomputed in backward.

## Other findings on a single 3090 Ti (Strata 0.1.75.1)

- `--prefill 8192`: 0.1.75's fused prompt kernels for UD-Q4_K_XL only take the full path for chunks of 3,072+ tokens; at 512 prefill is *slower* than 0.1.74. 8,192 gives 3,600-3,750 tok/s at 16-48K and reads a 145K prompt in 43 s (108 s before), decode unchanged.
- `--lookup-chain 4`: +8 % on copy-heavy answers (file rewrites, JSON), no change on normal prompts.
- llama.cpp's Qwen4 DFlash2 path read the wrong tensor for the RadixArk drafter (the mean of the four residual streams instead of the attention input after the hyper-connection mix and norm). Fixing it raised step acceptance from 25 % to 42 % on code (`patches/`), though DFlash2 still trailed MTP on this card.

## License

Apache-2.0. The weights are a fine-tune of Qwen4-35B-A3B (Apache-2.0).
