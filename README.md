# qwen4-mtp-chaintune

Fine-tune the built-in MTP (multi-token prediction) draft layer of **Qwen4-35B-A3B** by self-distillation, so its *chained* drafts get accepted more often. Result on one RTX 3090 Ti with [Strata](https://github.com/Niko1221/Strata) and Unsloth's UD-Q4_K_XL: **+9-10 % decode speed**, output unchanged.

Weights: **https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned** (Strata runtime directory + GGUF).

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

## How it works

1. **Generate** (`train/gen.py`): Qwen4 answers ~3K English / Chinese / code prompts through `llama-server`; exact token ids are kept.
2. **Dump** (`tools/mtp-dump.cpp`, a llama.cpp example): for every position, the target's 8192-wide hyper-connection state the MTP reads (`h_nextn`, bf16), the target's top-20 next-token distribution, and llama.cpp's own MTP output (for parity).
3. **Port** (`train/mtp_torch.py`): the MTP block in PyTorch (hyper-connection mix/combine, gated QSA attention with partial NeoX RoPE, 256-expert softmax top-8 MoE + gated shared expert, head mix), reading tensors straight from the GGUF so the trained weights go back without any HF<->GGUF mapping. Parity with llama.cpp (`train/parity.py`): top-1 identical on 100 % of short and 98.5 % of 2K-token positions; every mismatch is a near-tie.
4. **Train** (`train/train.py`): soft cross-entropy against the target's top-20. `--chain` / `--steps K` trains K chained draft steps the way the engine runs them: step *j* at position *q* reads token *q* and the step-*(j-1)* residual at *q-1*, and attends to step-1 keys at positions ≤ *q-j+1*, its own chain, and itself. Loss weight `beta^(j-1)` (FastMTP). Experts, embedding and output head frozen (52M trainable).
5. **Export** (`train/export.py`): writes the weights in place into a copy of the MTP GGUF (same tensor types and sizes). For Strata, build the runtime with Strata's `tools/qwen4_mtp_rt.py --experts q4_0` and add a `draft_vocab.bin` (`train/mkvocab.py` extends a base vocab with the tokens your corpus generates).

Recipe used for v3: v2 = `--chain --epochs 3 --lr 5e-5 --accum 8`; v3 = `--steps 4 --beta 0.6 --epochs 1 --lr 3e-5`, initialised from v2's GGUF. Each run is under an hour on one RTX 3090.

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
