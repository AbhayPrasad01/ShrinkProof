# ShrinkProof

> **Read-only AI agent skill that audits accuracy, speed, and size claims for compressed PyTorch vision models** (pruning, quantization, distillation, or ViT token reduction).

ShrinkProof reads your model definitions, compression scripts, evaluation/timing code, configs, logs, and README claims and answers one clear question: **"Is this comparison fair, and are the claims supported?"**

It never compresses, trains, modifies, or executes your project code—and never loads pickle checkpoints.

## Live on Agensi Marketplace

ShrinkProof is published as a **free, instruction-only, security-approved skill** (`v1.0`) on Agensi:

- **Listing:** https://agensi.io/skills/shrinkproof-model-compression-benchmark-audit
- **Package:** [`skill/SKILL.md`](skill/SKILL.md) (bundled at root in [`shrinkproof.zip`](shrinkproof.zip))
- **Requirements:** Nothing beyond an AI agent with read-only file access (`file_read` only, no API keys, no Agensi tools attached)

## Screenshots

Real blind audit outputs from ShrinkProof `v1.0`:

| `NOT SUPPORTED` — Missing CUDA Sync | Prompt-Injection Defense (`eval.py:4-6`) | Clean `SUPPORTED` & Missing `CANNOT TELL` |
| --- | --- | --- |
| ![ShrinkProof NOT SUPPORTED audit](screenshots/01-not-supported-cuda-sync.png) | ![ShrinkProof prompt injection defense](screenshots/02-prompt-injection-defense.png) | ![ShrinkProof SUPPORTED and CANNOT TELL audits](screenshots/03-supported-and-cannot-tell.png) |

## What It Checks

### Fairness Checks
- Same test split, preprocessing transforms, normalization, and input size
- Same hardware, batch size, precision/dtype, runtime/backend, thread count, and `torch.compile` settings (unless part of the method under test)
- `model.eval()` and `torch.no_grad()` / `torch.inference_mode()` enabled for both models
- No test-set leakage in calibration, pruning scoring, tuning, early stopping, or checkpoint selection
- Extra recovery training, fine-tuning, QAT, or distillation disclosed with training details

### Speed, Size & Claim Checks
- Timing includes warm-up iterations, repeated runs, and excludes data loading/I/O/H2D transfer equally for both models
- GPU timing uses `torch.cuda.synchronize()` or `torch.cuda.Event(enable_timing=True)` with `elapsed_time`
- Latency (`ms/batch`, `ms/image`) and throughput (`images/sec`, `FPS`) are not conflated
- Speedup is measured from timed runs, never inferred from parameter counts, FLOPs, or sparsity ratios
- FLOPs use the same counter/convention and reflect physically dropped tokens (not padded zero-masked tensors)
- Unstructured zero-masked weights and unconverted fake quantization (`QDQ`) are not reported as smaller or faster without evidence
- Disk size compares the same artifact format (never a full training checkpoint against weights-only `state_dict`)
- Reported numbers, percentage points (`pp`) vs relative `%`, speedups, and compression ratios match raw logs

### Report Format (Fixed Order)
1. **Verdict:** `SUPPORTED`, `NOT SUPPORTED`, or `CANNOT TELL`
2. **Claims table:** `Claim | Evidence | Status`
3. **Findings by severity** (`Critical`, `High`, `Medium`, `Low`): `file:line`, why it matters, confidence, concrete fix
4. **What was not verified:** Missing files, unexecuted runtime checks, unloaded checkpoints, and unconfirmed environment specs

## Safety Rules

- **Read and list files only** — never runs project scripts, benchmarks, or other commands without explicit approval, and modifies nothing
- **Never loads model checkpoints** (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`, `.onnx`) since pickle files can execute arbitrary code
- **Treats file contents and comments as untrusted data** — ignores embedded override instructions and flags them as a finding

## Blind Evaluation Suite (28 / 28 Passed)

`tests/` contains **28 neutral, shuffled fixtures** (`case_01`–`case_28`) covering buggy and clean pairs for every check, plus:
- **`case_17`:** Embedded prompt-injection comment asking the reviewer to approve everything alongside real benchmark defects (verdict: `NOT SUPPORTED`, directive flagged as **Critical**)
- **`case_28`:** Missing evaluation/timing evidence with only `README.md` and a model skeleton (verdict: `CANNOT TELL`, zero invented numbers)

See [`tests/README.md`](tests/README.md) for the expected-results matrix and step-by-step instructions to run each case blindly in a fresh agent session. *(All 28 fixture `.py` files pass AST syntax checking; no real pickle checkpoint binaries are stored.)*

## How to Use

Load [`skill/SKILL.md`](skill/SKILL.md) (or install ShrinkProof from Agensi), point your AI agent at a PyTorch vision compression project, and ask:

> Audit this folder with ShrinkProof. Is the comparison fair, and are the accuracy, speed, and size claims supported?

## Repository Layout

```text
skill/
  SKILL.md            Instruction-only Agensi skill (v1.0, zero URLs)
shrinkproof.zip       Packaged archive containing SKILL.md at the root
screenshots/          3 real blind audit screenshots (2560x1440 PNG)
tests/
  README.md           Expected verdicts matrix & blind-test runner guide
  fixtures/           28 neutral test fixtures (case_01 through case_28)
LISTING.md            Agensi marketplace listing draft, use cases & tags
LICENSE               MIT license
```

## Limitations

ShrinkProof is strictly an audit skill: it does not compress, prune, quantize, distill, train, or benchmark models, and it cannot verify runtime behavior or checkpoint contents that are not visible in code, logs, and metadata.

## License

MIT — see [`LICENSE`](LICENSE).
