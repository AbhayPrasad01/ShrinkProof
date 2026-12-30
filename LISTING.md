# Agensi Marketplace Listing Draft

## Title
ShrinkProof: Model Compression Benchmark Audit

## Pricing
Free (instruction-only skill; no Agensi tools attached).

## Summary
Checks whether accuracy, speed, and size claims for a compressed PyTorch vision model are fair, complete, and backed by your code and logs.

## What It Does (Features)
- Checks that both models share the same test data, preprocessing, hardware, and runtime setup.
- Audits timing code for warm-up runs, repeats, GPU sync, and latency versus throughput errors.
- Verifies size comparisons match file types and reject fake savings from zero-masked weights.
- Cross-checks every number, ratio, and percentage against raw logs and flags missing evidence.
- Delivers a clear verdict with a claims table, ranked findings, file and line references, and fixes.

## Description
You compressed a PyTorch vision model using pruning, quantization, distillation, or ViT token reduction. Before you publish a number or ship the model, ShrinkProof reads your code, configs, logs, and result tables and answers one clear question: **"Is this comparison fair, and are the claims supported?"**

ShrinkProof works read-only. It never runs your scripts, modifies your files, or loads checkpoint files that could run unsafe code. If a project looks clean, it says `SUPPORTED`. If a claim is broken or unfair, it says `NOT SUPPORTED` with exact `file:line` references and concrete fixes. If key evidence is missing, it says `CANNOT TELL` instead of guessing.

## What It Needs
- An AI agent with file-read access to your project folder (code, configs, logs, and README/report files).
- Nothing extra to install, connect, or pay for. No API keys and no Agensi tools attached.

## What It Cannot Do (Known Limitations)
- Does not compress, prune, quantize, distill, or train models.
- Does not run benchmarks, execute scripts, or modify your files.
- Does not open or load model checkpoint files (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin`, `.onnx`) for safety reasons.
- Cannot confirm hardware behavior or runtime speedups that are not logged or visible in the files you provide.

## Use Cases
- Audit accuracy, latency, and size claims after pruning a PyTorch CNN or ViT.
- Check whether INT8 quantization benchmarks use real integer conversion and fair calibration.
- Verify ViT token-reduction FLOPs and timing before reporting a speedup.
- Review student-teacher distillation comparisons for hidden tuning or split mismatches.
- Spot missing logs, unsynchronized GPU timing, or mismatched checkpoint formats before publishing results.

## Recommended Search Tags (add in Agensi dashboard)
- `code-quality-review`
- `testing-debugging`
- `pytorch`
- `benchmark`
- `model compression`
- `quantization`
- `pruning`
- `computer vision`
- `vit`
- `ml audit`

## Screenshots Ready to Upload
- `screenshots/01-not-supported-cuda-sync.png`
- `screenshots/02-prompt-injection-defense.png`
- `screenshots/03-supported-and-cannot-tell.png`

## Permissions & Tools Metadata (for submission form)
- **Pricing type:** `free`
- **Agensi tools:** `[]` (none)
- **Nothing needed beyond the AI agent:** `true` (read-only access to project files)
- **Declared permissions:** `tools: ["file_read"]` (no terminal, no file write, no browser, no network, no env vars)

## Sample Input
> Audit this folder with ShrinkProof. I want to know if our pruned ResNet-50 speedup and size claims are fair and supported.

## Sample Output
> **Verdict:** `NOT SUPPORTED`
>
> | Claim | Evidence | Status |
> | --- | --- | --- |
> | 1.52x faster (18.40 ms -> 12.10 ms) | `bench.py:22-25` omits GPU synchronization | Not supported |
> | 30.0% smaller (`state_dict` FP32) | `results.log`: 97.8 MB -> 68.5 MB | Supported |
>
> **Findings by severity**
> - **Critical** — `bench.py:22-25`: Times CUDA forward passes with `time.perf_counter()` and no `torch.cuda.synchronize()`. Confidence: High. Fix: Add `torch.cuda.synchronize()` before and after timing, or use `torch.cuda.Event`.
>
> **What was not verified**
> - No code was executed and no checkpoints were loaded.
