# D64 · Lossless BF16 weights for Gemma 3 12B

D64 stores Gemma’s text weights in **16.983 GB**. The original BF16 weights used **23.532 GB**. I recovered all 11,766,034,176 values bit for bit.

The weights took **27.83% less GPU memory**. The KV cache and temporary results still need their own space. The saving depends on how often nearby weights have similar exponents.

## Try four weights on a CPU

Run this check on a little-endian Mac or Linux machine. You need Bash, Clang or GCC, uv and a local Python 3.11 or newer.

```bash
git clone https://github.com/ravimaramreddy/d64-bf16.git
cd d64-bf16
bash check.sh
```

The [C example](reference/roundtrip.c#L8-L30) packs and restores 1,024 values, including two groups that need exceptions. It prints the first four. The script also checks both CUDA source lists and [recalculates the main comparisons](benchmarks/README.md). After cloning, you can run all checks offline without a GPU or model download.

| Original BF16 bits in hex | Exponent field | Difference from 121 | Restored bits |
| --- | ---: | ---: | --- |
| `3C80` | 121 | 0 | `3C80` |
| `BBC0` | 119 | 2 | `BBC0` |
| `3C10` | 120 | 1 | `3C10` |
| `BAE0` | 117 | 4 | `BAE0` |

The **D** stands for *delta*, the difference between the reference exponent and a weight’s exponent. A block of **64** weights shares one reference exponent. The [C packer](reference/fixed.c#L13-L48) keeps each sign and fraction. It usually needs only three bits for the difference.

For the second weight, the C packer stores `121 − 119 = 2`. The decoder gets 119 back from `121 − 2`. It puts those eight bits between the sign and the fraction.

Each group of four uses 12 bits for the differences. If a difference exceeds seven, the packer saves all four exponent bytes in a separate table. The decoder recognizes an exception when the high bit of each difference is one. The packer also sends groups that match this marker to the table.

## Follow the CUDA kernel

The C example uses the original Mac layout. The GPU version arranges the bits differently. Both recover the same BF16 values.

1. The [CUDA packer](cuda/h100/cuda/pack30.cuh#L4-L25) tries up to six reference exponents per block. It keeps the one with the fewest exceptions.
2. It [stores seven minus each difference](cuda/h100/cuda/pack72.cu#L41-L76). The second weight gets code `7 − 2 = 5`. In this layout, four zero high bits mark an exception. Differences outside the 0–7 range also need an exception.
3. The H100 kernel [subtracts seven from the reference](cuda/h100/cuda/k43-kernels.cu#L262-L269). It [adds the code](cuda/h100/cuda/k43-kernels.cu#L20-L50) to recover `114 + 5 = 119`. For an exception, it reads the original exponents from the table.
4. In one [H100 kernel](cuda/h100/cuda/k43-kernels.cu#L808-L887), some threads restore a small group of weights and place them in shared memory. Other threads [multiply those weights](cuda/h100/cuda/tile12.cu#L91-L97) while the first group prepares more.

For example, the [H100 configuration](cuda/h100/profile86.json#L50-L54) selects [mode 7](cuda/h100/cuda/k43-kernels.cu#L998-L1006) for a 3,840 × 15,360 matrix. This operation reduces the width of the feedforward layer.

The [base worker](cuda/h100/runtime-src/core69.py#L136-L167) unpacks weights during multiplication for one to eight input rows. For more rows, it temporarily expands one matrix. A long prompt can take that path even for a single request.

The timed runs also used extra kernels for short prompts. They work directly on packed weights for selected matrix sizes and row counts. The [H100 schedule](cuda/sg147.py#L25-L32) includes 64 rows. The [B200 schedule](cuda/sg146.py#L27-L41) uses different sizes and handles some small batches separately.

## Measured speed

I sent eight 64-token prompts together and generated 129 tokens per request. The rates include prompt processing. I compared D64 with a tuned SGLang worker that kept the original weights. The two workers can use different GPU operations.

| GPU | Tuned BF16, tokens/s | D64, tokens/s | Change |
| --- | ---: | ---: | ---: |
| H100 | 803.76 | 1,028.56 | +27.97% |
| B200 | 1,684.20 | 1,681.12 | −0.18% |

The H100 gained 10.2% to 28.1% across [eight workloads](benchmarks/h100-workloads.csv). The B200 saved the same memory and finished the fixed batch about 1.12 ms later. Different kernels and different memory speeds can change the result.

The [benchmark guide](benchmarks/README.md#gpu-memory-and-speed) explains the controls and links to the original measurements. It also covers the [Mac comparison with Binade R4](benchmarks/README.md#mac-and-file-experiments). You can run the D64 worker and check the published measurements. The other servers and the Mac GPU code are outside the scope of this release.

## Run the GPU worker

Use one visible GPU on Linux x86-64. Choose the directory that matches the exact device name. The worker checks this name at startup.

| GPU name | Directory | Target |
| --- | --- | --- |
| NVIDIA H100 80GB HBM3 | [cuda/h100](cuda/h100) | `sm_90` |
| NVIDIA B200 | [cuda/b200](cuda/b200) | `sm_100` |

I used Ubuntu 24.04, driver 580.196.07 and the CUDA 13.0 toolkit. Install Bash, uv, Python 3.12 with headers, a C++ compiler and the CUDA toolkit. Allow about 120 GB of free disk space. Keep the build and test directories on the same file system.

The build pins SGLang 1.0.1 and PyTorch 2.15.0. SGLang reported a compatibility warning. The PyTorch package used CUDA 13.2 and SGLang listed CUDA 13.4 for its tests. Check the numerical results again after changing any component.

Review the [Gemma terms of use](https://gemma.ai/resources/terms/) before downloading the [pinned checkpoint](https://huggingface.co/mlx-community/gemma-3-12b-it-bf16/tree/b8b9b412cb795bd6115fdce8c9a0ef0d1664db3a). The first build needs network access for packages and weights. The repository contains source code and small test inputs. The build downloads the weights separately.

Run these commands from the repository root. For a B200, change the first command to `cd cuda/b200`.

```bash
cd cuda/h100
bash build86.sh all
```

The build prepares two environments, downloads the checkpoint, compiles the kernels and packs the weights. It checks the BF16 bits and runs two comparisons with stored reference results. The B200 build also checks the generated GPU instructions.

Look for two `VERIFIED86` lines. Inspect `pack72-write.json`, `bench86.json` and `bench86-confirm.json` for details. Each run measures the D64 worker on your machine. Timing varies.

After verification, run this example in the same directory.

```bash
bash build86.sh run --tokens 64 --prompt "Why is the sky blue?"
```

Supply one to eight prompts with repeated `--prompt` options. The worker uses greedy decoding. The default context holds 256 tokens. Set `--context` up to 4352. Include the chat template and the requested output in this limit.

The worker disables prefix reuse between requests. It supports this Gemma text checkpoint and these two GPU profiles. Other models or GPUs need separate kernel settings and numerical checks.

## Time the fixed batch on your GPU

Finish the base build first. Return to the repository root. Use the command for your GPU.

| Device | Command |
| --- | --- |
| H100 | `bash cuda/benchmark.sh h100` |
| B200 | `bash cuda/benchmark.sh b200` |

The [benchmark script](cuda/benchmark.sh#L5-L38) installs and checks the short-prompt kernels on the first run. The ordinary `build86.sh run` command continues to use the base worker.

The [timing program](cuda/verify157.py#L17-L39) starts once for each prompt order. The [batch timing loop](cuda/h100/cases11.py#L29-L79) warms up each worker and times eight batches per process. Each run checks the generated token IDs and score checksums against saved BF16 results.

Look for two `VERIFIED157` lines and the rate for 16,512 output tokens. Each total includes the time to process the prompts. The script saves the two local reports as `bench157-*.json` in the GPU’s runtime directory. Copy them elsewhere before repeating the test.

This command times D64 only. Use the [recorded results](benchmarks/fixed-batches.csv) to inspect the original comparison with tuned BF16, standard SGLang and vLLM.
