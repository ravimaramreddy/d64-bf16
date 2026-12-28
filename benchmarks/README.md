# How to read the measurements

Run this command from the repository root to [recalculate the main comparisons](check.py) from the CSV files. It uses only the Python standard library.

```bash
uv run --offline --isolated --python '>=3.11' python -B benchmarks/check.py
```

I ran the experiments on December 25 and 26, 2026. I used decimal GB and MB. For Gemma, I counted the shared input and output weights once. I included the text model and excluded the image encoder.

## GPU memory and speed

The [fixed-batch results](measurements.csv) include the size of the text weights for each method. The BF16 weights used 23,532,068,352 bytes. D64 used 16,982,842,392 bytes, including references, offsets and exception entries. The difference was 6,549,225,960 bytes. Dividing by the original size gives 27.83%.

“Tuned BF16” means SGLang with the original weights and three changes. I combined attention operations with cache writes, combined addition with normalization and used a lookup table for GELU. D64 also changes the multiplication kernels. The timed D64 runs loaded extra kernels for selected prompt lengths. The two workers can also handle small batches differently. The measurements include both the cost of unpacking and the benefit of reading fewer bytes.

| File | What I measured |
| --- | --- |
| [Measurements](measurements.csv) | Summary of 78 results, including the original and tuned servers, weight sizes and separate memory tests. Blank fields indicate that the metric does not apply or was unavailable. |
| [Fixed batches](fixed-batches.csv) | 16 batches per GPU and method, across two processes. Each batch returned 1,032 tokens. I divided total output tokens by total seconds. |
| [H100 workloads](h100-workloads.csv) | 72 paired timings. I raised the context limit from 256 to 4,352 and repeated the short batch. This is why the eight-request gain differs slightly between the two tables. |
| [B200 overlap](b200-overlap.csv) | 24 follow-up trials. I tested whether the GPU could unpack the next matrix while it worked on the current one. Both methods used revised prompt processing and cache writes. |
| [Memory reads](memory-reads.csv) | Sequential reads of a 1 GiB array and timings for earlier multiplication kernels. The array test ran separately from Gemma. |

For the fixed batches, I included prompt processing, scheduling, token selection and the return of token IDs. I excluded model loading, conversion, warmup, tokenization and network time. I estimated the first token time with separate calls. I tuned the GPU settings on this batch.

For each H100 workload, both methods returned the same number of tokens. Divide the total tuned BF16 time by the total D64 time. Subtract one and multiply by 100 to get the percentage change in output rate.

## Mac and file experiments

| File | What I measured |
| --- | --- |
| [Binade runs](binade.csv) | Timings on an M3 Ultra. Each run used a 64-token prompt. I timed the next 128 output tokens after the first. |
| [Storage by matrix](binade-storage.csv) | The bytes that each format used for 337 matrices and the remaining vectors. |
| [D64 kernels](d64-kernels.csv) | Five timings per kernel for each of 62 comparisons on the Mac. The columns compare two ways to unpack D64. |
| [Exponents](exponents.csv) | Counts of BF16 bit patterns and exponent fields across Gemma’s matrices. These counts exclude the vectors. |
| [File sizes](file-sizes.csv) | Compression tests on Qwen2.5 0.5B Instruct. The last row is a calculated size. These tests measured storage only. |

The Mac comparison used [Binade R4](https://github.com/GuyShafir/binade/tree/b8a0afa207627244997388a7012759f17469545b#how-it-works) and an earlier D64 format. That version always chose the largest exponent in each block. It took 17.016 GB. Trying six references later reduced this to 16.983 GB.

I timed three prompts in both orders. For each format, I divided 1,536 output tokens by the total time over 12 runs. I used the faster default Binade settings. The six rows for alternative launch settings are separate.

D64 used 738,325,174 fewer bytes and generated 8.47% more tokens per second than Binade R4 in this test. The timings alone cannot separate the effects of the smaller weights and the different kernels.
