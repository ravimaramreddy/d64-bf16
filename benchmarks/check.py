"""Recalculate the published comparisons from the recorded runs. No GPU required."""

import csv
from collections import defaultdict
from functools import cache
from math import fsum, isclose
from pathlib import Path

DATA = Path(__file__).resolve().parent


@cache
def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, detail):
    if not condition:
        raise ValueError(f"Data check failed for {detail}")


def total(rows, column):
    return fsum(float(row[column]) for row in rows)


def group(rows, *columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[c] for c in columns)].append(row)
    return groups


def change(new, old):
    return 100 * (new / old - 1)


def summary(test, device, method):
    row, = [r for r in read("measurements") if (r["test"], r["device"], r["method"]) == (test, device, method)]
    return row


def check_rate(row, rate):
    # The summary CSV rounds rates to six decimal places.
    check(isclose(rate, float(row["output_tokens_s"]), abs_tol=0.00000051, rel_tol=0),
          (row["device"], row["method"], rate))


def gpu_batches():
    batches = group(read("fixed-batches"), "device", "method")
    check(len(batches) == 8, "eight GPU and method combinations")
    expected = {(str(p), str(b)) for p in (1, 2) for b in range(1, 9)}
    weights = {}
    for device in ("H100", "B200"):
        rates = {}
        for method in ("vLLM", "SGLang", "Tuned BF16", "D64"):
            runs = batches[device, method]
            check(len(runs) == 16 and {(r["process"], r["batch"]) for r in runs} == expected,
                  (device, method, "batch IDs"))
            check(all(int(r["output_tokens"]) == 8 * 129 for r in runs), "batch length")
            rate = total(runs, "output_tokens") / total(runs, "elapsed_s")
            row = summary("Fixed batch of 8", device, method)
            check_rate(row, rate)
            rates[method] = rate
            size = int(row["weight_bytes"])
            key = "D64" if method == "D64" else "BF16"
            check(weights.setdefault(key, size) == size, (device, method, "weight bytes"))
        print(f"{device}  {rates['Tuned BF16']:,.2f} tuned BF16 → {rates['D64']:,.2f} D64 tokens/s"
              f"  ({change(rates['D64'], rates['Tuned BF16']):+.2f}%)")
    saved = weights["BF16"] - weights["D64"]
    print(f"Text weights  {saved:,} bytes saved ({100 * saved / weights['BF16']:.2f}%)")
    return weights


def h100_workloads(weights):
    rows = read("h100-workloads")
    ids = {(int(r["run_order"]), int(r["position"])) for r in rows}
    check(len(rows) == 72 and ids == {(i, j) for i in (1, 2) for j in range(1, 37)}, "workload pairs")
    check(all(int(r["tuned_weight_bytes"]) == weights["BF16"] and
              int(r["d64_weight_bytes"]) == weights["D64"] for r in rows), "workload weight sizes")
    groups = group(rows, "requests", "input_tokens_each", "output_tokens_each")
    check(len(groups) == 8, "workload count")
    wins = sum(float(r["d64_ms"]) < float(r["tuned_bf16_ms"]) for r in rows)
    print(f"\nH100   D64 finished first in {wins}/{len(rows)} pairs")
    print("requests   input  output    change in tokens/s")
    for key in sorted(groups, key=lambda k: tuple(map(int, k))):
        runs = groups[key]
        # Each side produced the same number of tokens. The ratio of rates is the inverse time ratio.
        gain = change(total(runs, "tuned_bf16_ms"), total(runs, "d64_ms"))
        print(f"{key[0]:>8} {key[1]:>7} {key[2]:>7} {gain:>+13.1f}%")


def mac_comparison():
    times = group(read("binade"), "method")
    storage = read("binade-storage")
    rates, sizes = {}, {}
    for method, column in (("Binade R4", "binade_bytes"), ("D64", "d64_bytes")):
        runs = times[(method,)]
        check(len(runs) == 12 and all(int(r["timed_tokens_after_first"]) == 128 for r in runs),
              (method, "decode runs"))
        rates[method] = total(runs, "timed_tokens_after_first") / total(runs, "decode_seconds")
        row = summary("Binade comparison after first token", "M3 Ultra", method)
        check_rate(row, rates[method])
        sizes[method] = sum(int(r[column]) for r in storage)
        check(sizes[method] == int(row["weight_bytes"]) and
              all(int(r["weight_bytes"]) == sizes[method] for r in runs), (method, "Mac weight bytes"))
    saved = sizes["Binade R4"] - sizes["D64"]
    check(saved == sum(int(r["bytes_saved"]) for r in storage), "per-matrix savings")
    print(f"\nM3 Ultra  {rates['Binade R4']:.3f} Binade R4 → {rates['D64']:.3f} earlier D64 tokens/s"
          f"  ({change(rates['D64'], rates['Binade R4']):+.2f}%)")
    print(f"Text weights  {saved:,} bytes saved relative to Binade R4")


if __name__ == "__main__":
    weights = gpu_batches()
    h100_workloads(weights)
    mac_comparison()
