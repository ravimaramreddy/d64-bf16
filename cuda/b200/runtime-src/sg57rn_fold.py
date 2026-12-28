"""Single-CTA Gemma transition with FlashInfer's native two-warp sum order.

Use the same thread-to-column mapping, padded local reduction and butterfly
order as FlashInfer 0.7.7. Compare both outputs with the actual running
engine before allowing a benchmark. The paired run extends this to live data.
"""
import functools
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int64
import torch as t

from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import predicate_k, row_reduce_sum_multirow
from sg16rms import Residuals, require



import operator
from flashinfer.norm.utils import warp_reduce


@cute.jit
def two_part_sum(x: cute.TensorSSA, scratch: cute.Tensor) -> Float32:
    # Preserve the complete per-thread reduction and the first butterfly.
    # The second, padded butterfly starts with [a,b,0,...,0]. Its first
    # instruction computes a+b. Remaining steps only add positive zeros.
    local = x.reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
    total = warp_reduce(local, operator.add, width=32)
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    if lane == 0:
        scratch[0, warp] = total
    cute.arch.barrier()
    return scratch[0, 0] + scratch[0, 1]


class GemmaTransition57Fold:
    @cute.jit
    def __call__(self, z: cute.Tensor, w1: cute.Tensor, r: cute.Tensor, w2: cute.Tensor,
                 y: cute.Tensor, s: cute.Tensor, n: Int64, eps: Float32, stream):
        shape, stride = RMSNormKernel._make_tv_layout(64, 1, 8, 8)
        mapping = cute.make_layout(shape, stride=stride)
        self.forward(z, w1, r, w2, y, s, eps, mapping).launch(
            grid=[n, 1, 1], block=[64, 1, 1], smem=16, stream=stream, use_pdl=True)

    @cute.kernel
    def forward(self, z: cute.Tensor, w1: cute.Tensor, r: cute.Tensor, w2: cute.Tensor,
                y: cute.Tensor, s: cute.Tensor, eps: Float32, mapping: cute.Layout):
        lane, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        shared = cutlass.utils.SmemAllocator()
        partial = shared.allocate_tensor(Float32, cute.make_layout((1, 2)), byte_alignment=4)
        other = shared.allocate_tensor(Float32, cute.make_layout((1, 2)), byte_alignment=4)
        tile = (1, 4096)
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), z.element_type,
                                   num_bits_per_copy=128)
        thread = cute.make_tiled_copy(atom, mapping, tile).get_slice(lane)
        coords = cute.local_tile(cute.make_identity_tensor(z.shape), tile, (row, 0))
        allowed = predicate_k(thread.partition_S(coords), limit=3840)
        z_in = thread.partition_S(cute.local_tile(z, tile, (row, 0)))
        r_in = thread.partition_S(cute.local_tile(r, tile, (row, 0)))
        y_out = thread.partition_D(cute.local_tile(y, tile, (row, 0)))
        s_out = thread.partition_D(cute.local_tile(s, tile, (row, 0)))
        layout = cute.prepend(w1.layout, cute.make_layout((1,), stride=(0,)))
        weight1 = cute.make_tensor(w1.iterator, layout)
        weight2 = cute.make_tensor(w2.iterator, layout)
        a_in = thread.partition_S(cute.local_tile(weight1, tile, (0, 0)))
        b_in = thread.partition_S(cute.local_tile(weight2, tile, (0, 0)))
        raw = cute.make_fragment_like(z_in)
        skip = cute.make_fragment_like(r_in)
        a = cute.make_fragment_like(a_in)
        b = cute.make_fragment_like(b_in)
        # The tail of the second warp owns padding. Force zero for all four
        # operands, including the first gain used before the second reduction.
        raw.store(cute.zeros_like(raw, dtype=z.element_type))
        skip.store(cute.zeros_like(skip, dtype=z.element_type))
        a.store(cute.zeros_like(a, dtype=z.element_type))
        b.store(cute.zeros_like(b, dtype=z.element_type))
        # Gains are immutable. Activation and residual reads stay after the wait.
        cute.copy(atom, a_in, a, pred=allowed)
        cute.copy(atom, b_in, b, pred=allowed)
        cute.arch.griddepcontrol_wait()
        # The next kernel must wait before using any of this CTA's outputs.
        cute.arch.griddepcontrol_launch_dependents()
        cute.copy(atom, z_in, raw, pred=allowed)
        cute.copy(atom, r_in, skip, pred=allowed)
        x = raw.load().to(Float32)
        u = two_part_sum(x * x, partial)
        gain1 = cute.math.rsqrt(u / Float32(3840) + eps, fastmath=True)
        scaled = x * gain1 * (a.load().to(Float32) + Float32(1.0))
        # The first stock kernel rounds the post-norm output to BF16.
        # The second kernel reads it, adds the residual in FP32, stores the
        # rounded residual and uses the unrounded value for its own RMS.
        h = scaled.to(BFloat16).to(Float32) + skip.load().to(Float32)
        r_result = cute.make_fragment_like(s_out)
        r_result.store(h.to(BFloat16))
        cute.copy(atom, r_result, s_out, pred=allowed)
        v = two_part_sum(h * h, other)
        gain2 = cute.math.rsqrt(v / Float32(3840) + eps, fastmath=True)
        y_result = cute.make_fragment_like(y_out)
        y_result.store((h * gain2 * (b.load().to(Float32) + Float32(1.0))).to(BFloat16))
        cute.copy(atom, y_result, y_out, pred=allowed)


@functools.cache
def build():
    n = cute.sym_int(64)
    x = cute.runtime.make_fake_compact_tensor(BFloat16, (n, 3840),
                                                stride_order=(1, 0), assumed_align=16)
    w = cute.runtime.make_fake_compact_tensor(BFloat16, (3840,), assumed_align=16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(GemmaTransition57Fold(), x, w, x, w, x, x, Int64(1),
                        Float32(1e-6), stream, options="--enable-tvm-ffi")


class NativeResiduals(Residuals):
    def __init__(self):
        self.counts = None

    def run(self, z, post, skip, nxt):
        require(z.ndim == 2 and z.shape[1] == 3840 and skip.shape == z.shape and
                post.weight.shape == nxt.weight.shape == (3840,), "Unexpected transition layout")
        inputs = (z, post.weight, skip, nxt.weight)
        require(all(a.dtype == t.bfloat16 and a.device == z.device and a.is_cuda and
                    a.is_contiguous() and a.data_ptr() % 16 == 0 for a in inputs),
                "Expected aligned contiguous BF16 tensors")
        h, r = t.empty_like(z), t.empty_like(z)
        build()(*inputs, h, r, z.shape[0], 1e-6)
        return h, r

    def probes(self, layers):
        checks = super().probes(layers)
        require(all(c["hidden_differences"] == c["residual_differences"] == 0 for c in checks),
                ("Native-order sample mismatch", checks))
        return checks


if __name__ == "__main__":
    # Quick standalone check before paying for an engine launch.
    from sgl_kernel import gemma_rmsnorm, gemma_fused_add_rmsnorm

    class Layer:
        def __init__(self):
            self.weight = t.randn(3840, dtype=t.bfloat16, device="cuda")

        def __call__(self, x, r=None):
            if r is None:
                return gemma_rmsnorm(x, self.weight, 1e-6)
            gemma_fused_add_rmsnorm(x, r, self.weight, 1e-6)
            return x, r

    t.manual_seed(1789)
    with t.inference_mode():
        op = NativeResiduals()
        post, nxt = Layer(), Layer()
        for n in (1, 7, 8, 64, 256):
            z, skip = t.randn(2, n, 3840, dtype=t.bfloat16, device="cuda")
            pred = op.run(z, post, skip, nxt)
            ref = nxt(post(z), skip)
            errors = [int((u.view(t.int16) != v.view(t.int16)).sum())
                      for u, v in zip(pred, ref, strict=True)]
            print("Native RMS sample", n, errors, flush=True)
            require(errors == [0, 0], "Standalone native-order mismatch")
    print("SG16_NATIVE_RMS_OK", flush=True)
