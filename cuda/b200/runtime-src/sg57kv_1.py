import functools
import json
from pathlib import Path
import sys

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int64, Int32
import torch as t
from flashinfer.norm.kernels.rmsnorm import RMSNormKernel
from flashinfer.norm.utils import row_reduce_sum_multirow
from sg16weights import require

SMOKE = Path("sg22qk-smoke.json")
KEY = "cute-qk-native-order"
TRIALS = 128


class NativeQK57W1:
    @cute.jit
    def __call__(self, data: cute.Tensor, qw: cute.Tensor, kw: cute.Tensor,
                 cos: cute.Tensor, sin: cute.Tensor, q: cute.Tensor, k: cute.Tensor,
                 v: cute.Tensor, slots: cute.Tensor, capacity: Int64, n: Int64, eps: Float32, stream):
        # Four warps per CTA. Each warp owns one complete 256-wide head.
        shape, stride = RMSNormKernel._make_tv_layout(32, 1, 8, 1)
        mapping = cute.make_layout(shape, stride=stride)
        self.forward(data, qw, kw, cos, sin, q, k, v, slots, capacity, eps, mapping).launch(
            grid=[24*n, 1, 1], block=[32, 1, 1], smem=16, stream=stream, use_pdl=True)

    @cute.kernel
    def forward(self, data: cute.Tensor, qw: cute.Tensor, kw: cute.Tensor,
                cos: cute.Tensor, sin: cute.Tensor, q: cute.Tensor, k: cute.Tensor,
                v: cute.Tensor, slots: cute.Tensor, capacity: Int64, eps: Float32, mapping: cute.Layout):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = tid % 32
        shared = cutlass.utils.SmemAllocator()
        scratch = shared.allocate_tensor(Float32, cute.make_layout((1, 1)), byte_alignment=4)
        token = bid // 24
        head = (bid % 24) * 1 + tid // 32
        tile = (1, 256)
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), data.element_type,
                                   num_bits_per_copy=128)
        thread = cute.make_tiled_copy(atom, mapping, tile).get_slice(lane)
        x_in = thread.partition_S(cute.local_tile(data, tile, (token*32 + head, 0)))
        c_in = thread.partition_S(cute.local_tile(cos, tile, (token, 0)))
        s_in = thread.partition_S(cute.local_tile(sin, tile, (token, 0)))
        x_reg = cute.make_fragment_like(x_in)
        w_reg = cute.make_fragment_like(x_in)
        c_reg = cute.make_fragment_like(x_in)
        s_reg = cute.make_fragment_like(x_in)
        cute.arch.griddepcontrol_wait()
        cute.copy(atom, x_in, x_reg)
        cute.copy(atom, c_in, c_reg)
        cute.copy(atom, s_in, s_reg)
        if head < 16:
            cute.copy(atom, thread.partition_S(cute.local_tile(qw, tile, (0, 0))), w_reg)
        else:
            cute.copy(atom, thread.partition_S(cute.local_tile(kw, tile, (0, 0))), w_reg)
        x = x_reg.load().to(Float32)
        total = row_reduce_sum_multirow(x*x, 32, scratch, None, 1)
        scale = cute.math.rsqrt(total / Float32(256) + eps, fastmath=True)
        val = (x * scale * (w_reg.load().to(Float32) + Float32(1.0))).to(BFloat16).to(Float32)
        # Rotate the second half against the first. Preserve the sign of zero.
        rounded = cute.make_rmem_tensor(val.shape, Float32)
        rounded.store(val)
        other = cute.make_rmem_tensor(val.shape, Float32)
        for j in cutlass.range_constexpr(8):
            partner = cute.arch.shuffle_sync_bfly(rounded[j], offset=16)
            other[j] = partner * Float32((lane // 16)*2 - 1)
        result = cute.make_fragment_like(x_in)
        result.store((val*c_reg.load().to(Float32) + other.load()*s_reg.load().to(Float32)).to(BFloat16))
        if head < 16:
            cute.copy(atom, result, thread.partition_D(cute.local_tile(q, tile, (token*16 + head, 0))))
        else:
            # The model backend supplies physical write slots for each layer.
            slot = Int64(slots[token])
            if (slot >= Int64(0)) & (slot < capacity):
                target = slot * Int64(8) + Int64(head-16)
                v_in = thread.partition_S(cute.local_tile(data, tile, (token*32 + head+8, 0)))
                raw = cute.make_fragment_like(v_in)
                cute.copy(atom, v_in, raw)
                cute.copy(atom, result, thread.partition_D(cute.local_tile(k, tile, (target, 0))))
                cute.copy(atom, raw, thread.partition_D(cute.local_tile(v, tile, (target, 0))))
        cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def build(dtype):
    def matrix(rows):
        return cute.runtime.make_fake_compact_tensor(BFloat16, (rows, 256),
                       stride_order=(1, 0), assumed_align=16)
    n = cute.sym_int(64)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    slots = cute.runtime.make_fake_compact_tensor(Int64 if dtype == t.int64 else Int32,
                      (n,), assumed_align=8 if dtype == t.int64 else 4)
    return cute.compile(NativeQK57W1(), matrix(cute.sym_int(64)), matrix(1), matrix(1),
                        matrix(n), matrix(n), matrix(cute.sym_int(64)), matrix(cute.sym_int(64)),
                        matrix(cute.sym_int(64)), slots, Int64(1), Int64(1), Float32(1e-6), stream, options="--enable-tvm-ffi")



def fused(layer, x, cos, sin, kcache, vcache, slots):
    n=x.shape[0]
    require(x.shape==(n,8192) and cos.shape==sin.shape==(n,256), "Unexpected QKV source")
    require(kcache.shape==vcache.shape and kcache.shape[1:]==(8,256)
            and slots.shape==(n,) and slots.dtype in (t.int64,t.int32)
            and slots.device==x.device and slots.is_contiguous(), "Incompatible K/V locations")
    require(all(v.is_contiguous() and v.device==x.device and v.data_ptr()%16==0
                and v.dtype==t.bfloat16 for v in
                (kcache,vcache,x,cos,sin,layer.q_norm.weight,layer.k_norm.weight)), "Bad KV buffers")
    q=x.new_empty((n,16,256))
    build(slots.dtype)(x.view(-1,256),layer.q_norm.weight.view(1,256),layer.k_norm.weight.view(1,256),
                       cos,sin,q.view(-1,256),kcache.view(-1,256),vcache.view(-1,256),
                       slots,kcache.shape[0],n,1e-6)
    return q
