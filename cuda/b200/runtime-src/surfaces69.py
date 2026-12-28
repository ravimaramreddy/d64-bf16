from unittest.mock import patch
from types import MethodType
import torch as t
from sg16weights import require

def defer_matrices():
    import sg16weights as weights
    from sglang.srt.model_loader.loader import DefaultModelLoader
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.models.gemma3_causal import Gemma3TextScaledWordEmbedding
    original=DefaultModelLoader.construct_model
    matrices=weights.matrices
    state={}

    def defer(method):
        def meta(*args,**kwargs):
            with t.device("meta"):
                return method(*args,**kwargs)
        return meta

    def construct(loader,**kwargs):
        require(not state and kwargs["model_config"].dtype==t.bfloat16,"Single-worker BF16 only")
        state["before_initialization"]=weights.memory()
        t.cuda.reset_peak_memory_stats()
        with patch.object(UnquantizedLinearMethod,"create_weights",defer(UnquantizedLinearMethod.create_weights)), \
             patch.object(Gemma3TextScaledWordEmbedding,"__init__",defer(Gemma3TextScaledWordEmbedding.__init__)):
            model=original(loader,**kwargs)
        pending={name for name,l,shape in matrices(model)
                 if tuple(l.weight.shape)==shape and l.weight.is_meta and l.weight.dtype==t.bfloat16}
        state["deferred"]=len(pending)
        require(len(pending)==193,("Expected 193 deferred BF16 matrices",len(pending)))
        return model

    DefaultModelLoader.construct_model=construct

def install_attention(model):
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc,window_write_locs,unwrap_write_loc,write_loc_is_physical
    import sg57kv_1 as sg36cu
    def forward(layer,positions,hidden_states,position_embeddings,forward_batch,**kwargs):
        if hidden_states.shape[0]!=8 or not forward_batch.forward_mode.is_decode():
            return layer.pre36(positions,hidden_states,position_embeddings,forward_batch,**kwargs)
        # FlashInfer's decode_backend is a string such as "fa2". Only the
        # hybrid wrapper stores an attention object there. Use SGLang's API.
        backend=get_attn_backend().resolve(forward_batch.forward_mode)
        family=type(backend).__name__
        require(family in ("TRTLLMHAAttnBackend","FlashAttentionBackend")
                and getattr(forward_batch,"dcp_kv_mask",None) is None,
                ("Unsupported backend",family))
        layer_id=layer.attn.layer_id
        target=backend.kv_layers.layer(layer_id)
        if family=="FlashAttentionBackend":
            buffers=backend.get_fused_kv_write_buffers(layer.attn,forward_batch)
            require(buffers is not None and backend.kv_cache_dtype==t.bfloat16,
                    "FlashAttention declined a token-major BF16 fused cache write")
            k,v,slots=buffers
        else:
            require(backend.data_type==t.bfloat16,"Need BF16 TRTLLM cache")
            # TRTLLM lacks a fused writer API. Follow its own store path.
            loc_info=KVWriteLoc.for_batch(forward_batch,window_locs=window_write_locs(
                         backend.runner_ids,backend.forward_metadata.swa_out_cache_loc))
            entry=loc_info if target.plain else target._write_loc(layer.attn,loc_info)
            if getattr(target.view,"requires_physical_write_loc",False):
                require(write_loc_is_physical(entry),"Missing physical KV indices")
            slots,_,_=unwrap_write_loc(entry)
            k,v=backend.kv_layers.read(layer_id).kv()
        require(slots.ndim==1 and slots.numel()==8 and k.data_ptr()!=v.data_ptr(),
                ("Unexpected cache layout",slots.shape,k.shape,v.shape))
        x,_=layer.qkv_proj(hidden_states)
        c,s=(z.reshape(-1,256) for z in position_embeddings)
        q=sg36cu.fused(layer,x,c,s,k,v,slots)
        out=layer.attn(q,None,None,forward_batch=forward_batch,save_kv_cache=False)
        return layer.o_proj(out.reshape(-1,4096))[0]
    for block in model.model.layers:
        layer=block.self_attn
        layer.pre36=layer.forward_native
        layer.forward_native=MethodType(forward,layer)

