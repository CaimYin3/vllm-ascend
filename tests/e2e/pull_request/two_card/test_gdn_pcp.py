# SPDX-License-Identifier: Apache-2.0
"""Two-rank checks for the TP1 packed GDN path without model checkpoints."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_pcp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.utils.network_utils import get_open_port

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


def _pcp_worker(rank, port, check, args):
    torch.npu.set_device(rank)
    config = VllmConfig(parallel_config=ParallelConfig(prefill_context_parallel_size=2))
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(2, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
        try:
            initialize_model_parallel(prefill_context_model_parallel_size=2, backend="hccl")
            check(rank, config, get_pcp_group(), *args)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _run_pcp_check(check, *args):
    if torch.npu.device_count() < 2:
        pytest.skip("Requires two NPUs")
    mp.spawn(_pcp_worker, args=(get_open_port(), check, args), nprocs=2)


@torch.inference_mode()
def _check_prequant(rank, _config, pcp_group, quant_type):
    from vllm_ascend.attention.gdn import (
        _can_prequant_pcp_gdn_projections,
        _prequant_pcp_all_gather,
        _project_packed_qkvz_ba,
    )
    from vllm_ascend.ops.head_parallel import HeadParallelMergedColumnLinear
    from vllm_ascend.quantization.method_adapters import AscendLinearMethod
    from vllm_ascend.quantization.methods import get_scheme_class

    scheme_cls = get_scheme_class(quant_type, "linear")
    assert scheme_cls is not None
    torch.manual_seed(26534 + rank)
    width = 256

    def projection(sizes):
        layer = HeadParallelMergedColumnLinear(width, sizes, bias=False)
        scheme = scheme_cls()
        layer.quant_method = AscendLinearMethod(scheme)
        # Generate checkpoint-layout weights, then use the real INT8 or MXFP8 weight transform.
        weight = torch.randn(layer.output_size_per_partition, width, dtype=torch.bfloat16, device="npu")
        packed = scheme.prepare_input_for_overlap(layer, weight)
        assert packed is not None and packed.scale is not None
        layer.weight = torch.nn.Parameter(packed.quantized, requires_grad=False)
        layer.weight_scale = packed.scale.reshape(weight.shape[0], -1)
        if quant_type == "W8A8_DYNAMIC":
            layer.weight_offset = torch.zeros_like(layer.weight_scale)
        layer.quant_method.process_weights_after_loading(layer)
        return layer

    qkvz, ba = projection([128] * 4), projection([32] * 2)
    # Different row magnitudes expose scale permutations even across the rank boundary.
    local = torch.randn(8, width) * torch.exp2(torch.arange(8, dtype=torch.float32) + 8 * rank - 8)[:, None]
    if rank == 1:
        local[-1].zero_()
    local = local.to(device="npu", dtype=torch.bfloat16)
    assert _can_prequant_pcp_gdn_projections(qkvz, ba, local)

    # Match the original gather, restore and quantize order for a head/tail split.
    restore = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7], device="npu")
    dense = pcp_group.all_gather(local, dim=0).index_select(0, restore)
    reference = qkvz.quant_method.quant_method.prepare_input_for_overlap(qkvz, dense)
    expected_qkvz, expected_ba = qkvz(dense)[0], ba(dense)[0]
    packet = _prequant_pcp_all_gather(qkvz, local, pcp_group)
    assert reference is not None and packet is not None
    assert reference.scale is not None and packet.scale is not None
    actual_qkvz, actual_ba = _project_packed_qkvz_ba(qkvz, ba, packet)

    def row_bytes(tensor):
        # A 1-D FP32 scale needs an explicit row axis before the byte view.
        return tensor.reshape(restore.numel(), -1).contiguous().view(torch.uint8).cpu()

    for actual, expected in ((packet.quantized, reference.quantized), (packet.scale, reference.scale)):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        torch.testing.assert_close(row_bytes(actual)[restore.cpu()], row_bytes(expected))
    torch.testing.assert_close(actual_qkvz.index_select(0, restore).cpu(), expected_qkvz.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(actual_ba.index_select(0, restore).cpu(), expected_ba.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("quant_type", ["W8A8_DYNAMIC", "W8A8_MXFP8"])
def test_gdn_pcp_prequant(quant_type):
    if quant_type == "W8A8_MXFP8" and get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("MXFP8 matmul requires Ascend 950")
    _run_pcp_check(_check_prequant, quant_type)


@torch.inference_mode()
def _check_piecewise(rank, _config, pcp_group):
    from vllm_ascend.attention import gdn  # noqa: F401
    from vllm_ascend.ops.triton.qwen4_exp.gdn_layer_norm_scatter import gdn_layer_norm_scatter_npu

    # Keep the real packed prepare, gated norm and HCCL ops. Use V as a
    # deterministic recurrent result to isolate row order from state updates.
    prefix = "layers.0.linear_attn"
    core = torch.empty((8, 16, 128), dtype=torch.bfloat16, device="npu")
    weight = core.new_ones((128,))
    ba = core.new_zeros((8, 32))
    metadata = SimpleNamespace(
        pcp_local_idx=torch.empty(4, dtype=torch.long, device="npu"),
        pcp_local_mask=torch.empty(4, dtype=torch.bool, device="npu"),
    )

    def norm(qkv, _b, _a, out, *, z, norm_scatter_out, norm_scatter_idx, norm_scatter_mask, restore_idx):
        live = metadata.num_actual_tokens
        values = qkv[:live, -2048:].view(live, 16, 128)
        scatter = norm_scatter_out is not None
        gdn_layer_norm_scatter_npu(
            values,
            z,
            weight,
            1e-6,
            norm_scatter_idx,
            norm_scatter_mask,
            out=norm_scatter_out if scatter else out[:live],
            restore_idx=restore_idx if scatter else restore_idx[:live],
        )

    layer = SimpleNamespace(key_dim=2048, value_dim=4096, num_v_heads=32, head_v_dim=128, tp_size=2, _forward_core=norm)
    ctx = ForwardContext(no_compile_layers={prefix: layer}, attn_metadata={prefix: metadata}, slot_mapping={})
    counts = torch.zeros(2, device="npu", dtype=torch.int32)

    def counted(op, index):
        def run(*args, **kwargs):
            # Record a device increment in the graph so every replay is counted.
            counts[index : index + 1].add_(1)
            return op(*args, **kwargs)

        return run

    def reduce():
        return torch.ops.vllm.pcp_reduce_scatter_or_select(core.flatten(1), 2, prefix)

    dummy = ([0, 1, 2, 3], [0, 1, 2, 3])
    unique = ([0, 1, 6, 7], [2, 3, 4, 5])
    mixed = ([0, 1, 4, -1], [0, 2, 3, -1])
    stream = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    stream.wait_stream(torch.npu.current_stream())
    with (
        torch.npu.stream(stream),
        override_forward_context(ctx),
        patch.object(pcp_group, "all_reduce", counted(pcp_group.all_reduce, 0)),
        patch.object(pcp_group, "reduce_scatter", counted(pcp_group.reduce_scatter, 1)),
    ):
        for step, layout in enumerate((dummy, unique, mixed, unique)):
            rows = layout[0] + layout[1]
            live = max(rows) + 1
            metadata.num_actual_tokens = live
            metadata.pcp_has_unique_rows = layout == unique
            indices = torch.tensor(rows, device="npu")
            metadata.pcp_scatter_idx = indices.clamp_min(0)
            metadata.pcp_scatter_mask = indices >= 0
            metadata.pcp_local_idx.copy_(metadata.pcp_scatter_idx.chunk(2)[rank])
            metadata.pcp_local_mask.copy_(metadata.pcp_scatter_mask.chunk(2)[rank])
            restore = [rows.index(i) for i in range(live)]
            metadata.pcp_restore_idx = torch.tensor(restore + [0] * (8 - live), device="npu")
            # Distinct gates expose stale token ownership, even on the second unique batch.
            qkvz = core.new_ones((8, 6144))
            qkvz[:, -2048:] = (indices[:, None] + 1 + step + rank).to(core.dtype)
            for mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
                ctx.cudagraph_runtime_mode = mode
                torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output(qkvz, ba, core, prefix, False, True)
                if mode == CUDAGraphMode.NONE:
                    counts.zero_()
                    expected = reduce().clone()
                    assert counts.tolist() == ([0, 1] if layout == unique else [1, 0])
                    continue
                if step == 0:
                    reduce()
                    torch.npu.synchronize()
                    with torch.npu.graph(graph, stream=stream):
                        result = reduce()
                counts.zero_()
                graph.replay()
                assert counts.tolist() == [1, 0]
                torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)
                if layout == mixed:
                    assert not result[-1].cpu().any()


def test_gdn_pcp_piecewise_replay():
    _run_pcp_check(_check_piecewise)
