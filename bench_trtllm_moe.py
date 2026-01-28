"""
TensorRT-LLM MoE benchmark for FP4 and BF16

Run with:
  source .venv_trtllm/bin/activate && python bench_trtllm_moe.py --precision fp4
  source .venv_trtllm/bin/activate && python bench_trtllm_moe.py --precision bf16
"""

import argparse
import os
import pickle
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
os.environ["TRT_LLM_LOG_LEVEL"] = "ERROR"

import tensorrt_llm as _trtllm  # noqa: E402  # registers torch.ops.trtllm
del _trtllm

FLOAT4_E2M1_MAX = 6.0
FLOAT8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max

WARMUP = 20
REPEAT = 200
DTYPE = torch.bfloat16

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
MOE_CONFIGS = [
    (32, 4, 2880, 2880, "gpt-oss-20b-32e4t"),
    (32, 2, 2880, 2880, "gpt-oss-20b-32e2t"),
    (32, 8, 2880, 2880, "gpt-oss-20b-32e8t"),
    (256, 8, 2560, 8960, "deepseek-v3-scaled-256e8t"),
    (8, 2, 2880, 2880, "gpt-oss-small-8e2t"),
    (16, 4, 2880, 2880, "gpt-oss-small-16e4t"),
]


def align_to_128(dim: int) -> int:
    return ((dim + 127) // 128) * 128


def get_moe_tuning_params(num_experts: int, topk: int, moe_max_num_tokens: int = 65536):
    tune_max_num_tokens = min(moe_max_num_tokens, 16384 * num_experts // topk)
    min_latency_mode = False # From original repo! True seems to fail on blackwell
    return tune_max_num_tokens, min_latency_mode


def check_device_capability() -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "CUDA not available"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}")
    return True, f"sm{props.major}{props.minor}"


def simulate_topk_routing(
    batch_size: int, num_experts: int, topk: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    router_logits = torch.randn((batch_size, num_experts), device=device, dtype=DTYPE)
    topk_values, topk_indices = torch.topk(router_logits, k=topk, dim=-1)
    topk_weights = torch.softmax(topk_values.float(), dim=-1)
    token_selected_experts = topk_indices.to(torch.int32)
    token_final_scales = topk_weights.to(torch.float32)
    return token_selected_experts, token_final_scales


def make_weights_trtllm_bf16(
    num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    device = "cuda"
    w3_w1 = torch.randn((num_experts, inter_dim * 2, hidden_dim), device=device, dtype=dtype) / 10
    w2 = torch.randn((num_experts, hidden_dim, inter_dim), device=device, dtype=dtype) / 10
    return w3_w1, w2


def make_weights_trtllm_fp4(num_experts: int, hidden_dim: int, inter_dim: int) -> dict:
    device = "cuda"

    aligned_hidden = align_to_128(hidden_dim)
    aligned_inter = align_to_128(inter_dim)

    weight_vec_size = 16
    scaling_vector_size = 16
    block_scales_vec_size = 4

    w3_w1_shape = (num_experts, aligned_inter * 2, aligned_hidden // weight_vec_size)
    w2_shape = (num_experts, aligned_hidden, aligned_inter // weight_vec_size)

    w3_w1_scale_shape = (
        num_experts,
        aligned_inter * 2,
        aligned_hidden // scaling_vector_size // block_scales_vec_size,
    )
    w2_scale_shape = (
        num_experts,
        aligned_hidden,
        aligned_inter // scaling_vector_size // block_scales_vec_size,
    )

    w3_w1 = torch.randint(0, 256, w3_w1_shape, dtype=torch.int64, device=device)
    w2 = torch.randint(0, 256, w2_shape, dtype=torch.int64, device=device)

    w3_w1_scale = torch.randint(0, 256, w3_w1_scale_shape, dtype=torch.int32, device=device)
    w2_scale = torch.randint(0, 256, w2_scale_shape, dtype=torch.int32, device=device)

    fc31_input_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    fc2_input_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    fc31_alpha = torch.ones(num_experts, dtype=torch.float32, device=device)
    fc2_alpha = torch.ones(num_experts, dtype=torch.float32, device=device)

    return {
        "w3_w1": w3_w1,
        "w2": w2,
        "w3_w1_scale": w3_w1_scale,
        "w2_scale": w2_scale,
        "fc31_input_scale": fc31_input_scale,
        "fc2_input_scale": fc2_input_scale,
        "fc31_alpha": fc31_alpha,
        "fc2_alpha": fc2_alpha,
        "aligned_hidden": aligned_hidden,
        "aligned_inter": aligned_inter,
    }


def benchmark_trtllm_moe(
    batch_size: int, num_experts: int, topk: int, hidden_dim: int, inter_dim: int, quant_mode: str
) -> tuple[float, float, int, int]:
    device = "cuda"
    dtype = DTYPE

    token_selected_experts, token_final_scales = simulate_topk_routing(batch_size, num_experts, topk, device)

    if quant_mode == "fp4":
        from tensorrt_llm._torch.modules.fused_moe.quantization import FusedMoEQuantScalesNVFP4

        weights = make_weights_trtllm_fp4(num_experts, hidden_dim, inter_dim)
        aligned_hidden = weights["aligned_hidden"]
        aligned_inter = weights["aligned_inter"]

        hidden_states = torch.randn((batch_size, aligned_hidden), device=device, dtype=dtype) / 10

        quant_scales = FusedMoEQuantScalesNVFP4(
            fc1_act_global=weights["fc31_input_scale"],
            fc1_weight_block=weights["w3_w1_scale"],
            fc1_global=weights["fc31_alpha"],
            fc2_act_global=weights["fc2_input_scale"],
            fc2_weight_block=weights["w2_scale"],
            fc2_global=weights["fc2_alpha"],
        )

        x, input_sf = torch.ops.trtllm.fp4_quantize(
            hidden_states, weights["fc31_input_scale"], 16, False, True
        )

        tune_max_tokens, min_latency = get_moe_tuning_params(num_experts, topk)

        for _ in range(WARMUP):
            _ = torch.ops.trtllm.fused_moe(
                x, token_selected_experts, token_final_scales,
                weights["w3_w1"], None, weights["w2"], None, dtype,
                quant_scales=quant_scales, input_sf=input_sf,
                tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
                cluster_size=1, cluster_rank=0, enable_alltoall=False,
                use_deepseek_fp8_block_scale=False,
                min_latency_mode=min_latency, tune_max_num_tokens=tune_max_tokens,
            )
        torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            start = time.perf_counter()
            _ = torch.ops.trtllm.fused_moe(
                x, token_selected_experts, token_final_scales,
                weights["w3_w1"], None, weights["w2"], None, dtype,
                quant_scales=quant_scales, input_sf=input_sf,
                tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
                cluster_size=1, cluster_rank=0, enable_alltoall=False,
                use_deepseek_fp8_block_scale=False,
                min_latency_mode=min_latency, tune_max_num_tokens=tune_max_tokens,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    else:
        aligned_hidden = hidden_dim
        aligned_inter = inter_dim

        hidden_states = torch.randn((batch_size, hidden_dim), device=device, dtype=dtype) / 10
        w3_w1, w2 = make_weights_trtllm_bf16(num_experts, hidden_dim, inter_dim, dtype)

        quant_scales = tuple()
        tune_max_tokens, min_latency = get_moe_tuning_params(num_experts, topk)

        for _ in range(WARMUP):
            _ = torch.ops.trtllm.fused_moe(
                hidden_states, token_selected_experts, token_final_scales,
                w3_w1, None, w2, None, dtype,
                quant_scales=quant_scales, input_sf=None,
                tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
                cluster_size=1, cluster_rank=0, enable_alltoall=False,
                use_deepseek_fp8_block_scale=False,
                min_latency_mode=min_latency, tune_max_num_tokens=tune_max_tokens,
            )
        torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            start = time.perf_counter()
            _ = torch.ops.trtllm.fused_moe(
                hidden_states, token_selected_experts, token_final_scales,
                w3_w1, None, w2, None, dtype,
                quant_scales=quant_scales, input_sf=None,
                tp_size=1, tp_rank=0, ep_size=1, ep_rank=0,
                cluster_size=1, cluster_rank=0, enable_alltoall=False,
                use_deepseek_fp8_block_scale=False,
                min_latency_mode=min_latency, tune_max_num_tokens=tune_max_tokens,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), np.std(times), aligned_hidden, aligned_inter


def run_benchmark(precision: str = "fp4") -> dict:
    print(f"\nBenchmarking TensorRT-LLM MoE ({precision.upper()})...")

    supported, msg = check_device_capability()
    if not supported:
        raise RuntimeError(f"Device not supported: {msg}")
    print(f"Device: {msg}")

    if precision == "fp4":
        props = torch.cuda.get_device_properties(0)
        if props.major < 10:
            raise RuntimeError(f"FP4 requires sm100+, found sm{props.major}{props.minor}")

    results = {
        "framework": "trtllm",
        "precision": precision,
        "device_capability": msg,
        "dtype": str(DTYPE),
        "warmup": WARMUP,
        "repeat": REPEAT,
        "batch_sizes": BATCH_SIZES,
        "configs": {},
    }

    for num_experts, topk, hidden_dim, inter_dim, config_desc in MOE_CONFIGS:
        print(f"\nConfig: {config_desc} (E={num_experts}, topk={topk}, H={hidden_dim}, I={inter_dim})")
        config_key = config_desc

        results["configs"][config_key] = {
            "num_experts": num_experts,
            "topk": topk,
            "hidden_dim": hidden_dim,
            "inter_dim": inter_dim,
            "description": config_desc,
            "batch_results": {},
        }

        torch.cuda.empty_cache()

        for batch_size in BATCH_SIZES:
            print(f"  Batch size {batch_size}... ", end="", flush=True)
            try:
                mean_ms, std_ms, aligned_hidden, aligned_inter = benchmark_trtllm_moe(
                    batch_size, num_experts, topk, hidden_dim, inter_dim, precision
                )

                flops = batch_size * topk * (2 * hidden_dim * inter_dim * 2 + 2 * inter_dim * hidden_dim)
                tflops = flops * 1e-12 / (mean_ms * 1e-3)

                raw_flops = batch_size * topk * (
                    2 * aligned_hidden * aligned_inter * 2 + 2 * aligned_inter * aligned_hidden
                )
                raw_tflops = raw_flops * 1e-12 / (mean_ms * 1e-3)

                results["configs"][config_key]["batch_results"][batch_size] = {
                    "mean_ms": mean_ms,
                    "std_ms": std_ms,
                    "tflops": tflops,
                    "raw_tflops": raw_tflops,
                    "aligned_hidden": aligned_hidden,
                    "aligned_inter": aligned_inter,
                }

                if aligned_hidden != hidden_dim or aligned_inter != inter_dim:
                    print(f"{mean_ms:.4f} +/- {std_ms:.4f} ms ({tflops:.2f} eff / {raw_tflops:.2f} raw TFLOPS)")
                else:
                    print(f"{mean_ms:.4f} +/- {std_ms:.4f} ms ({tflops:.2f} TFLOPS)")

                torch.cuda.empty_cache()

            except Exception as e:
                print(f"FAILED: {e}")
                results["configs"][config_key]["batch_results"][batch_size] = {"error": str(e)}
                torch.cuda.empty_cache()

    return results


def save_results(results: dict, precision: str):
    filename = f"results_trtllm_moe_{precision}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {filename}")


def main():
    parser = argparse.ArgumentParser(description="TensorRT-LLM MoE benchmark")
    parser.add_argument("--precision", type=str, choices=["fp4", "bf16"], default="bf16")
    args = parser.parse_args()

    results = run_benchmark(args.precision)
    save_results(results, args.precision)


if __name__ == "__main__":
    main()
