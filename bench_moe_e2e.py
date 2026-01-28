"""
End-to-end MoE kernel benchmark: vLLM vs SGLang (FP4 and BF16)

Compares full MoE layer execution including top-K routing, expert selection,
FP4/BF16 GEMM computation, and result aggregation.

Run separately in each environment:
  vLLM:   source .venv_vllm/bin/activate && python bench_moe_e2e.py --framework vllm --precision fp4
  SGLang: source .venv_sglang/bin/activate && python bench_moe_e2e.py --framework sglang --precision fp4

Then merge: python bench_moe_e2e.py --merge --precision fp4
"""

import argparse
import os
import pickle
import time
from unittest.mock import Mock

import numpy as np
import torch

try:
    from sglang.srt import server_args
    mock_args = Mock()
    mock_args.enable_deterministic_inference = False
    server_args.get_global_server_args = lambda: mock_args
except ImportError:
    pass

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


def check_device_capability() -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "CUDA not available"
    props = torch.cuda.get_device_properties(0)
    return True, f"sm{props.major}{props.minor}"


def make_weights_vllm_fp4(
    num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype
) -> tuple[tuple, tuple]:
    from vllm import _custom_ops as ops

    device = "cuda"
    w1_bf16 = torch.randn((num_experts, inter_dim * 2, hidden_dim), device=device, dtype=dtype) / 10
    w2_bf16 = torch.randn((num_experts, hidden_dim, inter_dim), device=device, dtype=dtype) / 10

    w1_list, w1_scale_list = [], []
    w2_list, w2_scale_list = [], []

    for e in range(num_experts):
        w1_amax = torch.abs(w1_bf16[e]).max().to(torch.float32)
        w1_global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w1_amax
        w1_fp4, w1_scale = ops.scaled_fp4_quant(w1_bf16[e], w1_global_scale)
        w1_list.append(w1_fp4)
        w1_scale_list.append((w1_scale, w1_global_scale))

        w2_amax = torch.abs(w2_bf16[e]).max().to(torch.float32)
        w2_global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w2_amax
        w2_fp4, w2_scale = ops.scaled_fp4_quant(w2_bf16[e], w2_global_scale)
        w2_list.append(w2_fp4)
        w2_scale_list.append((w2_scale, w2_global_scale))

    w1_q = torch.stack(w1_list)
    w1_blockscale = torch.stack([w[0] for w in w1_scale_list])
    w1_globalscale = torch.tensor([w[1] for w in w1_scale_list], dtype=torch.float32, device=device)

    w2_q = torch.stack(w2_list)
    w2_blockscale = torch.stack([w[0] for w in w2_scale_list])
    w2_globalscale = torch.tensor([w[1] for w in w2_scale_list], dtype=torch.float32, device=device)

    return (w1_q, w1_blockscale, w1_globalscale), (w2_q, w2_blockscale, w2_globalscale)


def make_weights_vllm_bf16(
    num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    device = "cuda"
    w1_bf16 = torch.randn((num_experts, inter_dim * 2, hidden_dim), device=device, dtype=dtype) / 10
    w2_bf16 = torch.randn((num_experts, hidden_dim, inter_dim), device=device, dtype=dtype) / 10
    return w1_bf16, w2_bf16


def make_weights_sglang_fp4(
    num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype
) -> tuple[tuple, tuple]:
    from sgl_kernel import scaled_fp4_quant

    device = "cuda"
    w1_bf16 = torch.randn((num_experts, inter_dim * 2, hidden_dim), device=device, dtype=dtype) / 10
    w2_bf16 = torch.randn((num_experts, hidden_dim, inter_dim), device=device, dtype=dtype) / 10

    w1_list, w1_scale_list, w1_gs_list = [], [], []
    w2_list, w2_scale_list, w2_gs_list = [], [], []

    for e in range(num_experts):
        w1_amax = torch.abs(w1_bf16[e]).max().to(torch.float32)
        w1_global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w1_amax
        w1_fp4, w1_scale = scaled_fp4_quant(w1_bf16[e], w1_global_scale)
        w1_list.append(w1_fp4)
        w1_scale_list.append(w1_scale)
        w1_gs_list.append(w1_global_scale)

        w2_amax = torch.abs(w2_bf16[e]).max().to(torch.float32)
        w2_global_scale = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / w2_amax
        w2_fp4, w2_scale = scaled_fp4_quant(w2_bf16[e], w2_global_scale)
        w2_list.append(w2_fp4)
        w2_scale_list.append(w2_scale)
        w2_gs_list.append(w2_global_scale)

    w1_q = torch.stack(w1_list)
    w1_blockscale = torch.stack(w1_scale_list)
    w1_globalscale = torch.tensor(w1_gs_list, dtype=torch.float32, device=device)

    w2_q = torch.stack(w2_list)
    w2_blockscale = torch.stack(w2_scale_list)
    w2_globalscale = torch.tensor(w2_gs_list, dtype=torch.float32, device=device)

    return (w1_q, w1_blockscale, w1_globalscale), (w2_q, w2_blockscale, w2_globalscale)


def make_weights_sglang_bf16(
    num_experts: int, hidden_dim: int, inter_dim: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    device = "cuda"
    w1_bf16 = torch.randn((num_experts, inter_dim * 2, hidden_dim), device=device, dtype=dtype) / 10
    w2_bf16 = torch.randn((num_experts, hidden_dim, inter_dim), device=device, dtype=dtype) / 10
    return w1_bf16, w2_bf16


def benchmark_vllm_moe(
    batch_size: int, num_experts: int, topk: int, hidden_dim: int, inter_dim: int, quant_mode: str
) -> tuple[float, float]:
    from vllm.model_executor.layers.fused_moe import fused_topk
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    from vllm.v1.worker.workspace import init_workspace_manager

    device = "cuda"
    dtype = DTYPE

    init_workspace_manager(torch.device(device))

    hidden_states = torch.randn((batch_size, hidden_dim), device=device, dtype=dtype) / 10
    router_logits = torch.randn((batch_size, num_experts), device=device, dtype=dtype)

    if quant_mode == "fp4":
        from vllm.model_executor.layers.fused_moe.cutlass_moe import cutlass_moe_fp4
        from vllm.model_executor.layers.fused_moe.config import nvfp4_moe_quant_config

        (w1_q, w1_blockscale, w1_gs), (w2_q, w2_blockscale, w2_gs) = make_weights_vllm_fp4(
            num_experts, hidden_dim, inter_dim, dtype
        )

        a1_gs = torch.ones((num_experts,), device=device, dtype=torch.float32)
        a2_gs = torch.ones((num_experts,), device=device, dtype=torch.float32)

        for _ in range(WARMUP):
            topk_weights, topk_ids, _ = fused_topk(hidden_states, router_logits, topk, renormalize=False)
            quant_config = nvfp4_moe_quant_config(
                g1_alphas=(1 / w1_gs), g2_alphas=(1 / w2_gs),
                a1_gscale=a1_gs, a2_gscale=a2_gs,
                w1_scale=w1_blockscale, w2_scale=w2_blockscale,
            )
            _ = cutlass_moe_fp4(
                a=hidden_states, w1_fp4=w1_q, w2_fp4=w2_q,
                topk_weights=topk_weights, topk_ids=topk_ids,
                quant_config=quant_config,
                m=batch_size, n=inter_dim, k=hidden_dim, e=num_experts,
            )
        torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            start = time.perf_counter()
            topk_weights, topk_ids, _ = fused_topk(hidden_states, router_logits, topk, renormalize=False)
            quant_config = nvfp4_moe_quant_config(
                g1_alphas=(1 / w1_gs), g2_alphas=(1 / w2_gs),
                a1_gscale=a1_gs, a2_gscale=a2_gs,
                w1_scale=w1_blockscale, w2_scale=w2_blockscale,
            )
            _ = cutlass_moe_fp4(
                a=hidden_states, w1_fp4=w1_q, w2_fp4=w2_q,
                topk_weights=topk_weights, topk_ids=topk_ids,
                quant_config=quant_config,
                m=batch_size, n=inter_dim, k=hidden_dim, e=num_experts,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    else:
        w1, w2 = make_weights_vllm_bf16(num_experts, hidden_dim, inter_dim, dtype)

        for _ in range(WARMUP):
            topk_weights, topk_ids, _ = fused_topk(hidden_states, router_logits, topk, renormalize=False)
            _ = fused_experts(
                hidden_states=hidden_states, w1=w1, w2=w2,
                topk_weights=topk_weights, topk_ids=topk_ids, inplace=False,
            )
        torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            start = time.perf_counter()
            topk_weights, topk_ids, _ = fused_topk(hidden_states, router_logits, topk, renormalize=False)
            _ = fused_experts(
                hidden_states=hidden_states, w1=w1, w2=w2,
                topk_weights=topk_weights, topk_ids=topk_ids, inplace=False,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), np.std(times)


def benchmark_sglang_moe(
    batch_size: int, num_experts: int, topk: int, hidden_dim: int, inter_dim: int, quant_mode: str
) -> tuple[float, float]:
    from sglang.srt.layers.moe.topk import TopKConfig, select_experts
    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts

    device = "cuda"
    dtype = DTYPE

    hidden_states = torch.randn((batch_size, hidden_dim), device=device, dtype=dtype) / 10
    router_logits = torch.randn((batch_size, num_experts), device=device, dtype=dtype)

    topk_config = TopKConfig(top_k=topk, renormalize=True, use_grouped_topk=False)

    if quant_mode == "fp4":
        from sglang.srt.layers.moe.cutlass_moe import cutlass_moe_fp4
        from sglang.srt.layers.moe.cutlass_moe_params import CutlassMoEParams, CutlassMoEType

        (w1_q, w1_blockscale, w1_gs), (w2_q, w2_blockscale, w2_gs) = make_weights_sglang_fp4(
            num_experts, hidden_dim, inter_dim, dtype
        )

        a1_gs = torch.ones((num_experts,), device=device, dtype=torch.float32)
        a2_gs = torch.ones((num_experts,), device=device, dtype=torch.float32)
        w1_alphas = 1.0 / w1_gs
        w2_alphas = 1.0 / w2_gs

        params = CutlassMoEParams(
            cutlass_moe_type=CutlassMoEType.BlockscaledFP4,
            device=torch.device("cuda"),
            num_experts=num_experts,
            intermediate_size_per_partition=inter_dim,
            hidden_size=hidden_dim,
        )

        for _ in range(WARMUP):
            topk_weights, topk_ids, _ = select_experts(
                hidden_states=hidden_states, router_logits=router_logits, topk_config=topk_config,
            )
            _ = cutlass_moe_fp4(
                a=hidden_states, a1_gscale=a1_gs,
                w1_fp4=w1_q, w1_blockscale=w1_blockscale, w1_alphas=w1_alphas,
                a2_gscale=a2_gs, w2_fp4=w2_q, w2_blockscale=w2_blockscale, w2_alphas=w2_alphas,
                topk_weights=topk_weights, topk_ids=topk_ids, params=params,
            )
        torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            start = time.perf_counter()
            topk_weights, topk_ids, _ = select_experts(
                hidden_states=hidden_states, router_logits=router_logits, topk_config=topk_config,
            )
            _ = cutlass_moe_fp4(
                a=hidden_states, a1_gscale=a1_gs,
                w1_fp4=w1_q, w1_blockscale=w1_blockscale, w1_alphas=w1_alphas,
                a2_gscale=a2_gs, w2_fp4=w2_q, w2_blockscale=w2_blockscale, w2_alphas=w2_alphas,
                topk_weights=topk_weights, topk_ids=topk_ids, params=params,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    else:
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        w1, w2 = make_weights_sglang_bf16(num_experts, hidden_dim, inter_dim, dtype)
        moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts, num_local_experts=num_experts, top_k=topk,
        )

        for _ in range(WARMUP):
            topk_weights, topk_ids, _ = select_experts(
                hidden_states=hidden_states, router_logits=router_logits, topk_config=topk_config,
            )
            topk_output = (topk_weights, topk_ids, None)
            _ = fused_experts(
                hidden_states=hidden_states, w1=w1, w2=w2,
                topk_output=topk_output, moe_runner_config=moe_runner_config,
            )
        torch.cuda.synchronize()

        times = []
        for _ in range(REPEAT):
            start = time.perf_counter()
            topk_weights, topk_ids, _ = select_experts(
                hidden_states=hidden_states, router_logits=router_logits, topk_config=topk_config,
            )
            topk_output = (topk_weights, topk_ids, None)
            _ = fused_experts(
                hidden_states=hidden_states, w1=w1, w2=w2,
                topk_output=topk_output, moe_runner_config=moe_runner_config,
            )
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    return np.mean(times), np.std(times)


def run_benchmark(framework: str, precision: str = "fp4") -> dict:
    print(f"\nBenchmarking {framework.upper()} MoE ({precision.upper()})...")

    supported, msg = check_device_capability()
    if not supported:
        raise RuntimeError(f"Device not supported: {msg}")
    print(f"Device: {msg}")

    if precision == "fp4":
        props = torch.cuda.get_device_properties(0)
        if props.major < 10:
            raise RuntimeError(f"FP4 requires sm100+, found sm{props.major}{props.minor}")

    bench_fn = benchmark_vllm_moe if framework == "vllm" else benchmark_sglang_moe

    results = {
        "framework": framework,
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
                mean_ms, std_ms = bench_fn(batch_size, num_experts, topk, hidden_dim, inter_dim, precision)

                flops = batch_size * topk * (2 * hidden_dim * inter_dim * 2 + 2 * inter_dim * hidden_dim)
                tflops = flops * 1e-12 / (mean_ms * 1e-3)

                results["configs"][config_key]["batch_results"][batch_size] = {
                    "mean_ms": mean_ms,
                    "std_ms": std_ms,
                    "tflops": tflops,
                }

                print(f"{mean_ms:.4f} +/- {std_ms:.4f} ms ({tflops:.2f} TFLOPS)")
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"FAILED: {e}")
                results["configs"][config_key]["batch_results"][batch_size] = {"error": str(e)}
                torch.cuda.empty_cache()

    return results


def save_results(results: dict, framework: str, precision: str):
    filename = f"results_{framework}_moe_{precision}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(results, f)
    print(f"\nResults saved to {filename}")


def merge_results(precision: str = "fp4"):
    print(f"\nMerging {precision.upper()} results...")

    vllm_file = f"results_vllm_moe_{precision}.pkl"
    sglang_file = f"results_sglang_moe_{precision}.pkl"

    if not os.path.exists(vllm_file):
        raise FileNotFoundError(f"{vllm_file} not found")
    if not os.path.exists(sglang_file):
        raise FileNotFoundError(f"{sglang_file} not found")

    with open(vllm_file, "rb") as f:
        vllm_results = pickle.load(f)
    with open(sglang_file, "rb") as f:
        sglang_results = pickle.load(f)

    summary = {
        "precision": precision,
        "vllm": vllm_results,
        "sglang": sglang_results,
        "comparison": {},
    }

    for config_key in vllm_results["configs"]:
        if config_key not in sglang_results["configs"]:
            continue

        vllm_cfg = vllm_results["configs"][config_key]
        sglang_cfg = sglang_results["configs"][config_key]

        comparison = {
            "description": vllm_cfg["description"],
            "num_experts": vllm_cfg["num_experts"],
            "topk": vllm_cfg["topk"],
            "hidden_dim": vllm_cfg["hidden_dim"],
            "inter_dim": vllm_cfg["inter_dim"],
            "batch_comparison": {},
        }

        for batch_size in BATCH_SIZES:
            if batch_size not in vllm_cfg["batch_results"] or batch_size not in sglang_cfg["batch_results"]:
                continue

            vllm_res = vllm_cfg["batch_results"][batch_size]
            sglang_res = sglang_cfg["batch_results"][batch_size]

            if "error" in vllm_res or "error" in sglang_res:
                continue

            speedup = vllm_res["mean_ms"] / sglang_res["mean_ms"]
            comparison["batch_comparison"][batch_size] = {
                "vllm_ms": vllm_res["mean_ms"],
                "sglang_ms": sglang_res["mean_ms"],
                "vllm_tflops": vllm_res["tflops"],
                "sglang_tflops": sglang_res["tflops"],
                "speedup": speedup,
            }

        summary["comparison"][config_key] = comparison

    with open(f"results_merged_moe_{precision}.pkl", "wb") as f:
        pickle.dump(summary, f)

    print(f"Merged results saved to results_merged_moe_{precision}.pkl")

    print(f"\n{precision.upper()} Summary:")
    print("=" * 100)
    for config_key, comp in summary["comparison"].items():
        print(f"\n{comp['description']} (E={comp['num_experts']}, topk={comp['topk']}):")
        print(f"{'Batch':>8} {'vLLM (ms)':>12} {'SGLang (ms)':>12} {'Speedup':>10}")
        print("-" * 50)
        for batch_size, batch_comp in comp["batch_comparison"].items():
            print(
                f"{batch_size:>8} {batch_comp['vllm_ms']:>12.4f} "
                f"{batch_comp['sglang_ms']:>12.4f} {batch_comp['speedup']:>10.2f}x"
            )


def main():
    parser = argparse.ArgumentParser(description="E2E MoE benchmark: vLLM vs SGLang")
    parser.add_argument("--framework", type=str, choices=["vllm", "sglang"])
    parser.add_argument("--precision", type=str, choices=["fp4", "bf16"], default="fp4")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    if args.merge:
        merge_results(args.precision)
    elif args.framework:
        results = run_benchmark(args.framework, args.precision)
        save_results(results, args.framework, args.precision)
    else:
        parser.print_help()
        print("\nUsage:")
        print("  1. python bench_moe_e2e.py --framework vllm --precision fp4")
        print("  2. python bench_moe_e2e.py --framework sglang --precision fp4")
        print("  3. python bench_moe_e2e.py --merge --precision fp4")


if __name__ == "__main__":
    main()
