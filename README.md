# MoE Kernel E2E Benchmark: vLLM vs SGLang vs TRT-LLM

Benchmarks for comparing FP4 and BF16 MoE kernel performance across inference frameworks on NVIDIA Blackwell B200.

![MoE Throughput: NVFP4 vs BF16](results/b200_moe_tflops_gpt-oss-20b-32e4t.png)

**Article**: [Blackwell NVFP4 Comparison](https://huggingface.co/blog/apsys/blackwell-nvfp4-comparison)

**Author**: [@advpropx](https://x.com/advpropx)

## Benchmarks

| File | Description |
|------|-------------|
| `bench_moe_e2e.py` | vLLM vs SGLang MoE benchmark (FP4/BF16) |
| `bench_trtllm_moe.py` | TensorRT-LLM MoE benchmark (FP4/BF16) |

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

### vLLM

```bash
uv venv .venv_vllm --python 3.12
source .venv_vllm/bin/activate

git clone https://github.com/vllm-project/vllm.git vllm_clone
cd vllm_clone
git checkout 21156ff1999f180c95176d4be9b9efb16dcb8473
uv pip install -e .
cd ..
```

### SGLang

```bash
uv venv .venv_sglang --python 3.12
source .venv_sglang/bin/activate

git clone https://github.com/sgl-project/sglang.git sglang_clone
cd sglang_clone
git checkout 5a2b1ed407c105213854a6b7d62ef0f1cabfba3f
uv pip install -e "python[all]"
cd ..
```

### TensorRT-LLM

```bash
uv venv .venv_trtllm --python 3.12
source .venv_trtllm/bin/activate

# Install TRT-LLM 1.2.0rc2 from NVIDIA PyPI (requires CUDA 13 / driver 575+)
echo "etcd3 @ git+https://github.com/kragniz/python-etcd3.git@e58a899579ba416449c4e225b61f039457c8072a" > /tmp/trtllm_constraints.txt
uv pip install --extra-index-url https://pypi.nvidia.com/ --prerelease=allow \
    tensorrt_llm==1.2.0rc2 -c /tmp/trtllm_constraints.txt

# Fix onnx compatibility
uv pip install onnx==1.17.0 onnx-graphsurgeon==0.5.2
```

## Usage

```bash
# vLLM FP4
source .venv_vllm/bin/activate
python bench_moe_e2e.py --framework vllm --precision fp4

# SGLang FP4
source .venv_sglang/bin/activate
python bench_moe_e2e.py --framework sglang --precision fp4

# TRT-LLM FP4
source .venv_trtllm/bin/activate
python bench_trtllm_moe.py --precision fp4

# Merge vLLM/SGLang results
python bench_moe_e2e.py --merge --precision fp4
```

## Hardware

### System

| Component | Specification |
|-----------|---------------|
| GPU | 8x NVIDIA B200 |
| CPU | 2x Intel Xeon Platinum 8580 (80 cores / 160 threads total) |
| Memory | 1.72 TB |
| OS | Ubuntu 24.04.3 LTS (Noble Numbat) |
| Kernel | 6.11.0-1013-nvidia |
| Driver | NVIDIA 580.95.05 |

### GPU Topology

Full NV18 mesh interconnect between all 8 GPUs:

```
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18
GPU2    NV18    NV18     X      NV18    NV18    NV18    NV18    NV18
GPU3    NV18    NV18    NV18     X      NV18    NV18    NV18    NV18
GPU4    NV18    NV18    NV18    NV18     X      NV18    NV18    NV18
GPU5    NV18    NV18    NV18    NV18    NV18     X      NV18    NV18
GPU6    NV18    NV18    NV18    NV18    NV18    NV18     X      NV18
GPU7    NV18    NV18    NV18    NV18    NV18    NV18    NV18     X
```

NUMA affinity: GPU0-3 → NUMA 0 (cores 0-79), GPU4-7 → NUMA 1 (cores 80-159)

### Network

- 4x Mellanox ConnectX-7 (mlx5)

## Framework Versions

| Framework | Version | Date |
|-----------|---------|------|
| vLLM | [`21156ff`](https://github.com/vllm-project/vllm/commit/21156ff1999f180c95176d4be9b9efb16dcb8473) | 2026-01-06 |
| SGLang | [`5a2b1ed`](https://github.com/sgl-project/sglang/commit/5a2b1ed407c105213854a6b7d62ef0f1cabfba3f) | 2026-01-05 |
| TRT-LLM | [1.2.0rc2](https://pypi.nvidia.com/tensorrt-llm/) (PyPI) | 2025-01 |

## MoE Configurations

| Config | Experts | TopK | Hidden | Intermediate |
|--------|---------|------|--------|--------------|
| gpt-oss-20b-32e4t | 32 | 4 | 2880 | 2880 |
| gpt-oss-20b-32e2t | 32 | 2 | 2880 | 2880 |
| gpt-oss-20b-32e8t | 32 | 8 | 2880 | 2880 |
| deepseek-v3-scaled-256e8t | 256 | 8 | 2560 | 8960 |
| gpt-oss-small-8e2t | 8 | 2 | 2880 | 2880 |
| gpt-oss-small-16e4t | 16 | 4 | 2880 | 2880 |

## Key Results (gpt-oss-20b-32e4t, FP4)

| Batch | SGLang (ms) | TRT-LLM (ms) | Winner |
|-------|-------------|--------------|--------|
| 1 | 0.190 | 0.146 | TRT-LLM (23%) |
| 16 | 0.247 | 0.299 | SGLang (17%) |
| 64 | 0.257 | 0.279 | SGLang (8%) |
| 4096 | 0.965 | 0.888 | TRT-LLM (8%) |

**Summary**: TRT-LLM wins at small (BS=1-2) and large (BS=4096) batches. SGLang wins at mid-range (BS=4-1024).

## What's Measured

Full MoE layer forward pass:
1. Top-K expert routing/selection
2. FP4 weight dequantization (for NVFP4)
3. Fused gate+up projection GEMM
4. SiLU activation
5. Down projection GEMM
6. Expert output weighted aggregation

## License

Apache 2.0
