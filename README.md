# TVM 0.25 Metal codegen bug — minimum reproducer

Companion repo for the Apache TVM issue at
`https://github.com/apache/tvm/issues/<ID>` (link updated once the
issue is filed).

## What this is

A 174-node HiFi-GAN-style Relax subgraph on which Apache TVM 0.25
compiles LLVM and Metal targets to produce numerically divergent
outputs — LLVM matches the reference, Metal produces output with
`cosine=0.7556` vs LLVM, `max_abs_delta=4.05`, deterministic across
fresh Python subprocesses.

All float weights in `minimum_repro_synthetic.onnx` are synthetic
i.i.d. `N(0, 0.1)` samples; the graph structure, node names,
initializer names/dtypes/shapes are those of a HiFi-GAN-style ONNX
decoder subgraph.

## Files

| File | Purpose | SHA-256 |
|---|---|---|
| `minimum_repro_synthetic.onnx` | 174-node ONNX opset 17, synthetic N(0, 0.1) weights | `a29380fdd43b0945161e64ea2f816d5878bd024736885b376a8aba98b3d35dab` |
| `expected_output_synthetic.f32` | LLVM oracle output, raw fp32 LE, shape `[1, 144, 1024]` | `17f00bc1dfa9f35dbcd503e97d296f7836d7842a26d61146b108cf6fc15636cf` |
| `expected_output_synthetic.npy` | Same, NumPy `.npy` format | `88b5cf5252ebd48163dee645e8d64380d5453c40e51ea9f32059fb96710c4add` |
| `repro.py` | Self-contained driver | `0ebc4c1433a0a6e8a21b9ee73912332f60feada96bcea9778be5e344f528dc7f` |

## Environment

- macOS 15.5, arm64 (Apple Silicon)
- Python 3.13
- `apache-tvm==0.25.0.post1` (pip wheel — LLVM + Metal codegen only)
- `onnx>=1.16`
- Metal-capable GPU device required

## How to run

```
python3 repro.py                # fresh subprocess per target (default)
python3 repro.py --in-process   # both targets in one process
```

Expected on a broken 0.25 wheel:

```
=== correctness vs expected_output_synthetic.f32 (LLVM oracle) ===
  LLVM   vs reference: cosine=1.000000  max_abs_delta=0.0000e+00
  METAL  vs reference: cosine=0.755631  max_abs_delta=4.0493e+00
  LLVM   vs METAL:      cosine=0.755631
==> BUG REPRODUCED: Metal cosine 0.7556 < 0.9999
```

If Metal produces `cosine >= 0.9999`, either the bug is fixed
upstream or the current environment doesn't trigger it.

See the linked TVM issue for full context, bisection table, and
isolation performed.
