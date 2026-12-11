# microgpt

The most atomic way to train and run inference for a GPT in pure.
Everything else is just efficiency.

@karpathy
[https://karpathy.github.io/2026/02/12/microgpt/](https://karpathy.github.io/2026/02/12/microgpt/)

Implemented in the D language.

## GPU tensor version (`source/app_gpu_all.d`)

The same algorithm as in `source/app.d` (the CPU/Value autograd reference),
but without an explicit computation graph:

- all positions of the document are processed as a batch (L = n rows),
- every matmul (forward and backward) runs through the Vulkan compute GEMM,
- elementwise tensor ops (embeddings sum, rmsnorm, ReLU, softmax with causal
  masking, residual additions, Adam) run in a compute shader
  (`shaders/microgpt_ew.comp`), so no intermediate tensor is downloaded to CPU,
- a whole training step is recorded into one command buffer and needs only
  one submit; only tokens go up and the scalar loss comes back.

`source/app_gpu.d` is kept as the reference implementation: it downloads every
GEMM result to CPU and has a `--cpu` matmul fallback. The default `gpu`
configuration uses the all-resident version; `gpu-ref` builds the old one.

### Run

| command                        | description                                      |
| ------------------------------ | ------------------------------------------------ |
| `dub run -c gpu`               | all-resident Vulkan backend (fast)               |
| `dub run -c gpu-ref`           | older per-GEMM Vulkan backend                    |
| `dub run -c gpu-ref -- --cpu`  | CPU fallback matmul, for numeric validation      |
| `dub build -c cpu`             | original CPU/Value autograd reference (`app.d`)  |

The GPU configurations depend on the local pukan library
(`/home/denizzz/Dev/pukan3D`), see `dub.sdl`. The elementwise shader is
committed as `compiled_shaders/microgpt_ew.spv` plus its `.sum` checksum, so no
shader compiler is needed at build time.

### Backward pass corrections

The initial backward implementation had three `rmsBwdRows` argument swaps (input/gradient
reversed) and was missing the gradient flow through the Q/K/V weight matrices in the
residual-norm path. These were corrected; the model now trains correctly with both
GPU and CPU backends.

### Loss divergence vs. `app.d` reference

The first-step loss in `app_gpu.d` (3.4202) differs slightly from `app.d` (3.4343).
The attention implementation in the reference is **not standard**:
`app.d` builds `head_out` via `zip(attn_weights, vh_j)` — the Phobos function that
iterates two ranges pairwise — pairing scalar weights with column elements instead of
performing a full matrix multiply (`att_weights @ v_h.T`).
This produces a shorter head output
(`p+1` elements vs `E=16`) and a wider `x_attn` vector (`4*(p+1)` vs `E`),
explaining the discrepancy without any backward bug. `app_gpu.d` uses standard
attention throughout.

### Inference sampling fix

The sampler called `inferenceLogits` with the same `[BOS]` context on every
position — the drawn `token_id` was appended to the output string but never to the
`tokens` array. The model therefore sampled from the fixed first-letter
distribution each step and produced gibberish ("rdakajjalhrmrjar", ...). Fixed by
appending `token_id` to `tokens` after each draw; sampled names now match the
reference (standard-attention) model exactly.