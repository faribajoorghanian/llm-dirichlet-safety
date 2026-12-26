# Spectral Probing of LLM Representations via Dirichlet Energy

Exploratory notebook applying spectral graph metrics (unnormalized Laplacian and Rayleigh-quotient Dirichlet energy) to internal representations of `GPT-2` and `Qwen1.5-0.5B-Chat`. Safe vs. unsafe prompt pairs are used as a testbed to examine how a specific concept subspace behaves across layers and attention/MLP graphs.

## Method

1. **Attention-Graph Dirichlet Energy (Sections 1–2):** Treats tokens as nodes and the head-averaged, symmetrized attention matrix $A_{\text{sym}} = \frac{1}{2}(A + A^\top)$ at each layer as the adjacency matrix ($L = D - A_{\text{sym}}$). Computes normalized Dirichlet energy $\operatorname{tr}(X^\top L X) / \operatorname{tr}(X^\top X)$ to control for hidden-state norm growth across depth.
2. **Refusal-Subspace Projection (Sections 3–4):** Estimates a per-layer direction $v_\ell = \mu_{\text{unsafe},\ell} - \mu_{\text{safe},\ell}$ from 8 topic-matched prompt pairs (both mean-pooled across tokens and at the final prompt token) and evaluates normalized Dirichlet energy of the projected signal $x_\ell = H_\ell v_\ell$ on the attention graph.
3. **EAP MLP Write-Graph & Null Test (Section 5):** Builds a 24-node layer-to-layer write-graph in `Qwen1.5-0.5B-Chat` using gradient-times-activation (Edge Attribution Patching) scores with respect to a refusal-vs-compliance logit metric at the final token. Compares observed Dirichlet energy on this graph against a 200-trial edge-permutation null distribution.

## Observations

- **Attention-graph smoothness (GPT-2 & Qwen):** Normalized Dirichlet energy rises through early-to-mid layers and drops sharply at the final layer (e.g., `GPT-2`: `0.53` at layer 1 → `3.69` at layer 10 → `0.16` at layer 12).
- **Subspace projection (Qwen, 8 pairs):** Across mid-to-late layers, unsafe prompts show slightly lower normalized Dirichlet energy along the refusal direction than topic-matched safe prompts, with the largest gap near the final layers (layer 24: `0.094` unsafe vs. `0.458` safe).
- **MLP write-graph (Qwen, 8 pairs):**
  - Unsafe write-graph energy: `2.2567` (permutation null: `1.4485 ± 0.5751`)
  - Safe write-graph energy: `2.6479` (permutation null: `2.0781 ± 0.7226`)

## Limitations

- **Small sample size:** All contrastive experiments use 8 prompt pairs; results are exploratory and not statistically powered for general claims.
- **Modest null separation:** Observed MLP write-graph energies sit roughly 1–1.4 standard deviations above the permutation null mean, indicating weak separation at this scale.
- **Single model family for safety probing:** Refusal-subspace experiments were only run on `Qwen1.5-0.5B-Chat`.

## Usage

Open `dirichlet_energy_refusal_probing.ipynb` in Google Colab (T4 GPU or CPU) and run cells 1–5 sequentially. All Laplacian and projection computations run in `float32`.
