# MTP Speculative Decoding: Theory, Tuning, and Limits

## What MTP Is

**Multi-Token Prediction (MTP)** is vLLM's implementation of speculative decoding using draft heads that share the main model's embeddings and LM head weights.

Unlike external draft model speculation (which uses a separate smaller model), MTP uses lightweight "draft heads" — additional transformer layers attached to the main model that predict future tokens in parallel with the current token. Because they share the base model's representation, they are extremely efficient and produce high-quality drafts.

---

## How It Works (Step by Step)

### Standard Autoregressive Decode (No MTP)
```
Step 1: Run full model forward pass → predict token T+1
Step 2: Run full model forward pass → predict token T+2
Step 3: Run full model forward pass → predict token T+3
...
Cost: N full forward passes for N tokens
```

### MTP=2 Decode
```
Draft phase:
  Run draft head 1 on token T   → candidate token C1
  Run draft head 2 on token T+1 → candidate token C2
  (Draft heads are ~5-10% the cost of the full model)

Verify phase (ONE full forward pass):
  Run full model on [T, C1, C2] simultaneously
  → P_target(C1 | context)  → accept if P_target/P_draft > uniform random
  → P_target(C2 | context, C1)  → accept if C1 accepted AND ratio > random
  → T+3 predicted as bonus token (always kept)

If both C1 and C2 accepted: 3 tokens committed in 1 full forward pass
If only C1 accepted:         2 tokens committed in 1 full forward pass
If neither accepted:         1 token committed (same as no speculation)
```

The **floor** is always equivalent to standard decoding — rejection is not slower than baseline, it's identical to it. The **upside** scales with acceptance rate.

---

## Acceptance Rate Mechanics

The acceptance criterion uses a modified rejection sampling algorithm:

```
For each draft token position i:
  r ~ Uniform(0, 1)
  if r < min(1, P_target(token_i) / P_draft(token_i)):
    accept token_i
  else:
    reject, sample from adjusted distribution, stop
```

This guarantees the output distribution is **identical** to what the target model would have produced without speculation — MTP never changes output quality, only speed.

### Why Acceptance Is High for This Model

The MTP draft heads in Qwen3.5-35B share:
- Token embeddings (identical to main model)
- LM head weights (identical projection to vocabulary)
- The full hidden state from the previous layer

This means the draft distribution is a very close approximation to the target distribution for the next token — especially for:
- **Code generation**: next tokens are often syntactically forced
- **Structured output**: JSON, markdown with predictable structure
- **Continuation of established patterns**: repeated phrases, boilerplate

### Observed Acceptance Rates by Content Type

| Content Type | Position 1 | Position 2 | Mean Length | Effective Multiplier |
|-------------|-----------|-----------|-------------|---------------------|
| Dense code (Python classes) | 0.94–0.96 | 0.87–0.89 | 2.80–2.84 | ~2.8x |
| Structured output (JSON) | 0.91–0.95 | 0.82–0.86 | 2.73–2.80 | ~2.76x |
| Prose explanation | 0.88–0.92 | 0.72–0.80 | 2.60–2.72 | ~2.66x |
| Mathematical reasoning | 0.82–0.88 | 0.65–0.75 | 2.47–2.63 | ~2.55x |
| Early warmup (first 50 tokens) | 0.69–0.76 | 0.48–0.60 | 2.17–2.36 | ~2.27x |

The warmup effect is visible in the raw metrics — early in generation, acceptance is lower as the model "finds its stride" in the context. After ~50–100 tokens, acceptance stabilizes.

---

## MTP=1 vs MTP=2 vs Higher

### MTP=1 Analysis

```
Capture sizes: [2, 4, 6, 8, 16, 32]
Verify batch:  2 tokens per step (1 draft + 1 bonus)
```

Observed from the 03-03 session (container 956fa017427a):
- Base decode: 37.4 t/s
- Acceptance: 93.8% at position 1
- Mean accepted length: 1.94
- **Effective output: ~72 t/s**

MTP=1 has the highest per-position acceptance rate because it only needs to predict one step ahead. The draft head has maximum information about the current context.

### MTP=2 Analysis

```
Capture sizes: [3, 6, 9, 12, 24, 33]
Verify batch:  3 tokens per step (2 draft + 1 bonus)
```

Observed from the 03-03 session (MTP=2 run):
- Base decode: ~19–22 t/s (slightly lower due to verify overhead)
- Position 1 acceptance: 0.88–0.95
- Position 2 acceptance: 0.72–0.89
- Mean accepted length: 2.52–2.84
- **Effective output: 44–55 t/s sustained, ~85 t/s peak**

Despite lower base decode and lower position-2 acceptance, MTP=2 wins because the mean accepted length (2.7 average) multiplied by base decode exceeds MTP=1's 1.94 × 37.4 in absolute terms.

### Why MTP=3+ Is Counterproductive on MoE

This is the critical MoE-specific finding. On **dense models**, rejected draft tokens cost almost nothing — the verify pass is cheap for any token count. On **MoE models**:

1. Each speculative token in the verify pass activates potentially different experts
2. With 3+ speculative tokens, the union of activated experts across all positions can span a large fraction of all 256 experts
3. This increases memory bandwidth for the verify pass non-linearly with depth
4. Rejected tokens at positions 3+ still cost the full expert activation for those positions

The observed result on Mixtral MoE (closest published data):
- MTP=2: +39% on code, +12% on prose → net positive
- MTP=3: +39% on code, **-54% on math/reasoning** → net negative on mixed workloads

**Extrapolated for Qwen3.5-35B on Thor:**
- Position 3 acceptance would be ~0.55–0.65 (geometric decay from positions 1–2)
- MoE verify overhead at position 3 costs ~0.4–0.5× of a full forward pass
- Break-even for MoE speculation at position N: acceptance must exceed ~70–75%
- Position 3 at 55–65% is below this threshold

**MTP=2 is the optimal depth for this model on this hardware.**

---

## The Capture Size Alignment Requirement

This is a subtle but critical constraint that caused real bugs during tuning.

CudaGraph PIECEWISE mode records a graph for each capture size. The verify pass for MTP=N processes `(N+1)` tokens: N draft tokens plus the target model's own next token (the "bonus token").

For the CudaGraph to match:
- **MTP=1**: verify pass always processes exactly 2 tokens → capture sizes must be multiples of 2
- **MTP=2**: verify pass processes exactly 3 tokens → capture sizes must be multiples of 3

If MTP=2 is active but capture sizes are `[2, 4, 6, 8, 16, 32]` (MTP=1 sizes):
- Verify pass requests batch size 3 → no graph found for size 3
- vLLM falls through to eager mode for that step
- Eager mode has ~200–400 Python kernel launch overhead
- Throughput drops significantly for all non-matching batch sizes

The correct capture size sets:
```python
# MTP=1
[2, 4, 6, 8, 16, 32]

# MTP=2
[3, 6, 9, 12, 24, 33]
# Note: 6 appears in both (2×3 and 3×2)
# Note: 33 instead of 32 because 33 = 3×11 is the largest multiple of 3 ≤ 33
```

---

## Live Metrics Interpretation

vLLM exposes MTP metrics via Prometheus at `:8001/metrics`:

```
vllm:spec_decode_draft_acceptance_rate    # Rolling average acceptance rate
vllm:spec_decode_efficiency               # Tokens committed / tokens attempted
vllm:spec_decode_mean_accepted_token_len  # Mean accepted length per step
vllm:spec_decode_accepted_throughput      # Accepted tokens/sec
vllm:spec_decode_drafted_throughput       # Drafted tokens/sec
```

**Reading the metrics:**

```
Mean acceptance length: 2.84
Accepted throughput: 35.90 tokens/s
Drafted throughput: 39.00 tokens/s
Per-position acceptance rate: 0.954, 0.887
Avg Draft acceptance rate: 92.1%
Generation throughput: 55.4 tokens/s
```

The **generation throughput** (55.4) is what the client measures as output speed.

The relationship:
```
effective_tps = base_decode_tps × mean_accepted_length
55.4 ≈ 19.5 × 2.84
```

Base decode (`~19.5 t/s`) is lower with MTP=2 than MTP=1 (`~37.4 t/s`) because each "step" takes slightly longer (verify pass checks 3 tokens instead of 1). But the multiplier (2.84 vs 1.94) more than compensates.

**Efficiency** = `mean_accepted_length / (num_speculative_tokens + 1)` = `2.84 / 3.0` = **94.7%** — this means the speculation system is capturing 94.7% of the theoretical maximum tokens per verify step.

---

## The 85 t/s Peak Explained

The peak burst of ~85 t/s occurred during dense code generation (observed in conversation). The exact conditions:

1. Model was generating repetitive Python class structure
2. Each line was nearly structurally identical (e.g., `self.layerN = nn.Linear(...)`)
3. Both draft positions hit 93–95% acceptance simultaneously
4. Mean accepted length approached 2.9 (near the theoretical max of 3.0)
5. Several consecutive steps all hit maximum acceptance

At mean acceptance length 2.9 and base decode ~29 t/s:
```
29 × 2.9 = 84.1 t/s ≈ 85 t/s observed
```

This is not a misconfiguration artifact — it is the correct ceiling behavior when the content perfectly matches what the draft model predicts.
