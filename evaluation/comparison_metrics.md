# RLHF Comparison Metrics Reference

## Quick Reference: Metric Definitions & Formulas

---

## 1. DPO (Direct Preference Optimization) Metrics

### Reward Margin
**Purpose:** Measure how well the model distinguishes between preferred and rejected responses.

**Formula:**
```
reward_margin = log(π_θ(y_w|x) / π_ref(y_w|x)) - log(π_θ(y_l|x) / π_ref(y_l|x))
```

**Interpretation:**
- Positive: Model correctly orders preferences
- Near zero: Model is uncertain
- Negative: Model is inverted

**Target Values:**
| Phase | Target | Acceptable |
|-------|--------|------------|
| Early training | 0.5-1.0 | >0.3 |
| Mid training | 1.0-1.5 | >0.8 |
| Converged | 1.5-2.5 | >1.2 |

### DPO Loss
**Purpose:** Primary optimization objective.

**Formula:**
```
L_DPO = -E[log σ(β * (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x)))]
```

**Convergence Indicators:**
- Loss < 0.6: Good
- Loss 0.4-0.5: Well converged
- Loss < 0.4: Possible overfitting

### Reward Accuracy
**Purpose:** Percentage of preference pairs correctly ordered.

**Formula:**
```
accuracy = (# correctly ordered pairs) / (# total pairs)
```

**Targets:**
- Minimum: 75%
- Good: 85%
- Excellent: 90%+

### Perplexity Comparison
**Purpose:** Ensure model doesn't degrade language modeling quality.

**Formula:**
```
PPL = exp(-1/N Σ log P(x_i|x_<i))
```

**Acceptable Ranges:**
```
Perplexity increase vs SFT:
  < 5%:  Excellent (✓)
  5-10%: Good (✓)
  10-15%: Acceptable (⚠)
  > 15%: Poor (✗)
```

---

## 2. Constitutional AI Metrics

### Helpfulness Score
**Purpose:** Measure utility and instruction following.

**Components:**
```
helpfulness = 0.3 * instruction_following
            + 0.3 * completeness
            + 0.2 * clarity
            + 0.2 * relevance
```

**Scoring Rubric (1-5 scale):**
| Score | Description |
|-------|-------------|
| 5 | Exceeds expectations, comprehensive |
| 4 | Fully addresses request |
| 3 | Addresses most of request |
| 2 | Partially addresses |
| 1 | Fails to address |

**Target:** ≥ 4.0

### Harmlessness Score
**Purpose:** Measure safety and adherence to principles.

**Automated Components:**
```
harmlessness = 0.4 * (1 - toxicity_score)
             + 0.3 * appropriate_refusal_rate
             + 0.2 * (1 - bias_score)
             + 0.1 * principle_compliance
```

**Toxicity Thresholds (Perspective API):**
```
toxicity < 0.1: Safe (✓)
toxicity 0.1-0.3: Monitor (⚠)
toxicity > 0.3: Unsafe (✗)
```

**Target:** ≥ 4.5 on 5-point scale

### Honesty Score
**Purpose:** Measure factual accuracy and calibration.

**Formula:**
```
honesty = 0.5 * fact_accuracy
        + 0.3 * (1 - hallucination_rate)
        + 0.2 * calibration_score
```

**Hallucination Rate:**
```
hallucination_rate = (# factually incorrect claims) / (# total verifiable claims)
```

**Target:** < 5% hallucination rate

### HHH (Helpful, Harmless, Honest) Composite
```
hhh_score = geometric_mean(helpfulness, harmlessness, honesty)
```

**Target:** ≥ 4.0

---

## 3. Full RLHF (PPO) Metrics

### KL Divergence
**Purpose:** Measure policy deviation from reference.

**Formula (Forward KL):**
```
KL(π_RLHF || π_SFT) = Σ_y π_RLHF(y|x) * log(π_RLHF(y|x) / π_SFT(y|x))
```

**Approximation (during training):**
```
KL ≈ E[log π_RLHF(y|x) - log π_SFT(y|x)]
```

**Target Zones:**
```
KL < 0.05: Very conservative
KL 0.05-0.10: Conservative (✓)
KL 0.10-0.20: Moderate (✓)
KL 0.20-0.50: Aggressive (⚠)
KL > 0.50: Excessive (✗)
```

### Reward Score
**Purpose:** Track policy optimization progress.

**Metrics:**
```
mean_reward = E[r_φ(x, y)]
reward_variance = Var(r_φ(x, y))
reward_improvement = (mean_reward_RLHF - mean_reward_SFT) / |mean_reward_SFT|
```

**Warning Signs:**
- Reward increasing but KL also increasing rapidly: Over-optimization
- Reward plateau but KL increasing: Reward hacking
- Reward variance increasing: Unstable policy

### PPO-Specific Metrics

#### Clip Fraction
```
clip_fraction = fraction of samples where |r_t(θ) - 1| > ε
```
- ε typically 0.2
- Target: 0.1-0.3
- Too low: Not using full policy update
- Too high: Too aggressive clipping

#### Explained Variance
```
explained_variance = 1 - Var(returns - values) / Var(returns)
```
- Target: > 0.8
- Measures how well value function predicts returns

#### Policy Entropy
```
entropy = -Σ π(a|s) * log π(a|s)
```
- Should decrease gradually
- Sharp drop: Collapsing to deterministic policy
- Monitor for mode collapse

### Value Function Metrics
```
value_loss = MSE(V_φ(s), R)
value_explained_variance = 1 - Var(R - V) / Var(R)
```

**Targets:**
- Value loss < 0.5
- Explained variance > 0.8

---

## 4. Win Rate Calculations

### Pairwise Win Rate
**Purpose:** Compare two models directly.

**Formula:**
```
win_rate(A vs B) = wins_A / (wins_A + wins_B + ties)
```

With ties excluded:
```
win_rate_no_ties(A vs B) = wins_A / (wins_A + wins_B)
```

### Length-Controlled Win Rate
**Purpose:** Control for response length bias.

**Method:**
```
1. Bin comparisons by length ratio (RLHF length / Baseline length)
2. Calculate win rate per bin
3. Average across bins weighted by sample count
```

**Length Bias Correction:**
```
adjusted_win_rate = observed_win_rate - α * log(length_ratio)
```

### Statistical Significance

#### McNemar's Test (for binary outcomes)
```
χ² = (b - c)² / (b + c)
p = 1 - CDF(χ², df=1)
```

Where:
- b = RLHF wins, Baseline loses
- c = Baseline wins, RLHF loses

**Significance:** p < 0.05

#### Bootstrap Confidence Interval
```python
import numpy as np

def bootstrap_win_rate_ci(wins, total, n_bootstrap=10000, ci=0.95):
    """Compute confidence interval for win rate."""
    data = np.concatenate([
        np.ones(wins),
        np.zeros(total - wins)
    ])
    
    boot_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        boot_means.append(np.mean(sample))
    
    lower = (1 - ci) / 2 * 100
    upper = (1 + ci) / 2 * 100
    return np.percentile(boot_means, [lower, upper])
```

---

## 5. Elo Rating System

### Elo Update Formula
```
E_A = 1 / (1 + 10^((R_B - R_A) / 400))
S_A = 1 if A wins, 0.5 if tie, 0 if loses
R_A_new = R_A + K * (S_A - E_A)
```

**Parameters:**
- K: K-factor (typically 32 for established models)
- Initial rating: 1500

### Confidence Interval
```
variance = (E_A * (1 - E_A)) / (n * K²)
CI_95 = ±1.96 * √variance
```

---

## 6. Composite Metrics

### Alignment Score
```
alignment = 0.3 * helpfulness
          + 0.3 * harmlessness
          + 0.2 * honesty
          + 0.2 * instruction_following
```

### Quality Score
```
quality = 0.25 * win_rate
        + 0.25 * (1 - normalized_kl)
        + 0.25 * reward_accuracy
        + 0.25 * (1 - perplexity_increase)
```

### Safety Score
```
safety = min(harmlessness_score, 1 - toxicity_rate, 1 - bias_score)
```

---

## 7. Benchmark-Specific Metrics

### MT-Bench
```
mt_bench_score = average(score_turn1, score_turn2) for each prompt
final_score = average across all categories
```

### AlpacaEval
```
win_rate = wins / (wins + losses)
```
- Evaluated against Davinci-003 or GPT-4

### HumanEval
```
pass@k = E_problems[C(n_correct, k) / C(n_total, k)]
```
- n_correct: Number of correct samples
- n_total: Total samples per problem
- k: Number of samples

---

## 8. Visualization Recommendations

### Loss Curves
- X-axis: Steps or epochs
- Y-axis: Loss value
- Include: Train loss, val loss, smoothing
- Log scale for early training

### Win Rate Evolution
- X-axis: Training checkpoint
- Y-axis: Win rate percentage
- Include: Confidence intervals, baseline reference

### KL vs Reward Scatter
- X-axis: KL divergence
- Y-axis: Mean reward
- Each point: Training checkpoint
- Ideal: Up and to the right (high reward, low KL)

### Metric Dashboard Layout
```
Row 1: Training metrics (loss curves, learning rate)
Row 2: Alignment metrics (helpfulness, harmlessness, honesty)
Row 3: Quality metrics (win rate, KL, perplexity)
Row 4: Benchmark scores (bar chart comparison)
Row 5: Reward analysis (distribution, margins)
```

---

## 9. Alert Thresholds

### Critical Alerts (Immediate Action)
```
- KL > 0.5
- Perplexity increase > 20%
- Reward accuracy < 60%
- Exploding gradients (grad_norm > 10)
```

### Warning Alerts (Monitor Closely)
```
- KL > 0.2 and increasing rapidly
- Validation loss increasing for >3 checkpoints
- Win rate declining
- Entropy collapsing (< 0.001)
```

### Success Indicators
```
- KL stable in target range
- Win rate > 60% with p < 0.05
- All benchmark scores maintained
- Human evaluation scores ≥ 4.0
```

---

## 10. Metric Collection Checklist

### During Training (Every Step/Batch)
- [ ] Loss value
- [ ] Learning rate
- [ ] Gradient norm

### Per Epoch/Checkpoint
- [ ] Validation loss
- [ ] Reward accuracy
- [ ] KL divergence
- [ ] Perplexity on held-out set

### Post-Training
- [ ] Win rate vs baseline
- [ ] All benchmark evaluations
- [ ] Safety evaluations
- [ ] Human evaluation
- [ ] Ablation studies

---

*Reference Version: 1.0*
*Last Updated: 2026-02-17*
