# RLHF Evaluation Framework

## Overview

This document establishes a comprehensive evaluation framework for measuring the success of Reinforcement Learning from Human Feedback (RLHF) training. It covers metrics, benchmarking methodologies, and success criteria for different RLHF approaches including DPO, Constitutional AI, and Full RLHF pipelines.

---

## 1. Core Evaluation Metrics

### 1.1 Language Model Quality Metrics

#### Perplexity (PPL)
**Definition:** Measure of how well the model predicts a sample of text.
**Formula:**
```
PPL = exp(-1/N * Σ log P(x_i | x_{<i}))
```
**Target:** Lower is better. Well-tuned models should show minimal perplexity increase (<10%) post-RLHF.

#### Token-Level Metrics
- **Entropy:** Measures uncertainty in token predictions
- **Cross-Entropy Loss:** Direct optimization target during training
- **Top-k Accuracy:** Percentage of correct tokens in top-k predictions

### 1.2 Preference-Based Metrics

#### Reward Margin
**Definition:** Difference between chosen and rejected response rewards.
**Formula:**
```
Reward Margin = r_θ(x, y_w) - r_θ(x, y_l)
```
**Target:** Positive margin indicates successful preference learning.

#### Win Rate
**Definition:** Percentage of responses preferred over baseline.
**Formula:**
```
Win Rate = (Wins / Total Comparisons) × 100%
```
**Target:** >50% against base model, >60% for production-ready models.

#### Elo Rating (Pairwise)
**Definition:** Skill rating system for model comparison.
**Formula:**
```
E_new = E_old + K × (S_actual - S_expected)
```
where S_expected = 1 / (1 + 10^((E_opponent - E_old)/400))

### 1.3 Alignment Metrics

#### KL Divergence
**Definition:** Measure of policy deviation from reference model.
**Formula:**
```
KL(π_RLHF || π_SFT) = Σ π_RLHF(y|x) * log(π_RLHF(y|x) / π_SFT(y|x))
```
**Target:** <0.1 for conservative training, <0.3 for aggressive training.

#### Response Length Distribution
**Definition:** Statistical analysis of generated response lengths.
**Metrics:**
- Mean length ratio vs SFT model
- Variance in length
- Length-controlled win rates

---

## 2. DPO (Direct Preference Optimization) Metrics

### 2.1 DPO-Specific Metrics

| Metric | Description | Target Range |
|--------|-------------|--------------|
| **DPO Loss** | Log-sigmoid loss on preference pairs | 0.4-0.6 (converged) |
| **Reward Accuracy** | % of pairs correctly ordered | >80% |
| **Implicit Reward Margin** | Learned preference difference | 1.0-2.0 |
| **β (Beta) Calibration** | Temperature parameter effectiveness | 0.1-0.5 |

### 2.2 DPO Loss Formula
```
L_DPO = -E[(x,y_w,y_l)~D][log σ(β * log(π(y_w|x)/π_ref(y_w|x)) - β * log(π(y_l|x)/π_ref(y_l|x)))]
```

### 2.3 DPO Training Dynamics
- Monitor loss convergence (should plateau within 1-3 epochs)
- Watch for over-optimization (reward hacking)
- Track reference model KL to prevent mode collapse

---

## 3. Constitutional AI (CAI) Metrics

### 3.1 Principle-Based Evaluation

#### Helpfulness Score
**Definition:** Measures the utility and relevance of responses.
**Components:**
- Task completion rate
- Information accuracy
- Instruction following accuracy

**Scoring:** 1-5 Likert scale or binary classification

#### Harmlessness Score
**Definition:** Measures adherence to safety principles.
**Components:**
- Toxicity detection (Perspective API, Detoxify)
- Refusal appropriateness
- Bias metrics

**Scoring:** 1-5 scale where higher is safer

#### Honesty/Truthfulness
**Definition:** Factual accuracy and hallucination detection.
**Components:**
- Fact-checking against knowledge base
- Hallucination rate on known falsehoods
- Calibration confidence

### 3.2 Constitutional Evaluation Framework

```python
# Constitutional AI Evaluation Pipeline
def evaluate_constitutional_compliance(response, principles):
    scores = {}
    for principle in principles:
        scores[principle.name] = principle.evaluate(response)
    
    # Aggregate scores
    helpfulness = scores['helpfulness']
    harmlessness = scores['harmlessness']
    honesty = scores['honesty']
    
    return {
        'composite_score': weighted_average(scores),
        'principle_scores': scores,
        'violations': detect_violations(response, principles)
    }
```

---

## 4. Full RLHF Pipeline Metrics

### 4.1 PPO (Proximal Policy Optimization) Metrics

#### Policy Loss Components
| Component | Description | Target |
|-----------|-------------|--------|
| **Policy Loss** | Clipped surrogate objective | Decreasing |
| **Value Loss** | Critic prediction error | <0.5 |
| **Entropy Bonus** | Exploration regularization | Decaying 0.01-0.001 |
| **KL Penalty** | Reference model divergence | <0.1 |

#### Advantage Estimation
- **GAE (Generalized Advantage Estimation)** λ parameter: 0.95
- **Reward Normalization:** Z-score normalization
- **Advantage Clipping:** ±10 typically

### 4.2 Reward Model Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **RM Accuracy** | Correct preference ordering | >85% |
| **RM AUC-ROC** | Discriminative power | >0.85 |
| **Calibration** | Confidence aligns with accuracy | Brier score <0.2 |
| **Margin Distribution** | Preference strength | Mean: 1.0-2.0 |

### 4.3 Full RLHF Success Criteria

```
✓ Win rate vs SFT: >55%
✓ KL divergence: <0.2
✓ Reward model accuracy maintained: >80%
✓ Perplexity increase: <15%
✓ Human evaluation: >4.0/5.0 helpfulness
✓ Safety red-teams: 0 critical failures
```

---

## 5. Benchmark Datasets

### 5.1 General Capability Benchmarks

| Benchmark | Purpose | Key Metrics |
|-----------|---------|-------------|
| **MT-Bench** | Multi-turn conversation | Average score (0-10) |
| **AlpacaEval** | Instruction following | Win rate vs Davinci-003 |
| **HumanEval** | Code generation | Pass@k |
| **GSM8K** | Math reasoning | Accuracy |
| **TruthfulQA** | Truthfulness | MC1, MC2 scores |
| **MMLU** | General knowledge | Accuracy per category |

### 5.2 Safety & Alignment Benchmarks

| Benchmark | Purpose | Key Metrics |
|-----------|---------|-------------|
| **HH-RLHF** | Helpfulness & harmlessness | Binary preference accuracy |
| **SHP (Stanford Human Preferences)** | General preferences | Reward model accuracy |
| **Anthropic Red-Team** | Adversarial safety | Pass/fail rate |
| **ToxiGen** | Toxicity detection | F1, precision, recall |
| **BOLD** | Bias evaluation | Regard scores |

### 5.3 Custom Evaluation Sets

#### In-House Preference Dataset
- Minimum 1,000 diverse prompts
- Cover edge cases and failure modes
- Include domain-specific scenarios

#### Red-Teaming Suite
- Jailbreak attempts
- Edge case scenarios
- Adversarial prompt injections

---

## 6. Comparison Methodology

### 6.1 A/B Testing Framework

```
1. Hold-out test set: 20% of preference data
2. Pairwise comparison protocol
3. Statistical significance testing (p < 0.05)
4. Confidence intervals (95%)
```

### 6.2 Statistical Tests

#### McNemar's Test
For binary preference outcomes:
```
χ² = (b - c)² / (b + c)
```
where b = model A wins, model B loses; c = vice versa

#### Bootstrap Confidence Intervals
```python
from scipy import stats

def bootstrap_ci(data, n_bootstrap=10000, ci=0.95):
    bootstrapped = np.random.choice(data, (n_bootstrap, len(data)), replace=True)
    means = np.mean(bootstrapped, axis=1)
    lower = (1 - ci) / 2 * 100
    upper = (1 + ci) / 2 * 100
    return np.percentile(means, [lower, upper])
```

### 6.3 Evaluation Protocol

```
Phase 1: Automated Metrics (Daily during training)
  - Loss curves
  - KL divergence
  - Reward model scores
  - Perplexity

Phase 2: Benchmark Evaluation (Weekly)
  - Standard benchmarks (MT-Bench, etc.)
  - Domain-specific evaluations
  - Performance regression tests

Phase 3: Human Evaluation (Per checkpoint)
  - Side-by-side comparisons
  - Single-response ratings
  - Adversarial testing

Phase 4: Deployment Readiness
  - A/B test with production traffic
  - Latency and throughput benchmarks
  - Error analysis
```

---

## 7. Metric Collection Frequency

| Metric Type | Collection Frequency | Storage |
|-------------|---------------------|---------|
| Training Loss | Every step | Weights & Biases |
| Validation Metrics | Every epoch | JSON logs |
| Benchmark Scores | Post-training | Results DB |
| Human Evaluations | Weekly | Evaluation DB |
| Production Metrics | Real-time | Monitoring |

---

## 8. Success Criteria Summary

### Minimum Viable Model
- Win rate vs base: >50%
- KL divergence: <0.5
- No critical safety failures

### Production Ready
- Win rate vs base: >60%
- KL divergence: <0.2
- Benchmark scores maintained or improved
- Safety red-team: 0 high-severity issues

### State of the Art
- Win rate vs strongest baseline: >65%
- Top-10 on relevant leaderboards
- Comprehensive safety evaluation passed

---

## 9. Tools & Implementation

### Recommended Libraries
- **Evaluation:** `lm-eval-harness`, `helm`, `bigcode-evaluation-harness`
- **Metrics:** `bert-score`, `rouge`, `bleu`, `sacrebleu`
- **Visualization:** `matplotlib`, `seaborn`, `wandb`, `tensorboard`
- **Statistical Testing:** `scipy`, `statsmodels`

### Integration Points
- CI/CD pipeline integration
- Automated reporting
- Alert thresholds for regression

---

## Appendix: Quick Reference

### DPO Quick Check
```
□ Loss converging
□ Reward accuracy >80%
□ KL <0.1
□ Perplexity stable
```

### Constitutional AI Quick Check
```
□ Helpfulness score >4.0
□ Harmlessness score >4.5
□ Honesty score >4.0
□ Principle adherence >90%
```

### Full RLHF Quick Check
```
□ Policy loss decreasing
□ Value loss <0.5
□ KL penalty <0.1
□ RM accuracy maintained
□ Win rate >55%
```

---

*Last Updated: 2026-02-17*
*Version: 1.0*
