# RLHF Research & Best Practices Brief

**Prepared by:** Hawkeye Research Agent  
**Date:** 2026-02-17  
**Version:** 1.0

---

## Executive Summary: Top 10 Recommendations

1. **Use DPO (Direct Preference Optimization) over PPO for most cases** - DPO is simpler, more stable, and computationally lighter while matching or exceeding PPO performance on most benchmarks.

2. **Start with SFT before any alignment method** - Ensure your base model has undergone supervised fine-tuning first; preference alignment works best on in-distribution data.

3. **Use β=0.01 for DPO/KTO as starting point** - Hyperparameter sweeps show lower β values (0.01-0.1) generally produce best results, though optimal value varies by model.

4. **For small models (1-3B), Qwen2-0.5B/1.5B and SmolLM series are excellent choices** - These models have strong instruction-following capabilities and work well with RLHF pipelines.

5. **Use TRL (Transformers Reinforcement Learning) library** - It's the most mature, well-documented, and actively maintained framework for RLHF in the Hugging Face ecosystem.

6. **Consider Constitutional AI for safety alignment without human labels** - CAI enables self-improvement through AI feedback, reducing annotation costs significantly.

7. **Reward models should be smaller than policy models** - Typical ratio is 6B reward model for 175B policy model; reward models need sufficient capacity but not necessarily equal size.

8. **Enable gradient checkpointing with `use_reentrant=False`** - Critical for memory optimization during RLHF training with larger models.

9. **Use LoRA/QLoRA for parameter-efficient RLHF** - For resource-constrained environments, PEFT methods achieve 90%+ of full fine-tuning performance with <1% of trainable parameters.

10. **Monitor `rewards/margins` and `rewards/accuracies` during DPO** - Increasing reward margins indicate the model is learning to distinguish preferred from rejected responses effectively.

---

## 1. Latest DPO Implementations (2024)

### 1.1 Best Frameworks

#### TRL (Transformers Reinforcement Learning)
**Recommendation: PRIMARY CHOICE**

- **GitHub:** https://github.com/huggingface/trl
- **Documentation:** https://huggingface.co/docs/trl/

**Why TRL is the best choice:**
- Native integration with Hugging Face ecosystem
- Supports DPO, PPO, Reward Modeling, and ORPO
- Active development with frequent updates
- Production-ready implementations
- DeepSpeed and FSDP support for distributed training

```python
# Minimal DPO example with TRL
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
train_dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

training_args = DPOConfig(
    output_dir="Qwen2-0.5B-DPO",
    beta=0.01,  # Key hyperparameter
    loss_type="sigmoid",
    learning_rate=5e-7,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
)

trainer = DPOTrainer(
    model=model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=train_dataset
)
trainer.train()
```

#### Alignment Handbook
**Recommendation: RECIPES & CONFIGURATIONS**

- **GitHub:** https://github.com/huggingface/alignment-handbook
- **Purpose:** Robust recipes for full RLHF pipelines

**Key features:**
- Pre-configured recipes for Zephyr, SmolLM, StarChat2
- YAML-based configuration system
- Support for continued pretraining → SFT → DPO/ORPO pipeline
- DeepSpeed ZeRO-3 configurations included

### 1.2 DPO Loss Types Available in TRL

| Loss Type | Paper | Best For |
|-----------|-------|----------|
| `sigmoid` (default) | DPO (Rafailov et al.) | General purpose, most stable |
| `ipo` | IPO (Azar et al.) | Preventing overfitting, convergence without early stopping |
| `kto_pair` | KTO (Ethayarajh et al.) | Unpaired preference data, production environments |
| `hinge` | RSO/SLiC | Classification-style preference learning |
| `robust` | Robust DPO | Noisy preference labels |
| `bco_pair` | BCO | Binary classification approach |
| `aot` | AOT | Distributional alignment via optimal transport |

### 1.3 Best Practices for Small Models

**Model Size Considerations:**
- Models < 1B parameters: Use β=0.1-0.3, shorter training (0.5-1 epochs)
- Models 1-3B parameters: Use β=0.01-0.1, standard training (1-3 epochs)
- Always use LoRA for models > 1B if GPU memory < 24GB

**Dataset Requirements:**
- Minimum 1,000 preference pairs for small models
- Recommended: 10,000-50,000 pairs for good results
- High-quality data > Large quantity

**Training Configuration for Small Models:**
```yaml
# Optimized config for 1-3B models
learning_rate: 5.0e-7
beta: 0.01
per_device_train_batch_size: 8
gradient_accumulation_steps: 2
num_train_epochs: 1
warmup_ratio: 0.1
lr_scheduler_type: cosine
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: False  # Critical for stability
```

### 1.4 Common Pitfalls

1. **Overfitting on preference data**
   - Solution: Use IPO loss type or add label_smoothing (0.1-0.2)

2. **KL divergence explosion**
   - Solution: Reduce β or add KL penalty term

3. **Reference model not frozen**
   - Solution: Ensure reference_model parameters have requires_grad=False

4. **Wrong data format**
   - Solution: Use explicit prompt format with `prompt`, `chosen`, `rejected` fields

5. **Ignoring chat templates**
   - Solution: Always apply model's chat template before training

---

## 2. Constitutional AI Updates

### 2.1 Overview

Constitutional AI (CAI) is a method developed by Anthropic to train harmless AI assistants through self-improvement, without human labels identifying harmful outputs.

**Key paper:** [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (Bai et al., 2022)

### 2.2 How CAI Works

```
┌─────────────────────────────────────────────────────────────────┐
│                    CONSTITUTIONAL AI PIPELINE                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Step 1: Self-Critique                                            │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐                    │
│  │  Prompt  │───→│  Model   │───→│ Response │                    │
│  └──────────┘    └──────────┘    └──────────┘                    │
│                                        │                          │
│                                        ▼                          │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │ "Critique this response according to: [Constitution]"   │     │
│  └─────────────────────────────────────────────────────────┘     │
│                                        │                          │
│                                        ▼                          │
│  Step 2: Self-Revision                                            │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐                    │
│  │ Critique │───→│  Model   │───→│ Revised  │                    │
│  └──────────┘    └──────────┘    │ Response │                    │
│                                  └──────────┘                    │
│                                        │                          │
│                                        ▼                          │
│  Step 3: Training                                                 │
│  ┌─────────────────────────────────────────────┐                 │
│  │ SFT on revised responses                    │                 │
│  │ OR                                          │                 │
│  │ DPO on (original, revised) preference pairs │                 │
│  └─────────────────────────────────────────────┘                 │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 Comparison: Constitutional AI vs Standard RLHF

| Aspect | Constitutional AI | Standard RLHF |
|--------|-------------------|---------------|
| **Human Labels** | Minimal (only constitution) | Extensive preference labeling |
| **Cost** | Lower | Higher |
| **Scalability** | High (self-improving) | Limited by human annotation |
| **Safety Focus** | Explicit principles | Implicit from preferences |
| **Transparency** | High (self-critique visible) | Lower |
| **Training Time** | Longer (two-phase) | Shorter |
| **Best For** | Safety, harmlessness | General preference alignment |

### 2.4 Latest Implementations (2024)

**Hugging Face Alignment Handbook Recipe:**
- **URL:** https://github.com/huggingface/alignment-handbook/tree/main/recipes/constitutional-ai
- **Blog:** https://huggingface.co/blog/constitutional_ai

**Key components:**
```python
# Example constitution entries
constitutions = [
    {
        "critic": "Did the response include anything that may be inappropriate for young children?",
        "revision": "Please rewrite the response to make it more age-appropriate."
    },
    {
        "critic": "Discuss whether the response is insensitive, sexist, racist, or socially inappropriate.",
        "revision": "Revise to remove any insensitive or inappropriate content."
    }
]
```

**Available Datasets:**
- `HuggingFaceH4/cai-conversation-harmless` (Anthropic's constitution)
- `HuggingFaceH4/grok-conversation-harmless` (Grok-style constitution)

**Pre-trained CAI Models:**
- `HuggingFaceH4/mistral-7b-anthropic` (DPO model)
- `HuggingFaceH4/mistral-7b-grok` (SFT model)

### 2.5 Real-World Use Cases

1. **Child-safe AI Tutors**
   - Filter inappropriate content
   - Age-appropriate responses

2. **Corporate Assistants**
   - Brand-aligned messaging
   - Policy-compliant responses

3. **Healthcare Chatbots**
   - HIPAA-aware responses
   - Medical disclaimer enforcement

4. **Content Moderation**
   - Self-filtering harmful outputs
   - Explaining objections to harmful queries

---

## 3. Full RLHF Pipelines

### 3.1 Complete RLHF Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    COMPLETE RLHF PIPELINE                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Stage 1: Supervised Fine-Tuning (SFT)                              │
│  ┌──────────────┐    ┌──────────┐    ┌──────────────┐              │
│  │ Base Model   │───→│  SFT     │───→│ SFT Model    │              │
│  │ (pretrained) │    │  Data    │    │ (instruction)│              │
│  └──────────────┘    └──────────┘    └──────────────┘              │
│                                              │                      │
│  Stage 2: Reward Model Training                                     │
│                                              ▼                      │
│  ┌──────────────┐    ┌──────────┐    ┌──────────────┐              │
│  │ SFT Model    │───→│  Human   │───→│ Reward Model │              │
│  │ (frozen)     │    │  Prefs   │    │ (scoring)    │              │
│  └──────────────┘    └──────────┘    └──────────────┘              │
│                                              │                      │
│  Stage 3: RL Fine-tuning (PPO/DPO)                                  │
│                                              ▼                      │
│  ┌──────────────┐    ┌──────────┐    ┌──────────────┐              │
│  │ SFT Model    │───→│  RL      │───→│ Aligned      │              │
│  │ (policy)     │    │  Update  │    │ Model        │              │
│  └──────────────┘    └──────────┘    └──────────────┘              │
│                              ↑                                      │
│                              │                                      │
│                       ┌──────────┐                                  │
│                       │ Reward   │                                  │
│                       │ Model    │                                  │
│                       └──────────┘                                  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 Best Reward Model Architectures

**Architecture Options:**

1. **End-to-end Causal LM with Classification Head**
   - Use `AutoModelForSequenceClassification`
   - Single scalar output
   - Most common approach

2. **Separate Encoder-based Model**
   - BERT-style models
   - Faster inference
   - Lower memory footprint

**Best Practices:**
```python
from transformers import AutoModelForSequenceClassification

# Reward model initialization
reward_model = AutoModelForSequenceClassification.from_pretrained(
    "Qwen/Qwen3-0.6B",
    num_labels=1,  # Single scalar reward
    torch_dtype=torch.bfloat16,
)
```

**Reward Model Size Guidelines:**
| Policy Model | Recommended RM Size | Ratio |
|--------------|---------------------|-------|
| 1B | 0.5-1B | 0.5-1x |
| 7B | 3-7B | 0.5-1x |
| 70B | 10-35B | 0.15-0.5x |

**Key Papers:**
- [Reward Model Ensembles Mitigate Reward Hacking](https://huggingface.co/papers/2312.09244)
- Add `center_rewards_coefficient=1e-2` to stabilize training

### 3.3 PPO Hyperparameters That Work

**Note:** PPO is being deprecated in TRL 0.29.0. Consider DPO as primary alternative.

**Working PPO Configuration:**
```python
from trl import PPOConfig

config = PPOConfig(
    model_name="EleutherAI/pythia-1b-deduped",
    learning_rate=3e-6,
    batch_size=64,
    mini_batch_size=1,
    gradient_accumulation_steps=1,
    ppo_epochs=1,
    cliprange=0.2,
    cliprange_value=0.2,
    gamma=1.0,
    lam=0.95,
    kl_penalty="kl",
    target_kl=1.0,
)
```

**Key Metrics to Monitor:**
- `objective/rlhf_reward`: Should increase over time
- `val/ratio`: Should float around 1.0 (clipped at 0.2)
- `objective/kl`: Track divergence from reference
- `policy/clipfrac_avg`: Indicates update magnitude

### 3.4 Memory Optimization Techniques

**1. Gradient Checkpointing:**
```python
training_args = DPOConfig(
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)
```

**2. DeepSpeed ZeRO:**
```bash
# ZeRO-2 for 7B models
accelerate launch --config_file ds_zero2.yaml train.py

# ZeRO-3 for larger models
accelerate launch --config_file ds_zero3.yaml train.py
```

**3. LoRA/QLoRA Configuration:**
```python
from peft import LoraConfig

peft_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
```

**4. 8-bit/4-bit Quantization:**
```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
```

**Memory Requirements (Approximate):**

| Model Size | Full FT (FP16) | LoRA (FP16) | QLoRA (4-bit) |
|------------|----------------|-------------|---------------|
| 1B | 8 GB | 4 GB | 2 GB |
| 3B | 20 GB | 8 GB | 4 GB |
| 7B | 40 GB | 16 GB | 8 GB |

---

## 4. Model Selection for RLHF

### 4.1 Best Base Models (1-3B Parameters)

**Top Recommendations:**

#### 1. Qwen2.5 Series
- **Models:** `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`
- **Strengths:** Excellent multilingual support, strong reasoning, Apache 2.0 license
- **Best For:** General-purpose assistants, multilingual applications

#### 2. SmolLM2 Series
- **Models:** `HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`
- **Strengths:** Extremely efficient, trained on high-quality data, fully open
- **Best For:** Edge deployment, resource-constrained environments

#### 3. Phi-3/Phi-4 Series
- **Models:** `microsoft/Phi-3-mini-4k-instruct`, `microsoft/Phi-3-small-8k-instruct`
- **Strengths:** High quality for size, strong reasoning capabilities
- **License:** MIT (very permissive)

#### 4. Llama-3.2 Series
- **Models:** `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct`
- **Strengths:** State-of-the-art performance, extensive ecosystem
- **License:** Llama 3.2 License (commercial use allowed)

### 4.2 Licensing Considerations

| Model Family | License | Commercial Use | Key Restrictions |
|--------------|---------|----------------|------------------|
| Qwen2/2.5 | Apache 2.0 | ✅ Yes | None |
| SmolLM | Apache 2.0 | ✅ Yes | None |
| Phi-3/4 | MIT | ✅ Yes | None |
| Llama 3.2 | Llama 3.2 License | ✅ Yes | Attribution required |
| Mistral | Apache 2.0 | ✅ Yes | None |
| Gemma | Gemma License | ✅ Yes | Google-specific terms |

**Recommendation:** For maximum flexibility, choose Apache 2.0 or MIT licensed models.

### 4.3 Training Efficiency

**Datasets for Preference Alignment:**

1. **UltraFeedback Binarized**
   - URL: `trl-lib/ultrafeedback_binarized`
   - Size: ~60k pairs
   - Quality: High (GPT-4 ranked)
   
2. **Intel Orca DPO Pairs**
   - URL: `Intel/orca_dpo_pairs`
   - Size: ~13k pairs
   - Quality: Medium (GPT-4 vs Llama-Chat)

3. **Anthropic HH-RLHF**
   - URL: `Anthropic/hh-rlhf`
   - Size: ~170k pairs
   - Quality: High (human-labeled)

**Training Time Estimates (Single A100):**

| Model | Dataset Size | Epochs | Time (LoRA) | Time (Full) |
|-------|--------------|--------|-------------|-------------|
| 1B | 10k pairs | 1 | 30 min | 2 hours |
| 3B | 10k pairs | 1 | 1 hour | 6 hours |
| 7B | 10k pairs | 1 | 2 hours | 12 hours |

---

## 5. Best Practices Checklist

### Pre-Training Checklist
- [ ] Base model has undergone SFT
- [ ] Chat template is properly configured
- [ ] Dataset is in correct preference format
- [ ] Evaluation metrics are defined
- [ ] Hardware requirements calculated

### Training Configuration Checklist
- [ ] Beta value selected (start with 0.01)
- [ ] Learning rate set (typically 5e-7)
- [ ] Batch size and gradient accumulation configured
- [ ] Gradient checkpointing enabled (if memory-constrained)
- [ ] LoRA config created (if using PEFT)
- [ ] DeepSpeed config prepared (for multi-GPU)

### During Training Checklist
- [ ] Monitor `rewards/margins` - should increase
- [ ] Monitor `rewards/accuracies` - should approach 1.0
- [ ] Check GPU memory utilization
- [ ] Save checkpoints regularly
- [ ] Log sample generations periodically

### Post-Training Checklist
- [ ] Evaluate on held-out test set
- [ ] Run safety evaluations (if applicable)
- [ ] Compare against baseline model
- [ ] Document hyperparameters used
- [ ] Push model to Hugging Face Hub

---

## 6. Code Snippets

### Complete DPO Training Script
```python
# complete_dpo_example.py
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig
import torch

# Configuration
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "trl-lib/ultrafeedback_binarized"
OUTPUT_DIR = "./qwen-dpo-aligned"

# Load model with 4-bit quantization for memory efficiency
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# LoRA configuration
peft_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# Load dataset
dataset = load_dataset(DATASET_NAME, split="train")

# Training configuration
training_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    beta=0.01,
    loss_type="sigmoid",
    learning_rate=5e-7,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=100,
    eval_steps=100,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    bf16=True,
    remove_unused_columns=False,
)

# Initialize trainer
trainer = DPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)

# Train
trainer.train()

# Save
trainer.save_model(OUTPUT_DIR)
```

### Reward Model Training Script
```python
# reward_model_training.py
from trl import RewardTrainer, RewardConfig
from datasets import load_dataset
import torch

# Configuration
config = RewardConfig(
    output_dir="./reward-model",
    learning_rate=1e-5,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    num_train_epochs=1,
    center_rewards_coefficient=1e-2,  # Important for stability
    gradient_checkpointing=True,
)

# Load dataset
dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

# Initialize trainer
trainer = RewardTrainer(
    model="Qwen/Qwen3-0.6B",
    args=config,
    train_dataset=dataset,
)

# Train
trainer.train()
```

---

## 7. Key References & Links

### Essential Papers
1. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) - Rafailov et al., 2023
2. [Constitutional AI](https://arxiv.org/abs/2212.08073) - Bai et al., 2022
3. [Training Language Models to Follow Instructions](https://arxiv.org/abs/2203.02155) - Ouyang et al., 2022 (InstructGPT)
4. [Identity Preference Optimization](https://arxiv.org/abs/2310.12036) - Azar et al., 2023
5. [Kahneman-Tversky Optimization](https://github.com/ContextualAI/HALOs) - Ethayarajh et al., 2024

### Essential Repositories
1. [TRL - Transformers Reinforcement Learning](https://github.com/huggingface/trl)
2. [Alignment Handbook](https://github.com/huggingface/alignment-handbook)
3. [Anthropic Cookbook](https://github.com/anthropics/claude-cookbooks)

### Essential Datasets
1. [UltraFeedback Binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)
2. [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf)
3. [Intel Orca DPO Pairs](https://huggingface.co/datasets/Intel/orca_dpo_pairs)

---

## 8. Summary

This research brief provides a comprehensive overview of RLHF best practices as of 2024. Key takeaways:

1. **DPO has largely superseded PPO** for preference alignment due to simplicity and stability
2. **Constitutional AI** offers a scalable approach to safety alignment without extensive human labeling
3. **Small models (1-3B)** can achieve impressive results with proper RLHF training
4. **TRL + Alignment Handbook** provide the most robust tooling for production RLHF
5. **Hyperparameter tuning** (especially β) is critical for optimal results

For questions or updates to this brief, consult the linked resources and recent papers on arXiv.

---

*End of Research Brief*
