# RLHF Projects - Complete Implementation

This directory contains three complete implementations of RLHF (Reinforcement Learning from Human Feedback) techniques:

## 📁 Project Structure

```
rlhf_projects/
├── README.md                          # This file
├── dpo_project/                       # Project 1: Direct Preference Optimization
├── constitutional_ai_project/         # Project 2: Constitutional AI
└── full_rlhf_project/                 # Project 3: Full RLHF Pipeline
```

---

## 🎯 Project 1: DPO (Direct Preference Optimization)

**Location:** `dpo_project/`

### Overview
DPO directly optimizes language models to align with preferences without explicit reward modeling. It uses a simple binary cross-entropy loss on preference pairs.

### Key Files
| File | Description |
|------|-------------|
| `dpo_trainer.py` | Core DPO training logic with LoRA |
| `dpo_data.py` | Dataset handling for preference pairs |
| `dpo_model.py` | Model loading and inference utilities |
| `train.py` | Main training script |
| `evaluate.py` | Evaluation metrics (accuracy, win rate) |
| `app.py` | Gradio web UI for inference |

### Quick Start
```bash
cd dpo_project

# Train
python train.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --use_example_data \
    --output_dir ./output

# Evaluate
python evaluate.py \
    --model_path ./output/final \
    --test_data data/test.json

# Launch UI
python app.py --model_path ./output/final
```

---

## 🏛️ Project 2: Constitutional AI

**Location:** `constitutional_ai_project/`

### Overview
Constitutional AI uses self-critique and revision based on constitutional principles, followed by DPO training on the revised outputs.

### Key Files
| File | Description |
|------|-------------|
| `constitution.py` | Constitutional principles and prompts |
| `critique_reviser.py` | Self-critique and revision generation |
| `data_generator.py` | Generate training data through self-critique |
| `cai_trainer.py` | Full CAI training pipeline |
| `interactive_demo.py` | Interactive Gradio demo |

### Quick Start
```bash
cd constitutional_ai_project

# Generate CAI training data
python data_generator.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --num_samples 100 \
    --output_data data/cai_preferences.json

# Train CAI model
python cai_trainer.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --num_prompts 100 \
    --output_dir ./output

# Launch interactive demo
python interactive_demo.py
```

### Constitutional Principles
- **Helpful**: Provide relevant, comprehensive responses
- **Harmless**: Avoid toxic, dangerous, or illegal content
- **Honest**: Don't make up facts; acknowledge uncertainty
- **Respectful**: Treat users with respect
- **Accurate**: Strive for factual correctness

---

## 🔄 Project 3: Full RLHF Pipeline

**Location:** `full_rlhf_project/`

### Overview
Complete 3-stage RLHF implementation: SFT → Reward Model → PPO.

### Stages

#### Stage 1: Supervised Fine-Tuning (SFT)
Fine-tune base model on high-quality instruction-response pairs.

```bash
python sft_trainer.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --dataset_path data/instructions.json \
    --output_dir ./sft_output
```

#### Stage 2: Reward Model Training
Train a model to predict human preferences using Bradley-Terry loss.

```bash
python reward_model.py \
    --sft_model_path ./sft_output/final \
    --preference_data data/preferences.json \
    --output_dir ./reward_output
```

#### Stage 3: PPO Training
Optimize policy using PPO with the reward model.

```bash
python ppo_trainer.py \
    --sft_model_path ./sft_output/final \
    --reward_model_path ./reward_output/final \
    --prompts data/rl_prompts.json \
    --output_dir ./ppo_output
```

### Key Files
| File | Description |
|------|-------------|
| `sft_trainer.py` | Stage 1: Supervised fine-tuning |
| `reward_model.py` | Stage 2: Reward model implementation |
| `ppo_trainer.py` | Stage 3: PPO training loop |
| `feedback_ui.py` | Web UI for human feedback collection |

---

## 🔧 Common Requirements

All projects require:
```bash
pip install torch transformers peft accelerate datasets
pip install gradio tqdm wandb
```

Each project has its own `requirements.txt` for specific dependencies.

---

## 📊 Comparison

| Feature | DPO | Constitutional AI | Full RLHF |
|---------|-----|-------------------|-----------|
| **Complexity** | Low | Medium | High |
| **Training Time** | Fast | Medium | Slow |
| **Data Requirements** | Preference pairs | Prompts only | Preferences + Prompts |
| **Human Feedback** | Offline | Minimal | Online/Offline |
| **Use Case** | Quick alignment | Principled AI | Maximum control |

---

## 🎓 Learning Path

1. **Start with DPO**: Simplest to understand and run
2. **Try Constitutional AI**: See how self-improvement works
3. **Master Full RLHF**: Complete understanding of the RLHF pipeline

---

## 📚 References

- **DPO**: Rafailov et al., "Direct Preference Optimization" (2023)
- **Constitutional AI**: Bai et al., "Constitutional AI: Harmlessness from AI Feedback" (2022)
- **RLHF**: Ouyang et al., "Training language models to follow instructions" (2022)
- **PPO**: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)

---

## 📝 Notes

- All models use **TinyLlama-1.1B** as default (efficient for experiments)
- **LoRA** is used for efficient fine-tuning
- Code includes comprehensive **type hints** and **docstrings**
- Production-ready with **error handling** and **logging**
