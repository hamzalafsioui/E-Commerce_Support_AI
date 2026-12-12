# E-Commerce Customer Support AI (`Qwen2.5-1.5B-Instruct` + LoRA / QLoRA + vLLM)

An end-to-end LLM fine-tuning, evaluation, and deployment project that adapts **`Qwen/Qwen2.5-1.5B-Instruct`** on the **Bitext Customer Support LLM Chatbot Training Dataset** (`26,872` conversations across `11` categories and `27` intents) for automated e-commerce customer support (orders, payments, refunds, shipping, deliveries, invoices, subscriptions, and account management).

## Project Pipeline

| Step | Notebook | Summary |
|---|---|---|
| **1. Data Exploration & NLP Preprocessing** | `notebooks/01_data_exploration_preprocessing.ipynb` | Load Bitext dataset, audit nulls/duplicates/placeholders, clean text, analyze Qwen2.5 tokenizer, format ChatML (`System`/`User`/`Assistant`), stratified `80/10/10` split |
| **2. Transformers & LLM Preparation** | `notebooks/02_transformers_and_qwen_prep.ipynb` | Load `Qwen/Qwen2.5-1.5B-Instruct`, inspect parameters, 28 decoder layers, GQA heads, RoPE, Layer 0 shapes, and verify forward pass |
| **3. LoRA Fine-Tuning (BF16)** | `notebooks/03_lora_finetuning.ipynb` | PEFT LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `q/k/v/o_proj`), `SFTTrainer` + `EarlyStoppingCallback(patience=2)`, up to 10 epochs |
| **4a. QLoRA Fine-Tuning (4-bit NF4)** | `notebooks/04_qlora_finetuning.ipynb` | 4-bit NF4 + Double Quantization (`BitsAndBytesConfig`), `paged_adamw_8bit`, identical LoRA config & Early Stopping |
| **4b. Comparative Evaluation** | `notebooks/05_evaluation_and_comparison.ipynb` | Test-set generation (`Base`, `LoRA`, `QLoRA`), `BLEU` / `ROUGE` / `BERTScore`, VRAM/loss comparison, human eval sheet, adapter merge |
| **5. vLLM Deployment** *(to run later)* | `notebooks/06_vllm_deployment.ipynb` | Serve merged model with `vllm serve` (OpenAI-compatible `/v1/chat/completions`), streaming test, and latency/throughput benchmark |

## Step 1 | Data Exploration & Tokenization Results

- **Total Conversations**: `26,872` (`11` categories, `27` balanced intents with `950` to `1,000` samples each)
- **Data Quality**: `0` nulls, `0` empty strings, `0` exact row duplicates, `0` multi-intent conflicts, `391` unique `{{...}}` placeholders preserved; normalized `551` instructions and `581` responses
- **Tokenizer (`Qwen2Tokenizer`)**: `vocab_size = 151,643` (`151,665` total with special tokens `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`)
- **ChatML Conversation Tokens**: min `75`, median `172.0`, mean `192.34`, p95 `324.0`, max `547` (`99.97%` fit in `512` tokens; `100%` fit in `1,024`)
- **Stratified Splits (80/10/10, `seed=42`)**: Train `21,497` (`80.0%`) | Validation `2,687` (`10.0%`) | Test `2,688` (`10.0%`)

![Bitext Category Distribution](outputs/plots/category_distribution.png)

![Token Length Distributions](outputs/plots/token_length_distributions.png)

## Step 2 | `Qwen2.5-1.5B-Instruct` Inspection

- **Architecture**: `Qwen2ForCausalLM` (`28` decoder layers, `hidden_size=1536`, `intermediate_size=8960`, `silu`)
- **Attention (GQA)**: `12` Query heads / `2` Key-Value heads (`head_dim=128`), `max_position_embeddings=32,768`
- **Parameters**: `1,543,714,304` total (`233,373,696` embeddings + `1,310,339,072` decoder layers, tied word embeddings)
- **Theoretical Weight Memory**: `5.75 GB` (FP32) | `2.88 GB` (BF16) | `0.72 GB` (INT4)

## Steps 3 & 4 | LoRA vs. QLoRA Training Comparison

Both models trained with `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`, `max_length=512`, `effective_batch_size=32`, `lr=2e-4`, and `EarlyStoppingCallback(patience=2)`:

| Method | Precision | GPU | Load VRAM | Peak VRAM | Epochs Completed | Best Val Loss | Final Train Loss | Training Time |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **LoRA** | `torch.bfloat16` | NVIDIA GeForce RTX 4090 | `2.892 GB` | `3.843 GB` | `9.0` (best: Epoch 7) | **`0.4657`** | **`0.4698`** | `110.13 min` |
| **QLoRA** | `4-bit NF4 + Double Quant` | NVIDIA GeForce RTX 5090 | `3.099 GB` | **`3.250 GB`** | `9.0` (best: Epoch 7) | `0.4689` | `0.4725` | `144.18 min` |

- **Memory Savings**: QLoRA reduced peak training VRAM by **~15.4%** (`3.250 GB` vs. `3.843 GB`) while achieving nearly identical validation loss (`0.4689` vs. `0.4657`).

| LoRA Loss Curve | QLoRA Loss Curve |
|---|---|
| ![LoRA Loss Curve](outputs/plots/lora_loss_curve.png) | ![QLoRA Loss Curve](outputs/plots/qlora_loss_curve.png) |

![LoRA vs QLoRA Training Comparison](outputs/plots/lora_vs_qlora_training.png)

## Step 4 | Test Set Evaluation (`Base` vs. `LoRA` vs. `QLoRA`)

Evaluated on `300` stratified test conversations across all `27` intents (`outputs/eval/automatic_metrics.json`):

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-P | BERTScore-R | BERTScore-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`Qwen2.5-1.5B-Instruct`)** | `8.98` | `40.07` | `12.41` | `22.68` | `86.37` | `87.28` | `86.80` |
| **LoRA (`BF16`)** | **`30.66`** | `59.29` | `31.49` | `42.77` | `91.88` | `92.04` | `91.95` |
| **QLoRA (`4-bit NF4`)** | `30.64` | **`59.64`** | **`32.09`** | **`42.94`** | **`91.94`** | **`92.05`** | **`91.98`** |

![Automatic Metrics Comparison](outputs/plots/metrics_comparison.png)

### Key Takeaways & Model Choice
- Fine-tuning yields a **+21.7 BLEU**, **+20.3 ROUGE-L**, and **+5.18 BERTScore-F1** improvement over the base `Qwen2.5-1.5B-Instruct` model, teaching the model domain-specific support workflows and template placeholder conventions (`{{Order Number}}`, `{{Delivery Country}}`, `{{Website URL}}`).
- **QLoRA** slightly outperforms **LoRA** on `ROUGE-1/2/L` (`42.94` vs. `42.77`) and `BERTScore-F1` (`91.98` vs. `91.95`) while requiring lower peak VRAM (`3.25 GB`). The winning adapter is merged in BF16 into `models/qwen2.5-1.5b-support-merged` for vLLM serving.

## Step 5 | vLLM Deployment (`notebooks/06_vllm_deployment.ipynb`)

> **Status**: Ready to run on Vast.ai. After running `notebooks/06_vllm_deployment.ipynb`, add the vLLM API output screenshot and `outputs/eval/vllm_benchmark.json` latency/throughput metrics here.

```bash
vllm serve ./models/qwen2.5-1.5b-support-merged \
  --served-model-name qwen2.5-1.5b-ecommerce \
  --host 0.0.0.0 --port 8000 \
  --dtype auto --max-model-len 2048
```

## Repository Structure

```text
E-Commerce Support AI/
├── data/
│   └── data.txt
├── notebooks/
│   ├── 01_data_exploration_preprocessing.ipynb
│   ├── 02_transformers_and_qwen_prep.ipynb
│   ├── 03_lora_finetuning.ipynb
│   ├── 04_qlora_finetuning.ipynb
│   ├── 05_evaluation_and_comparison.ipynb
│   └── 06_vllm_deployment.ipynb
├── outputs/
│   ├── eval/automatic_metrics.json
│   ├── lora/training_metrics.json
│   ├── qlora/training_metrics.json
│   └── plots/
│       ├── category_distribution.png
│       ├── token_length_distributions.png
│       ├── lora_loss_curve.png
│       ├── qlora_loss_curve.png
│       ├── lora_vs_qlora_training.png
│       └── metrics_comparison.png
├── src/
│   ├── __init__.py
│   └── config.py
├── requirements.txt
└── requirements-gpu.txt
```

## Setup

### Local (Preprocessing & Model Inspection)
```powershell
uv venv .venv --python 3.10
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Vast.ai GPU (Training, Evaluation & vLLM)
```bash
pip install -r requirements-gpu.txt
jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```
