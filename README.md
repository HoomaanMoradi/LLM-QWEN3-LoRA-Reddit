# LLM LoRA Fine-tuning Pipeline

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch%20Lightning-2.2.5-orange.svg)](https://pytorch-lightning.readthedocs.io/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.51.1-yellow.svg)](https://huggingface.co/transformers/)
[![MLflow](https://img.shields.io/badge/MLflow-2.21.3-blue.svg)](https://mlflow.org/)

A production-ready pipeline for fine-tuning large language models using LoRA (Low-Rank Adaptation) with PyTorch Lightning, Hugging Face Transformers, and MLflow experiment tracking.

## 🚀 Features

- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning using PEFT
- **Multi-GPU Support**: Distributed training with PyTorch Lightning DDP
- **Experiment Tracking**: MLflow integration for logging metrics, parameters, and artifacts
- **Hugging Face Integration**: Native support for HF models and datasets
- **Configurable Pipeline**: YAML-based configuration for easy experimentation
- **Production Ready**: Comprehensive logging, error handling, and artifact management


## 🛠️ Installation and Quick Run

1. **Clone the repository:**
   ```bash
   git clone LLM-QWEN3-LoRA-Reddit
   cd LLM-QWEN3-LoRA-Reddit
   ```

2. **Install dependencies:**
   ```bash
   pip install -e .
   ```

3. **Run the complete pipeline:**
   ```bash
   python -m pipeline.run
   ```

4. **Monitor training:**
   ```bash
   mlflow ui  # Open http://localhost:5000
   ```

## 📁 Project Structure

```
LLMLora/
├── config/
│   └── config.yaml              # Main configuration file
├── pipeline/
│   ├── __init__.py
│   └── run.py                   # Main pipeline entry point
├── src/
│   ├── __init__.py
│   ├── config_reader.py         # YAML configuration loader
│   ├── data_ingestion.py        # HF model & dataset download
│   ├── data_processing.py       # Dataset filtering & preprocessing
│   ├── logger.py                # Centralized logging setup
│   └── training_lightning.py    # LoRA training with Lightning
├── artifacts/                   # Generated artifacts (models, datasets, logs)
│   ├── hf_models/              # Downloaded HF model repositories
│   ├── hf_datasets/            # Raw HF datasets (native format)
│   ├── hf_datasets_processed/  # Filtered datasets
│   └── models/                 # Trained LoRA adapters & tokenizers
├── logs/                       # Application logs
├── mlruns/                     # MLflow experiment tracking data
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🔧 Configuration

The pipeline is configured via `config/config.yaml`:

```yaml
data_ingestion:
  artifact_dir: "artifacts"      # Base directory for all artifacts

llm:
  enabled: true                  # Enable LLM pipeline
  model_name: "Qwen/Qwen3-0.6B" # HuggingFace model identifier
  dataset_name: "pinecone/reddit-qa"  # HuggingFace dataset identifier
  max_length: 128                # Maximum sequence length for tokenization
  min_tokens: 2                  # Minimum tokens required in question/comment
  save_dirname: "qwen3_0_6b"     # Directory name for model artifacts
  
  lora:                          # LoRA configuration
    r: 16                        # LoRA rank
    alpha: 32                    # LoRA alpha (scaling factor)
    dropout: 0.05                # LoRA dropout
    target_modules: ["q_proj", "fc1"]  # Target modules for LoRA
  
  training:                      # Training configuration
    num_train_epochs: 10         # Number of training epochs
    learning_rate: 0.0005        # Learning rate
    logging_steps: 100           # Log training loss every N steps
    batch_size: 2                # Training batch size
    num_workers: 2               # DataLoader workers
    gradient_clip_val: 1.0       # Gradient clipping value
    max_steps: -1                # Max training steps (-1 = use epochs)
```

### GPU Configuration

Control GPU usage by modifying the trainer settings in `src/training_lightning.py`:

```python
# Single GPU
devices=1

# Multiple GPUs
devices=2                    # Use 2 GPUs
devices=[0, 1, 2, 3]        # Use specific GPUs
devices="auto"              # Use all available GPUs

# CPU only
accelerator="cpu", devices=1
```

## 🔄 Pipeline Stages

### 1. Data Ingestion (`src/data_ingestion.py`)
- Downloads and caches HuggingFace model repository locally
- Downloads HuggingFace dataset and saves in native format

**Outputs:**
- `artifacts/hf_models/<model_name>/` - Model repository cache
- `artifacts/hf_datasets/<dataset_name>/` - Dataset in native HF format

### 2. Data Processing (`src/data_processing.py`)
- Loads dataset from disk using `datasets.load_from_disk()`
- Applies configurable filtering (e.g., minimum token count in question/comment)
- Saves processed dataset back to disk in native format

**Outputs:**
- `artifacts/hf_datasets_processed/<dataset_name>/` - Filtered dataset

### 3. Training (`src/training_lightning.py`)
- Loads processed dataset and creates train/validation splits
- Initializes LoRA-adapted model using PEFT
- Trains using PyTorch Lightning with MLflow tracking
- Supports multi-GPU distributed training (DDP)
- Logs training metrics every N steps to both MLflow and log files

**Outputs:**
- `artifacts/models/<model_name>/adapter/` - LoRA adapter weights
- `artifacts/models/<model_name>/tokenizer/` - Tokenizer files
- MLflow experiment data with metrics, parameters, and artifacts

## 📊 Monitoring & Logging

### MLflow Tracking
```bash
mlflow ui
# Open http://localhost:5000
```

View:
- Training metrics (loss curves)
- Hyperparameters
- Model artifacts
- Experiment comparisons

### Log Files
```bash
tail -f logs/log_$(date +%Y-%m-%d).log
```

Training loss is logged every N steps:
```
2024-01-15 10:30:45 - src.training_lightning - INFO - training_loss step=100 loss=2.345678
```

## 🎯Model & Dataset

### Model
- **Qwen/Qwen3-0.6B**
- Any HuggingFace Causal LM with `trust_remote_code=True` support

### Dataset
- **Question-Answer**: `pinecone/reddit-qa`, `squad`, etc.
- Any HuggingFace dataset with `question` and `comment` columns (or similar)

## ⚙️ Advanced Usage

### Custom Models
```yaml
llm:
  model_name: "your-org/your-model"
  lora:
    target_modules: ["q_proj", "k_proj", "v_proj", "fc1", "fc2"]  # Adjust for your model
```

### Custom Datasets
```yaml
llm:
  dataset_name: "your-org/your-dataset"
  min_tokens: 5  # Increase filtering threshold
```

### Memory Optimization
```yaml
llm:
  training:
    batch_size: 1      # Reduce for limited memory
    gradient_accumulation_steps: 4  # Maintain effective batch size
```

### Training from Checkpoint
The pipeline automatically saves checkpoints. To resume training, simply run:
```bash
python -m pipeline.run
```
Lightning will automatically detect and resume from the latest checkpoint.


## 📈 Performance Tips

1. **Multi-GPU Training**: Use `devices="auto"` for automatic multi-GPU detection
2. **Batch Size**: Increase batch size for better GPU utilization
3. **Mixed Precision**: Already enabled via `torch_dtype="auto"`
4. **DataLoader Workers**: Increase `num_workers` for faster data loading
5. **Gradient Accumulation**: Use smaller batches with accumulation for memory efficiency

