"""PyTorch Lightning-based LoRA fine-tuning for Large Language Models.

This module implements the training stage of the LLM LoRA fine-tuning pipeline
using PyTorch Lightning framework for scalable, multi-GPU training. It provides
a complete training orchestration with experiment tracking via MLflow.

Key features:
- LoRA (Low-Rank Adaptation) fine-tuning using PEFT library
- Multi-GPU distributed training with PyTorch Lightning DDP
- MLflow integration for experiment tracking and artifact logging
- Native Hugging Face dataset loading and processing
- Configurable training parameters via YAML configuration
- Automatic checkpoint saving and model artifact persistence
- Robust error handling and comprehensive logging

The module supports fine-tuning of any Hugging Face Causal Language Model
(e.g., Qwen3) using parameter-efficient LoRA adapters.
This approach enables fine-tuning large models with reduced memory requirements
while maintaining training quality.

Architecture:
- LLMConfig: Dataclass for structured parameter management
- QAHFDataset: Custom dataset wrapper for question-answer tokenization
- CausalLMModule: Lightning module wrapping PEFT-enabled language model
- LLMTraining: Main orchestrator for complete training pipeline

Data flow:
1. Load processed datasets from artifacts/hf_datasets_processed/
2. Create train/validation splits if not already present
3. Initialize LoRA-adapted model with PEFT configuration
4. Train with Lightning using configured parameters
5. Save LoRA adapter and tokenizer artifacts
6. Log all metrics and artifacts to MLflow

The training process preserves the base model weights and only trains
the LoRA adapter parameters, enabling efficient fine-tuning and easy
deployment of multiple task-specific adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset
from pytorch_lightning.loggers import MLFlowLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
)
from peft import LoraConfig, get_peft_model
from datasets import load_from_disk, Dataset as HFDataset, DatasetDict as HFDatasetDict

from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class LLMConfig:
    """Configuration dataclass for LLM training parameters.
    
    This dataclass provides structured access to all training parameters,
    enabling type checking and easy parameter passing throughout the training
    pipeline. All parameters are extracted from the YAML configuration.
    
    Attributes:
        model_name: Hugging Face model identifier (e.g., "Qwen/Qwen3-0.6B")
        max_length: Maximum sequence length for tokenization
        batch_size: Training batch size per GPU
        num_workers: Number of DataLoader worker processes
        num_train_epochs: Number of training epochs
        learning_rate: Learning rate for AdamW optimizer
        logging_steps: Log training metrics every N steps
        gradient_clip_val: Gradient clipping value (0.0 = disabled)
        max_steps: Maximum training steps (-1 = use epochs)
        lora_r: LoRA rank (dimensionality of adaptation)
        lora_alpha: LoRA scaling parameter
        lora_dropout: Dropout rate for LoRA layers
        lora_target_modules: List of module names to apply LoRA to
        save_dirname: Directory name for saving model artifacts
    """
    model_name: str
    max_length: int
    batch_size: int
    num_workers: int
    num_train_epochs: int
    learning_rate: float
    logging_steps: int
    gradient_clip_val: float
    max_steps: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: List[str]
    save_dirname: str


class QAHFDataset(Dataset):
    """PyTorch Dataset wrapper for Hugging Face question-answer datasets.
    
    This dataset class provides lazy tokenization of question-answer pairs
    for causal language modeling. It automatically detects question and comment
    columns and formats them for training with proper attention masking.
    
    The dataset concatenates question and comment text with a newline separator
    and tokenizes the combined text for causal language modeling training.
    Labels are identical to input_ids for standard causal LM loss computation.
    
    Attributes:
        ds: Underlying Hugging Face dataset
        tokenizer: Tokenizer for text processing
        max_length: Maximum sequence length for tokenization
        q_col: Name of the question column (auto-detected)
        c_col: Name of the comment/answer column (auto-detected)
    """

    def __init__(self, ds: HFDataset, tokenizer: AutoTokenizer, max_length: int) -> None:
        """Initialize the dataset with tokenizer and length constraints.
        
        Args:
            ds: Hugging Face dataset containing question-answer pairs
            tokenizer: Pre-trained tokenizer for text processing
            max_length: Maximum sequence length for truncation/padding
            
        Raises:
            ValueError: If required question/comment columns are not found
        """
        self.ds = ds
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Auto-detect question and comment column names from first example
        example = ds[0]
        self.q_col = None
        self.c_col = None
        for column_name in example.keys():
            column_lower = column_name.lower()
            if self.q_col is None and column_lower.startswith("question"):
                self.q_col = column_name
            if self.c_col is None and column_lower.startswith("comment"):
                self.c_col = column_name
                
        if not self.q_col or not self.c_col:
            raise ValueError(
                f"Dataset must include 'question' and 'comment' columns (or similarly named). "
                f"Found columns: {list(example.keys())}"
            )
        
        logger.info(f"Using columns: question='{self.q_col}', comment='{self.c_col}'")

    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return len(self.ds)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a tokenized training example.
        
        Args:
            idx: Index of the example to retrieve
            
        Returns:
            Dictionary containing:
                - input_ids: Tokenized input sequence
                - attention_mask: Attention mask for the sequence
                - labels: Labels for causal language modeling (same as input_ids)
        """
        row = self.ds[idx]
        # Format as question + newline + comment for causal LM training
        combined_text = f"{row[self.q_col]}\n{row[self.c_col]}"
        
        # Tokenize with truncation and padding
        tokens = self.tokenizer(
            combined_text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        # Extract tensors and remove batch dimension
        input_ids = tokens.input_ids.squeeze(0)
        attention_mask = tokens.attention_mask.squeeze(0)
        
        # For causal LM, labels are the same as input_ids
        labels = input_ids.clone()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


class CausalLMModule(pl.LightningModule):
    """PyTorch Lightning module for LoRA-adapted Causal Language Models.
    
    This module wraps a Hugging Face Causal LM with PEFT LoRA adaptation,
    providing the Lightning interface for distributed training. It handles
    model initialization, tokenizer setup, training steps, and optimizer
    configuration.
    
    The module supports custom models requiring trust_remote_code (e.g., Qwen3)
    with robust fallback mechanisms for tokenizer and model loading.
    
    Attributes:
        tokenizer: Hugging Face tokenizer for the model
        model: PEFT-wrapped base model with LoRA adaptation applied
    """
    
    def __init__(self, model_name: str, learning_rate: float, lora_cfg: LoraConfig, logging_steps: int):
        """Initialize the Lightning module with LoRA-adapted model.
        
        Args:
            model_name: Hugging Face model identifier
            learning_rate: Learning rate for optimizer
            lora_cfg: LoRA configuration from PEFT
            logging_steps: Frequency of training loss logging
            
        Raises:
            Exception: If model or tokenizer loading fails
        """
        super().__init__()
        # Save hyperparameters (excluding lora_cfg to avoid serialization issues)
        self.save_hyperparameters(ignore=["lora_cfg"])
        
        # Robust tokenizer loading with fallback for custom models
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=True, trust_remote_code=True
            )
            logger.info(f"Loaded fast tokenizer for {model_name}")
        except Exception as e:
            logger.warning(f"Fast tokenizer failed for {model_name}: {e}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=False, trust_remote_code=True
            )
            logger.info(f"Loaded slow tokenizer for {model_name}")
            
        # Ensure pad token exists for proper batching
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Set pad_token to eos_token for proper batching")
        
        # Load base model with robust architecture support
        # First attempt: Load config separately to register custom architectures
        try:
            config = AutoConfig.from_pretrained(
                model_name, trust_remote_code=True, local_files_only=False
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                config=config,
                torch_dtype=torch.float32,  # Use float32 for training stability
                trust_remote_code=True,
                local_files_only=False,
            )
            logger.info(f"Loaded model {model_name} with pre-loaded config")
        except Exception as e:
            logger.warning(
                f"AutoConfig load failed for {model_name}: {e}. "
                f"Falling back to direct model load with trust_remote_code."
            )
            # Fallback: Direct model loading for older transformers versions
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                local_files_only=False,
            )
            logger.info(f"Loaded model {model_name} with direct loading")
        
        # Apply LoRA adaptation to the base model
        self.model = get_peft_model(base_model, lora_cfg)
        
        # Log model and LoRA information
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"LoRA model initialized: {trainable_params:,} trainable parameters "
            f"out of {total_params:,} total ({100 * trainable_params / total_params:.2f}%)"
        )

    def forward(self, input_ids, attention_mask=None, labels=None):
        """Forward pass through the LoRA-adapted model.
        
        Args:
            input_ids: Tokenized input sequences
            attention_mask: Attention mask for input sequences
            labels: Target labels for causal language modeling
            
        Returns:
            Model outputs containing loss and logits
        """
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def training_step(self, batch, batch_idx):
        """Execute a single training step.
        
        Args:
            batch: Batch of training data from DataLoader
            batch_idx: Index of the current batch
            
        Returns:
            Training loss tensor for backpropagation
        """
        outputs = self(**batch)
        loss = outputs.loss
        
        # Log to MLflow and progress bar
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        
        # Log detailed training loss to file every N steps
        try:
            step_index = int(self.global_step) + 1
            if self.hparams.logging_steps > 0 and step_index % int(self.hparams.logging_steps) == 0:
                logger.info(f"training_loss step={step_index} loss={loss.item():.6f}")
        except Exception:
            # Silently handle any logging errors to avoid interrupting training
            pass
            
        return loss

    def validation_step(self, batch, batch_idx):
        """Execute a single validation step.
        
        Args:
            batch: Batch of validation data from DataLoader
            batch_idx: Index of the current batch
        """
        outputs = self(**batch)
        val_loss = outputs.loss
        
        # Log validation loss (epoch-level aggregation)
        self.log("val_loss", val_loss, prog_bar=True, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        """Configure the optimizer for training.
        
        Uses AdamW optimizer which is recommended for transformer models.
        Only LoRA parameters are trainable, so the optimizer will only
        update those parameters.
        
        Returns:
            Configured AdamW optimizer
        """
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)


class LLMTraining:
    """Main orchestrator for LoRA fine-tuning pipeline with PyTorch Lightning and MLflow.
    
    This class manages the complete training workflow from dataset loading to
    model saving. It integrates PyTorch Lightning for distributed training,
    MLflow for experiment tracking, and PEFT for efficient LoRA fine-tuning.
    
    The training process includes:
    1. Loading processed datasets from disk
    2. Creating train/validation splits if needed
    3. Initializing LoRA-adapted model
    4. Training with Lightning using configured parameters
    5. Saving LoRA adapter and tokenizer artifacts
    6. Logging all metrics and artifacts to MLflow
    
    Attributes:
        cfg: Complete pipeline configuration
        llm_cfg: LLM-specific configuration subset
        dataset_raw_dir: Directory for raw datasets
        dataset_processed_dir: Directory for processed datasets
        models_dir: Directory for saving trained models
        params: Structured training parameters
        save_dir: Directory for current training artifacts
        best_model_dir: Directory containing best model checkpoint
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize training orchestrator with configuration.
        
        Args:
            config: Complete pipeline configuration containing:
                - data_ingestion.artifact_dir: Base artifact directory
                - llm.*: All LLM training parameters
                
        Raises:
            KeyError: If required configuration keys are missing
            OSError: If directories cannot be created
        """
        self.cfg = config
        self.llm_cfg = config["llm"]
        
        # Setup directory structure
        artifact_dir = Path(config["data_ingestion"]["artifact_dir"]).resolve()
        self.dataset_raw_dir = artifact_dir / "hf_datasets"
        self.dataset_processed_dir = artifact_dir / "hf_datasets_processed"
        self.models_dir = artifact_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # Initialize state variables
        self.save_dir: Optional[Path] = None
        self.best_model_dir: Optional[Path] = None

        # Build structured parameter object from configuration
        self.params = LLMConfig(
            model_name=self.llm_cfg.get("model_name", "Qwen/Qwen3-0.6B"),
            max_length=int(self.llm_cfg.get("max_length", 128)),
            batch_size=int(self.llm_cfg["training"].get("batch_size", 2)),
            num_workers=int(self.llm_cfg["training"].get("num_workers", 2)),
            num_train_epochs=int(self.llm_cfg["training"].get("num_train_epochs", 10)),
            learning_rate=float(self.llm_cfg["training"].get("learning_rate", 5e-4)),
            logging_steps=int(self.llm_cfg["training"].get("logging_steps", 100)),
            gradient_clip_val=float(self.llm_cfg["training"].get("gradient_clip_val", 1.0)),
            max_steps=int(self.llm_cfg["training"].get("max_steps", -1)),
            lora_r=int(self.llm_cfg["lora"].get("r", 16)),
            lora_alpha=int(self.llm_cfg["lora"].get("alpha", 32)),
            lora_dropout=float(self.llm_cfg["lora"].get("dropout", 0.05)),
            lora_target_modules=list(self.llm_cfg["lora"].get("target_modules", ["q_proj", "fc1"])),
            save_dirname=self.llm_cfg.get("save_dirname", "qwen3_0_6b"),
        )
        
        logger.info(f"Training orchestrator initialized for model: {self.params.model_name}")

    def load_data(self) -> Tuple[HFDataset, HFDataset]:
        """Load dataset from disk and ensure train/validation splits exist.
        
        Loads the dataset from the processed directory if available, otherwise
        falls back to the raw dataset directory. Automatically creates
        train/validation splits if they don't exist.
        
        Returns:
            Tuple of (train_dataset, validation_dataset) as HF Dataset objects
            
        Raises:
            FileNotFoundError: If neither processed nor raw dataset directories exist
            Exception: If dataset loading fails
        """
        dataset_name = self.llm_cfg.get("dataset_name", "pinecone/reddit-qa")
        dataset_id_safe = dataset_name.replace("/", "__")
        in_dir = self.dataset_processed_dir / dataset_id_safe
        if not in_dir.exists():
            in_dir = self.dataset_raw_dir / dataset_id_safe
        logger.info(f"Loading HF dataset from {in_dir}")
        ds_any = load_from_disk(str(in_dir))
        if isinstance(ds_any, HFDatasetDict):
            # Prefer explicit train/validation splits if present; else create a split
            if "train" in ds_any:
                train_ds = ds_any["train"]
                if "validation" in ds_any:
                    val_ds = ds_any["validation"]
                else:
                    split = train_ds.train_test_split(test_size=0.1, seed=42)
                    train_ds = split["train"]
                    val_ds = split["test"]
            else:
                # Take the first available split as train and create a val split
                first_split_name = list(ds_any.keys())[0]
                base_ds = ds_any[first_split_name]
                split = base_ds.train_test_split(test_size=0.1, seed=42)
                train_ds = split["train"]
                val_ds = split["test"]
        else:
            split = ds_any.train_test_split(test_size=0.1, seed=42)
            train_ds = split["train"]
            val_ds = split["test"]
        return train_ds, val_ds

    def build_model(self) -> CausalLMModule:
        """Construct the Lightning module with LoRA adaptation applied.
        
        Creates a CausalLMModule instance with the configured LoRA parameters
        applied to the base language model. The resulting module contains only
        trainable LoRA parameters while keeping the base model frozen.
        
        Returns:
            CausalLMModule: Lightning module ready for training
            
        Raises:
            Exception: If model initialization fails
        """
        logger.info(
            f"Building LoRA model: {self.params.model_name} with targets {self.params.lora_target_modules}"
        )
        lora_cfg = LoraConfig(
            r=self.params.lora_r,
            lora_alpha=self.params.lora_alpha,
            lora_dropout=self.params.lora_dropout,
            target_modules=self.params.lora_target_modules,
            task_type="CAUSAL_LM",
        )
        module = CausalLMModule(
            model_name=self.params.model_name,
            learning_rate=self.params.learning_rate,
            lora_cfg=lora_cfg,
            logging_steps=self.params.logging_steps,
        )
        return module

    def train(
        self,
        module: CausalLMModule,
        train_ds: HFDataset,
        val_ds: HFDataset,
        mlf_logger: MLFlowLogger,
    ) -> CausalLMModule:
        """Execute model training using PyTorch Lightning.
        
        Sets up data loaders, configures the Lightning trainer for multi-GPU
        training, and executes the training loop with automatic checkpointing
        and progress tracking.
        
        Args:
            module: Lightning module containing the LoRA-adapted model
            train_ds: Training dataset
            val_ds: Validation dataset
            mlf_logger: MLflow logger for experiment tracking
            
        Returns:
            Trained Lightning module
            
        Raises:
            Exception: If training setup or execution fails
        """
        tokenizer = module.tokenizer
        train_dataset = QAHFDataset(train_ds, tokenizer, self.params.max_length)
        val_dataset = QAHFDataset(val_ds, tokenizer, self.params.max_length)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.params.batch_size,
            shuffle=True,
            num_workers=self.params.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.params.batch_size,
            shuffle=False,
            num_workers=self.params.num_workers,
            pin_memory=True,
        )

        # Checkpoint only the LoRA adapter weights by saving the entire model dir
        self.save_dir = self.models_dir / self.params.save_dirname
        self.save_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_callback = ModelCheckpoint(
            dirpath=str(self.save_dir),
            filename="lora-best",
            save_top_k=1,
            monitor="val_loss",
            mode="min",
            save_last=True,
        )

        trainer = pl.Trainer(
            max_epochs=self.params.num_train_epochs,
            max_steps=self.params.max_steps,
            logger=mlf_logger,
            accelerator="gpu" if torch.cuda.is_available() else "auto",
            devices="auto",
            strategy="auto",
            gradient_clip_val=self.params.gradient_clip_val,
            callbacks=[checkpoint_callback],
            log_every_n_steps=self.params.logging_steps,
        )

        trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
        # Best model dir contains the full Lightning checkpoint, but for PEFT we also want adapter weights
        self.best_model_dir = self.save_dir
        return module

    def save(self, module: CausalLMModule) -> None:
        """Save LoRA adapter and tokenizer artifacts.
        
        Persists the trained LoRA adapter weights and associated tokenizer
        to the artifacts directory for later use or deployment.
        
        Args:
            module: Trained Lightning module containing the LoRA adapter
            
        Raises:
            OSError: If file saving operations fail
        """
        assert self.save_dir is not None
        # Save PEFT adapter
        adapter_dir = self.save_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        module.model.save_pretrained(str(adapter_dir))
        # Also save tokenizer
        module.tokenizer.save_pretrained(str(self.save_dir / "tokenizer"))
        logger.info(f"Saved LoRA adapter to {adapter_dir}")

    def run(self) -> None:
        """Execute the complete LoRA fine-tuning pipeline.
        
        This is the main entry point that orchestrates the entire training process:
        1. Initialize MLflow experiment and logging
        2. Load and prepare datasets
        3. Build LoRA-adapted model
        4. Execute training with Lightning
        5. Save model artifacts
        6. Log results to MLflow
        
        All steps include comprehensive error handling and logging for
        production-ready pipeline execution.
        
        Raises:
            Exception: If any stage of the pipeline fails
        """
        try:
            experiment_name = "qwen_lora_lightning"
            mlflow.set_experiment(experiment_name)
            mlf_logger = MLFlowLogger(
                experiment_name=experiment_name,
                tracking_uri=mlflow.get_tracking_uri(),
            )

            with mlflow.start_run(run_id=mlf_logger.run_id):
                logger.info("=== Starting LLM LoRA Training Pipeline (PyTorch Lightning) ===")
                mlflow.set_tag("model_type", self.params.model_name)
                mlflow.log_params({
                    "max_length": self.params.max_length,
                    "batch_size": self.params.batch_size,
                    "num_workers": self.params.num_workers,
                    "num_train_epochs": self.params.num_train_epochs,
                    "learning_rate": self.params.learning_rate,
                    "lora_r": self.params.lora_r,
                    "lora_alpha": self.params.lora_alpha,
                    "lora_dropout": self.params.lora_dropout,
                    "lora_target_modules": ",".join(self.params.lora_target_modules),
                })

                logger.info("Loading HF datasets (question/comment)...")
                train_ds, val_ds = self.load_data()

                logger.info("Building model...")
                module = self.build_model()

                logger.info("Training model...")
                module = self.train(module, train_ds, val_ds, mlf_logger)

                logger.info("Saving model artifacts...")
                self.save(module)
                if self.save_dir:
                    mlflow.log_artifacts(str(self.save_dir), artifact_path="models/qwen_lora")

                logger.info("LLM LoRA training completed successfully!")
        except Exception as e:
            logger.error(f"Error during LLM training: {e}")
            logger.exception("Detailed error:")
            raise
        finally:
            logger.info("=== LLM Training Pipeline Completed ===")


