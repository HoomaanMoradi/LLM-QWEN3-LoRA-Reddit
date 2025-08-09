"""Data processing module for LLM LoRA fine-tuning pipeline.

This module handles the preprocessing and filtering of Hugging Face datasets
for LLM fine-tuning tasks. It operates exclusively on native HF dataset formats
(Arrow-based) to maintain optimal performance and compatibility with the
transformers ecosystem.

Key responsibilities:
- Load datasets from artifacts/hf_datasets/ (saved by data ingestion)
- Apply configurable filtering based on tokenized content length
- Remove training examples with insufficient tokens in question/comment fields
- Preserve dataset structure and metadata during processing
- Save processed datasets in native format to artifacts/hf_datasets_processed/

The filtering process uses the same tokenizer that will be used during training
to ensure consistent token counting. This helps eliminate examples that would
be too short to provide meaningful training signal for the language model.

Processing flow:
1. Load raw dataset from disk using datasets.load_from_disk()
2. Initialize tokenizer with trust_remote_code for custom models (e.g., Qwen3)
3. Apply min_tokens filter to question and comment fields
4. Save filtered dataset back to disk in native format
5. Log filtering statistics for monitoring

Directory structure:
- Input: artifacts/hf_datasets/<dataset_name_safe>/
- Output: artifacts/hf_datasets_processed/<dataset_name_safe>/
"""

from pathlib import Path
from typing import Any, Dict

from datasets import load_from_disk, DatasetDict, Dataset
from transformers import AutoTokenizer

from src.logger import get_logger

logger = get_logger(__name__)


class DataProcessing:
    """Processes Hugging Face datasets for LLM fine-tuning with filtering capabilities.
    
    This class handles the preprocessing stage of the LLM training pipeline,
    applying configurable filters to remove low-quality training examples
    while preserving the native dataset format for optimal performance.

    The main filtering mechanism removes examples where either the question
    or comment field contains fewer tokens than the configured minimum threshold.
    This helps ensure training examples contain sufficient context for meaningful
    language model fine-tuning.

    Attributes:
        config: Complete pipeline configuration dictionary
        artifact_dir: Root directory for all pipeline artifacts
        hf_datasets_dir: Directory containing raw datasets from ingestion
        hf_datasets_processed_dir: Output directory for filtered datasets
        llm_cfg: LLM-specific configuration subset containing filtering parameters
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize DataProcessing with configuration and setup directories.
        
        Args:
            config: Complete pipeline configuration containing:
                - data_ingestion.artifact_dir: Base artifact directory
                - llm.min_tokens: Minimum token count threshold for filtering
                - llm.model_name: Model identifier for tokenizer initialization
                
        Raises:
            KeyError: If required configuration keys are missing
            OSError: If output directory cannot be created
        """
        self.config = config
        self.artifact_dir = Path(config["data_ingestion"]["artifact_dir"]).resolve()
        self.hf_datasets_dir = self.artifact_dir / "hf_datasets"
        self.hf_datasets_processed_dir = self.artifact_dir / "hf_datasets_processed"
        self.hf_datasets_processed_dir.mkdir(parents=True, exist_ok=True)
        self.llm_cfg = config.get("llm", {})

    def _min_tokens_filter(self, ds: DatasetDict | Dataset) -> DatasetDict:
        """Apply minimum token count filtering to question and comment fields.
        
        This method filters out training examples where either the question or
        comment field contains fewer tokens than the configured threshold. The
        filtering uses the same tokenizer that will be used during training to
        ensure consistency.

        Args:
            ds: Input dataset (either Dataset or DatasetDict) to filter
            
        Returns:
            DatasetDict: Filtered dataset with examples meeting minimum token requirements
            
        Raises:
            Exception: If tokenizer loading fails for the specified model
            
        Notes:
            - Uses robust tokenizer loading with trust_remote_code for custom models
            - Automatically detects question/comment columns by name matching
            - Preserves all dataset splits and metadata
            - Logs filtering statistics for each split
        """
        min_tokens = int(self.llm_cfg.get("min_tokens", 2))
        model_name = self.llm_cfg.get("model_name", "Qwen/Qwen3-0.6B")
        
        # Robust tokenizer loading for models with custom tokenizers (e.g., Qwen3)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=True, trust_remote_code=True
            )
        except Exception:
            logger.warning(f"Fast tokenizer failed for {model_name}, falling back to slow tokenizer")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, use_fast=False, trust_remote_code=True
            )

        def filter_example(example):
            """Filter function to check if example meets minimum token requirements."""
            # Automatically detect question and comment columns
            question_text = None
            comment_text = None
            for column_name in example.keys():
                column_lower = column_name.lower()
                if question_text is None and column_lower.startswith("question"):
                    question_text = example[column_name]
                if comment_text is None and column_lower.startswith("comment"):
                    comment_text = example[column_name]
            
            # Skip examples without required fields or non-string values
            if not isinstance(question_text, str) or not isinstance(comment_text, str):
                return False
            
            # Tokenize and check length (without special tokens for accurate counting)
            question_tokens = tokenizer.encode(question_text, add_special_tokens=False)
            comment_tokens = tokenizer.encode(comment_text, add_special_tokens=False)
            
            return len(question_tokens) >= min_tokens and len(comment_tokens) >= min_tokens

        logger.info(f"Applying min_tokens filter with threshold: {min_tokens}")
        
        # Ensure we work with a DatasetDict for consistent processing
        if isinstance(ds, Dataset):
            ds = DatasetDict({"train": ds})

        filtered_datasets = DatasetDict()
        for split_name, dataset in ds.items():
            original_count = len(dataset)
            filtered_dataset = dataset.filter(filter_example)
            filtered_count = len(filtered_dataset)
            filtered_datasets[split_name] = filtered_dataset
            
            logger.info(
                f"Split '{split_name}': {original_count} -> {filtered_count} examples "
                f"({original_count - filtered_count} filtered out)"
            )
        
        return filtered_datasets

    def run(self) -> None:
        """Execute the complete data processing pipeline.
        
        This is the main entry point for the processing stage. It orchestrates
        the loading of raw datasets, applies configured filters, and saves the
        processed results for use in training.
        
        Process flow:
        1. Load raw dataset from artifacts/hf_datasets/
        2. Apply minimum token count filtering
        3. Save filtered dataset to artifacts/hf_datasets_processed/
        4. Log processing statistics and completion status
        
        The processing preserves the original dataset structure while removing
        examples that don't meet quality thresholds, ensuring the training
        stage receives clean, consistent data.
        
        Raises:
            FileNotFoundError: If input dataset directory doesn't exist
            Exception: If dataset loading, processing, or saving fails
        """
        logger.info("=" * 60)
        logger.info("STARTING LLM DATA PROCESSING".center(60))
        logger.info("=" * 60)
        
        try:
            dataset_name = self.llm_cfg.get("dataset_name", "pinecone/reddit-qa")
            dataset_id_safe = dataset_name.replace("/", "__")  # Safe filesystem naming
            in_dir = self.hf_datasets_dir / dataset_id_safe
            out_dir = self.hf_datasets_processed_dir / dataset_id_safe

            logger.info(f"Loading raw dataset from: {in_dir}")
            ds = load_from_disk(str(in_dir))
            logger.info(f"Successfully loaded dataset with splits: {list(ds.keys()) if hasattr(ds, 'keys') else 'single dataset'}")

            # Apply quality filtering based on token count
            logger.info("Applying data quality filters...")
            ds = self._min_tokens_filter(ds)

            logger.info(f"Saving processed dataset to: {out_dir}")
            ds.save_to_disk(str(out_dir))
            logger.info("Processed dataset saved successfully")

            logger.info("\n" + "=" * 60)
            logger.info("LLM DATA PROCESSING COMPLETED SUCCESSFULLY".center(60))
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error("\n" + "!" * 60)
            logger.error("LLM DATA PROCESSING FAILED".center(60))
            logger.error("!" * 60)
            logger.exception(f"Error during data processing: {str(e)}")
            raise


