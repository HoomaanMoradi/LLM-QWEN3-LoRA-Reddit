"""Main entry point for the LLM LoRA fine-tuning pipeline.

This script orchestrates the complete end-to-end pipeline for fine-tuning
Large Language Models using LoRA (Low-Rank Adaptation) with PyTorch Lightning
and MLflow experiment tracking.

Pipeline stages:
1. Data Ingestion: Downloads and caches Hugging Face model and dataset assets
2. Data Processing: Applies quality filters to prepare clean training data
3. Model Training: Fine-tunes the LLM using LoRA with distributed training

The pipeline is designed for production use with comprehensive error handling,
logging, and experiment tracking. All stages preserve data in native Hugging Face
formats for optimal performance and compatibility.

Key features:
- Zero-configuration execution with sensible defaults
- Automatic multi-GPU training when available
- MLflow integration for experiment tracking
- Configurable via YAML without code changes
- Robust error handling and recovery

Usage:
    # Run complete pipeline with default configuration
    python -m pipeline.run
    
    # Monitor training progress
    mlflow ui  # Open http://localhost:5000

Configuration:
    Edit config/config.yaml to customize:
    - Model selection (any HF Causal LM)
    - Dataset selection (any HF dataset with question/comment structure)
    - LoRA parameters (rank, alpha, target modules)
    - Training parameters (epochs, batch size, learning rate)
    - Hardware settings (GPU count, memory optimization)

Output artifacts:
    - artifacts/hf_models/: Cached model repositories
    - artifacts/hf_datasets/: Raw and processed datasets
    - artifacts/models/: Trained LoRA adapters and tokenizers
    - mlruns/: MLflow experiment tracking data
    - logs/: Detailed execution logs
"""

import os
import sys
import argparse

# Add the project root directory to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)

from src.config_reader import read_config
from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src.training_lightning import LLMTraining

def parse_arguments():
    """Parse command-line arguments for the LLM LoRA fine-tuning pipeline.
    
    Currently supports minimal command-line interface as the pipeline is
    primarily configured via YAML files. Future versions may add CLI options
    for common parameter overrides.
    
    Returns:
        argparse.Namespace: Parsed command-line arguments (currently empty)
              
    Example:
        # Run with default configuration
        python -m pipeline.run
        
        # All customization is done via config/config.yaml
    """
    parser = argparse.ArgumentParser(
        description="LLM LoRA fine-tuning pipeline using PyTorch Lightning and MLflow",
        epilog="Configure the pipeline by editing config/config.yaml"
    )
    return parser.parse_args()

if __name__ == "__main__":
    """Main execution block for the LLM LoRA fine-tuning pipeline.
    
    Orchestrates the complete pipeline execution with proper error handling
    and status reporting. Each stage is executed sequentially with dependencies
    on the previous stage's outputs.
    """
    # Parse command-line arguments (minimal for now)
    args = parse_arguments()

    # Load configuration from YAML file
    config_path = "config/config.yaml"
    print(f"Loading configuration from: {config_path}")
    config = read_config(config_path)

    try:
        # Stage 1: Data Ingestion
        # Downloads HF model repository and dataset, saves in native format
        print("\n" + "="*60)
        print("STAGE 1: DATA INGESTION")
        print("="*60)
        print("Downloading Hugging Face model and dataset assets...")
        data_ingestion = DataIngestion(config)
        data_ingestion.run()

        # Stage 2: Data Processing  
        # Applies quality filters and prepares data for training
        print("\n" + "="*60)
        print("STAGE 2: DATA PROCESSING")
        print("="*60)
        print("Applying quality filters and preparing training data...")
        data_processing = DataProcessing(config)
        data_processing.run()

        # Stage 3: Model Training
        # Fine-tunes LLM using LoRA with PyTorch Lightning
        print("\n" + "="*60)
        print("STAGE 3: MODEL TRAINING")
        print("="*60)
        print("Starting LoRA fine-tuning with PyTorch Lightning...")
        llm_training = LLMTraining(config)
        llm_training.run()

        # Pipeline completion
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Artifacts saved to: artifacts/")
        print("View training metrics: mlflow ui")
        print("Check logs: logs/")

    except Exception as e:
        print("\n" + "!"*60)
        print("PIPELINE EXECUTION FAILED")
        print("!"*60)
        print(f"Error: {str(e)}")
        print("Check logs for detailed error information.")
        raise