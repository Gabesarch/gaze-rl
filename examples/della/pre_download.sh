#!/bin/bash

# Pre-download script for Hugging Face models and data for offline usage
# This script downloads all necessary assets before running the main training script offline

set -e  # Exit on error
set -x  # Print commands

# Set up cache directories (same as in your training script)
export HF_HOME="/scratch/gpfs/ZHUANGL/gs1693/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_HUB_CACHE="$HF_HOME/hub"

# Create directories if they don't exist
mkdir -p "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HF_HUB_CACHE"
mkdir -p "$HF_HOME/data/geo3k"

# Ensure we're in online mode for downloading
unset HF_HUB_OFFLINE
unset TRANSFORMERS_OFFLINE
unset HF_DATASETS_OFFLINE
export HF_HUB_DISABLE_TELEMETRY=1

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate reason-vlm

echo "=========================================="
echo "Starting pre-download of HF assets..."
echo "Cache directory: $HF_HOME"
echo "=========================================="

# Function to download and cache a model
download_model() {
    local model_id=$1
    echo "----------------------------------------"
    echo "Downloading model: $model_id"
    echo "----------------------------------------"
    
    python3 << EOF
import os
os.environ['HF_HOME'] = '$HF_HOME'
os.environ['TRANSFORMERS_CACHE'] = '$TRANSFORMERS_CACHE'
os.environ['HF_HUB_CACHE'] = '$HF_HUB_CACHE'

from transformers import AutoModelForVision2Seq, AutoProcessor, AutoTokenizer
import torch

model_id = "$model_id"
print(f"Downloading model: {model_id}")

try:
    # Download the processor (includes tokenizer and image processor)
    print("Downloading processor...")
    processor = AutoProcessor.from_pretrained(
        model_id,
        cache_dir="$TRANSFORMERS_CACHE",
        trust_remote_code=True
    )
    print("Processor downloaded successfully")
    
    # Download the tokenizer separately (if different from processor)
    print("Downloading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir="$TRANSFORMERS_CACHE",
            trust_remote_code=True
        )
        print("Tokenizer downloaded successfully")
    except Exception as e:
        print(f"Note: Separate tokenizer download not needed or failed: {e}")
    
    # Download the model
    print("Downloading model weights...")
    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        cache_dir="$TRANSFORMERS_CACHE",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,  # Use bfloat16 to reduce memory
        low_cpu_mem_usage=True
    )
    print("Model downloaded successfully")
    
    # Clean up to free memory
    del model
    del processor
    torch.cuda.empty_cache()
    
except Exception as e:
    print(f"Error downloading {model_id}: {e}")
    # Try alternative download method using huggingface_hub
    print("Trying alternative download method...")
    from huggingface_hub import snapshot_download
    
    try:
        snapshot_download(
            repo_id=model_id,
            cache_dir="$HF_HUB_CACHE",
            ignore_patterns=["*.gguf", "*.ggml"],  # Skip quantized versions
            resume_download=True
        )
        print(f"Successfully downloaded {model_id} using snapshot_download")
    except Exception as e2:
        print(f"Alternative download also failed: {e2}")
        raise

print(f"Successfully cached: {model_id}")
EOF
}

# Function to download data files
download_data_files() {
    echo "----------------------------------------"
    echo "Downloading data files..."
    echo "----------------------------------------"
    
    # Check if the parquet files already exist
    if [[ -f "$HF_HOME/data/geo3k/train.parquet" ]] && [[ -f "$HF_HOME/data/geo3k/test.parquet" ]]; then
        echo "Data files already exist in $HF_HOME/data/geo3k/"
        echo "Skipping download. Delete files if you want to re-download."
    else
        echo "Data files not found. Please ensure train.parquet and test.parquet are in:"
        echo "$HF_HOME/data/geo3k/"
        echo ""
        echo "If these are custom files, please copy them manually."
        echo "If they're from a HuggingFace dataset, add the download code here."
        
        # Example code for downloading from HuggingFace datasets (uncomment and modify as needed):
        # python3 << EOF
        # from datasets import load_dataset
        # import os
        # 
        # # Modify this to match your actual dataset
        # dataset = load_dataset("your-dataset-name", cache_dir="$HF_DATASETS_CACHE")
        # 
        # # Save as parquet files
        # dataset['train'].to_parquet("$HF_HOME/data/geo3k/train.parquet")
        # dataset['test'].to_parquet("$HF_HOME/data/geo3k/test.parquet")
        # print("Data files saved successfully")
        # EOF
    fi
}

# Function to verify downloads
verify_downloads() {
    echo "=========================================="
    echo "Verifying downloads..."
    echo "=========================================="
    
    python3 << EOF
import os
import sys
from pathlib import Path

os.environ['HF_HOME'] = '$HF_HOME'
os.environ['TRANSFORMERS_CACHE'] = '$TRANSFORMERS_CACHE'
os.environ['HF_HUB_CACHE'] = '$HF_HUB_CACHE'

# Set offline mode to test if models can be loaded
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

success = True

# Check model
model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
print(f"Verifying model: {model_id}")
try:
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(
        model_id,
        cache_dir="$TRANSFORMERS_CACHE",
        local_files_only=True,
        trust_remote_code=True
    )
    print(f"✓ Model {model_id} is cached and ready for offline use")
except Exception as e:
    print(f"✗ Model {model_id} verification failed: {e}")
    success = False

# Check data files
data_files = [
    "$HF_HOME/data/geo3k/train.parquet",
    "$HF_HOME/data/geo3k/test.parquet"
]

for file_path in data_files:
    if Path(file_path).exists():
        size_mb = Path(file_path).stat().st_size / (1024 * 1024)
        print(f"✓ Data file exists: {file_path} ({size_mb:.2f} MB)")
    else:
        print(f"✗ Data file missing: {file_path}")
        success = False

if success:
    print("\n✓ All assets verified successfully! Ready for offline training.")
    sys.exit(0)
else:
    print("\n✗ Some assets are missing or couldn't be verified.")
    sys.exit(1)
EOF
}

# Main execution
echo "=========================================="
echo "Pre-downloading all required assets..."
echo "=========================================="

# Download the main model (Qwen2.5-VL-7B-Instruct)
download_model "Qwen/Qwen2.5-VL-7B-Instruct"

# Download data files
download_data_files

# Additional models that might be needed (uncomment if required)
# download_model "openai/clip-vit-base-patch32"  # If using CLIP
# download_model "facebook/opt-125m"  # If using OPT as baseline

# Download any additional dependencies for verl
echo "----------------------------------------"
echo "Checking verl dependencies..."
echo "----------------------------------------"
python3 -c "import verl; print('verl version:', verl.__version__ if hasattr(verl, '__version__') else 'installed')" || echo "verl not found, please install it"

# Verify all downloads
verify_downloads

echo "=========================================="
echo "Pre-download complete!"
echo "=========================================="
echo ""
echo "To run your training script offline, uncomment the offline environment variables:"
echo "export HF_HUB_OFFLINE=1"
echo "export TRANSFORMERS_OFFLINE=1"
echo "export HF_DATASETS_OFFLINE=1"
echo ""
echo "Cache location: $HF_HOME"
echo "=========================================="