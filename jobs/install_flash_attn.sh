#!/bin/bash
#SBATCH --account=PAS1575
#SBATCH --time=03:00:00
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --job-name=install_flash_attn

# Unload any Intel compilers first
module unload intel-oneapi-compilers || true
module unload intel || true

# Load CUDA and GCC
module load cuda/11.8
module load gcc/11.2.0  # Use gcc 11 which is supported by CUDA 11.8

# Set environment variables to force using gcc
export CC=gcc
export CXX=g++

# Activate virtual environment
source /fs/ess/PAS1575/chartgen_venv/bin/activate

# Install build dependencies first
pip install --upgrade pip setuptools wheel
pip install ninja  # Add ninja build system for better CUDA compilation

# Install Flash Attention 2 with specific CUDA architecture for H100
export TORCH_CUDA_ARCH_LIST="9.0"  # Only target H100 (sm_90) to reduce compilation memory
export FLASH_ATTENTION_FORCE_BUILD=1    # Force building from source
export MAX_JOBS=2  # Limit parallel compilation jobs to reduce memory usage
pip install flash-attn --no-build-isolation