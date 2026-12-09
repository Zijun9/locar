#!/bin/bash
# CS239: hold 2x A100 on public; work runs inside via `srun --jobid=<id> --overlap --pty bash`
# Based on /scratch/$USER/gpu_interactive.sh
#SBATCH --job-name=cs239_a100x2
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/$USER/cs239/logs/a100x2_%j.log

echo "Node: $(hostname)"; nvidia-smi
sleep infinity
