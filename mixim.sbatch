#!/bin/bash
#SBATCH --job-name=corrupt
#SBATCH --output=Logs/mixim-%j.out
#SBATCH --error=Logs/mixim-%j.err
#SBATCH --partition=epyc-256
#SBATCH --cpus-per-task=2
#SBATCH --time=5-00:00:00
#SBATCH --mem=100G
# Whole node. Job 23663543 (epyc-768, 2026-09-10) shared node602 with a job
# running ~145 threads on 32 cores and got 21 min of CPU in 8 h -- 20 of 120
# runs before the time limit. The workload is single-threaded and I/O-bound
# (prints every message at every hop), so a noisy neighbour is fatal; on a
# 16-core epyc-256 node the cost of exclusivity is small.
#SBATCH --exclusive

# Force output to flush immediately
export PYTHONUNBUFFERED=1

# Exit on any error and log it. pipefail so a crash in the payload below is not
# masked by tee's exit status.
set -e
set -o pipefail

# Add system monitoring
echo "=== STARTING SBATCH SCRIPT ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Memory allocated: $SLURM_MEM_PER_NODE MB"
echo "Start time: $(date)"
echo "Available memory: $(free -h)"

module load python/3.12 || { echo "ERROR: Python 3.12 failed to load"; exit 1; }
echo "Python loaded successfully"

mkdir -p Logs

echo "Creating Python virtual environment..."
# --clear is required: a venv left over from an older python module points at an
# interpreter path that no longer exists, and plain `venv` cannot replace the
# dangling bin/python3.12 symlink (fails with Errno 2).
python3.12 -m venv --clear venv_mixim || { echo "ERROR: venv creation failed"; exit 1; }

echo "Activating virtual environment..."
source venv_mixim/bin/activate || { echo "ERROR: venv activation failed"; exit 1; }

echo "Python version: $(python3.12 --version)"
echo "Python path: $(which python3.12)"

which python
python --version

echo "Installing required packages..."
pip install --upgrade pip
pip install -r requirements.txt
# export PYTHONPATH=$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH

echo "Starting job at $(date)"
echo "Available memory: $(free -h)"

echo "=== TESTING IMPORTS ==="
python3.12 -c "from main import main; print('Import successful')" || {
    echo "ERROR: Failed to import main"
    exit 1
}

echo "=== STARTING JOB ==="
python3.12 run-corrupt.py 2>&1 | tee Logs/mixim-detailed-${SLURM_JOB_ID}.log

EXIT_CODE=$?
echo "=== JOB COMPLETED with exit code: $EXIT_CODE ===" 
echo "End time: $(date)"
echo "Final memory usage: $(free -h)"

exit $EXIT_CODE
