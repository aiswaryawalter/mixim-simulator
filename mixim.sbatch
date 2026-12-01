#!/bin/bash
#SBATCH --job-name=entropy-combined
#SBATCH --output=Logs/mixim-%j.out
#SBATCH --error=Logs/mixim-%j.err
#SBATCH --partition=epyc-256
#SBATCH --cpus-per-task=16
#SBATCH --time=1-00:00:00
#SBATCH --mem=0
# Whole node. Job 23663543 (epyc-768, 2026-09-10) shared node602 with a job
# running ~145 threads on 32 cores and got 21 min of CPU in 8 h -- 20 of 120
# runs before the time limit. The workload is single-threaded and I/O-bound
# (prints every message at every hop), so a noisy neighbour is fatal; on a
# 16-core epyc-256 node the cost of exclusivity is small.
#
# --cpus-per-task is the worker count: run-corrupt.py reads SLURM_CPUS_PER_TASK
# and runs that many main.py subprocesses at once, each ~4-5 GB. --mem=0 takes
# the whole node's memory, which --exclusive already reserves.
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
# Which code produced these results: every main.py subprocess reads the working
# tree, so commit before submitting and do not edit the repo while this runs.
echo "Git: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD), $(git status --porcelain --untracked-files=no | wc -l) uncommitted tracked file(s)"

module load python/3.12 || { echo "ERROR: Python 3.12 failed to load"; exit 1; }
echo "Python loaded successfully"
# The module puts ~/.local/lib/python3.12/site-packages at the front of
# PYTHONPATH, ahead of the stdlib. A Python-2-only `logging` package there broke
# `venv` (job 25596923), and PYTHONPATH also overrides the venv's own packages.
# Nothing here needs it, so clear it, and keep user site-packages out entirely.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

mkdir -p Logs

echo "Creating Python virtual environment..."
# --clear is required: a venv left over from an older python module points at an
# interpreter path that no longer exists, and plain `venv` cannot replace the
# dangling bin/python3.12 symlink (fails with Errno 2).
# VENV selects the venv dir. Every job --clears it, so two jobs running at the
# same time MUST use different ones, or the second wipes the first's Python:
#   sbatch --export=ALL,VENV=venv_quick,... mixim.sbatch
VENV="${VENV:-venv_mixim}"
python3.12 -m venv --clear "$VENV" || { echo "ERROR: venv creation failed"; exit 1; }

echo "Activating virtual environment..."
source "$VENV/bin/activate" || { echo "ERROR: venv activation failed"; exit 1; }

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
# No tee: per-hop prints are gated behind printing=False now, and each run's
# own stdout goes to runs/<prefix>/stdout.log.
# Driver is selectable at submit time:
#   sbatch --export=ALL,DRIVER=run-corrupt.py mixim.sbatch
python3.12 "${DRIVER:-run-sweep.py}"

EXIT_CODE=$?
echo "=== JOB COMPLETED with exit code: $EXIT_CODE ===" 
echo "End time: $(date)"
echo "Final memory usage: $(free -h)"

exit $EXIT_CODE
