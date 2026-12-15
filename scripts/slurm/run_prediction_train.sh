#!/bin/bash
#SBATCH -p nrdlc2_gpu-h200
#SBATCH --mem 96000
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mail-user=user@example.com
#SBATCH --mail-type=ALL
#SBATCH --job-name=smart_7m
#SBATCH --output=logs/smart_7m_%j.out
#SBATCH --error=logs/smart_7m_%j.err

source $HOME/pufferdrive/.venv/bin/activate
cd $HOME/pufferdrive

CONFIG=${CONFIG:-pufferlib/config/prediction/smart_1m_slurm.ini}

# Train
# python -m pufferlib.prediction.puffer_prediction pretrain \
#     --config "$CONFIG" "$@"

# Resume training from checkpoint (uncomment to use)
python -m pufferlib.prediction.puffer_prediction pretrain \
    --config "$CONFIG" \
    --resume ${EXP_DIR:-./experiments}/prediction/checkpoints_1m/epoch_052.pt \
    --wandb-run-id <RUN_ID>
    "$@"
