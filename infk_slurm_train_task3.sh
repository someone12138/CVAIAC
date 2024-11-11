#!/bin/bash
#SBATCH -A dl                  
#SBATCH -G 1
#SBATCH -t 01:20:00


# Go to the current folder
SCRIPTDIR=$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}')
SCRIPTDIR=$(realpath "$SCRIPTDIR")
cd $(dirname "$SCRIPTDIR")

# Setup environment (adapt if necessary)
source /srv/beegfs-benderdata/scratch/${USER}/data/conda/etc/profile.d/conda.sh
conda activate py39

# Add environ var
export DATA=/home/lishuh/cvaiac/data/miniscapes.tar
export TMPDIR=/home/lishuh/cvaiac/data
export SAVEDIR=/home/lishuh/cvaiac/data/ex1_submission


# setup weights and biases
export WANDB_API_KEY=$(cat "wandb.key")
export WANDB_DIR=${TMPDIR}
export WANDB_CACHE_DIR=${TMPDIR}
export WANDB_CONFIG_DIR=${TMPDIR}

# Extract dataset (do not change this)
echo "Extract miniscapes" 
mkdir -p ${TMPDIR}
mkdir -p ${SAVEDIR}
if [ ! -d "${TMPDIR}/miniscapes" ]; then
  echo "Extract miniscapes"
  tar -xf ${DATA} -C ${TMPDIR}
else
  echo "miniscapes dataset already extracted"
fi

# BEGIN YOUR CHANGES HERE
export TEAM_ID=17

# Run training
echo "Start training"

# You can specify the hyperparameters and the experiment name here.
python -m source.scripts.train \
  --log_dir ${SAVEDIR} \
  --dataset_root ${TMPDIR}/miniscapes \
  --name sbatch_multi \
  --model_name deeplabv3p_multitask \
  --optimizer adam \
  --tasks depth semseg \
  --optimizer_lr 0.0001 \
  --batch_size 16 \
  --num_epochs 1 \
  --workers $(nproc) \
  --workers_validation $(nproc) \
  --batch_size_validation 16 \
  --optimizer_float_16 no \
  --pretrained True \
  --loss_weight_depth 0.25 \
  --loss_weight_semseg 0.75 \
  --model_encoder_name resnet101
  # ... you can pass further arguments as specified in utils/config.py
  # DO NOT FORGET ADDING BACKSLASHES for additional flags (except the last one)

# END YOUR CHANGES HERE

