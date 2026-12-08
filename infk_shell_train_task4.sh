#!/bin/bash

# Go to the current folder
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
cd $SCRIPT_DIR

# Setup environment (adapt if necessary)
source /home/lishuh/miniconda3/etc/profile.d/conda.sh
conda activate py39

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
  --name Default \
  --model_name adaptive_depth \
  --optimizer adam \
  --tasks depth \
  --optimizer_lr 0.0001 \
  --batch_size 16 \
  --num_epochs 1 \
  --workers $(nproc) \
  --workers_validation $(nproc) \
  --batch_size_validation 16 \
  --optimizer_float_16 no \
  --pretrained True \
  --loss_weight_semseg 0.5 \
  --loss_weight_depth 0.5 \
  # --model_encoder_name resnet101
  # ... you can pass further arguments as specified in utils/config.py
  # DO NOT FORGET ADDING BACKSLASHES for additional flags (except the last one)

# END YOUR CHANGES HERE

