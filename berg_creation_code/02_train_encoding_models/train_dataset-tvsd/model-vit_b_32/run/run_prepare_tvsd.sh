#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=train_tvsd
#SBATCH --mail-type=end
#SBATCH --mem=10000
#SBATCH --time=20:00:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a monkey_all
declare -a train_split_all
index=0

for m in 'monkeyN' 'monkeyF' ; do
    for s in 'all_training_splits' 'single_training_split_1' 'single_training_split_2' 'single_training_split_3' 'single_training_split_4' ; do
        monkey_all[$index]=$m
        train_split_all[$index]=$s
        ((index=index+1))
    done
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
monkey=${monkey_all[$SLURM_ARRAY_TASK_ID]}
train_split=${train_split_all[$SLURM_ARRAY_TASK_ID]}
echo monkey: $monkey
echo train_split: $train_split

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/berg_creation_code/02_train_encoding_models/train_dataset-tvsd/model-vit_b_32

# Run the job
python train_encoding.py --monkey $monkey --train_split $train_split --berg_dir '/scratch/giffordale95/projects/brain-encoding-response-generator' --things_dir '/scratch/ccn_datasets/things_database/images'