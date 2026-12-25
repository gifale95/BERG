#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=prepare_tvsd
#SBATCH --mail-type=end
#SBATCH --mem=75000
#SBATCH --time=01:00:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a monkey_all
index=0

for m in 'monkeyN' 'monkeyF' ; do
    monkey_all[$index]=$m
    ((index=index+1))
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
monkey=${monkey_all[$SLURM_ARRAY_TASK_ID]}
echo monkey: $monkey

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/berg_creation_code/01_prepare_data/train_dataset-tvsd

# Run the job
python prepare_tvsd.py --monkey $monkey --berg_dir '/scratch/giffordale95/projects/brain-encoding-response-generator' --tvsd_dir '/home/giffordale95/TVSD'