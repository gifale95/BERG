#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=plot_tvsd
#SBATCH --mail-type=end
#SBATCH --mem=1000
#SBATCH --time=00:10:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a train_split_all
index=0

for s in 'all_training_splits' 'single_training_split_1' 'single_training_split_2' 'single_training_split_3' 'single_training_split_4' ; do
    train_split_all[$index]=$s
    ((index=index+1))
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
train_split=${train_split_all[$SLURM_ARRAY_TASK_ID]}
echo train_split: $train_split

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/berg_creation_code/03_test_encoding_models/train_dataset-tvsd

# Run the job
python 02_plot.py --train_split $train_split --plot_noise_ceiling 'True' --berg_dir '/scratch/giffordale95/projects/brain-encoding-response-generator'