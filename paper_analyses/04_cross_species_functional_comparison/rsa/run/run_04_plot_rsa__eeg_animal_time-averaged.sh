#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=berg-04_cross_species_functional_comparison-rsa-04_plot_rsa__eeg_animal_time-averaged
#SBATCH --mail-type=end
#SBATCH --mem=1000
#SBATCH --time=00:20:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a images_all
index=0
for i in 'tvsd' 'things_eeg_2' 'nsd' ; do
    images_all[$index]=$i
    ((index=index+1))
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
images=${images_all[$SLURM_ARRAY_TASK_ID]}
echo images: $images

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/paper_analyses/04_cross_species_functional_comparison/rsa

# Run the job
python 04_plot_rsa.py \
    --human_neural_data_type 'human_eeg' \
    --human_encoding_model 'eeg-things_eeg_2-dinov2l' \
    --macaque_encoding_model 'utah_array-tvsd-vit_b_32' \
    --mouse_encoding_model 'calcium_2p-wang_2025-3DCNN' \
    --animal_time 'averaged' \
    --images $images