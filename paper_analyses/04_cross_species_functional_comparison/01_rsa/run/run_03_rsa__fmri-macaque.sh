#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=berg-04_cross_species_functional_comparison-01_rsa-03_rsa__fmri-macaque
#SBATCH --mail-type=end
#SBATCH --mem=5000
#SBATCH --time=00:20:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a animal_time_all
declare -a images_all
index=0
for t in 'resolved' 'averaged' ; do
    for i in 'tvsd' 'things_eeg_2' 'nsd' ; do
        animal_time_all[$index]=$t
        images_all[$index]=$i
        ((index=index+1))
    done
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
animal_time=${animal_time_all[$SLURM_ARRAY_TASK_ID]}
images=${images_all[$SLURM_ARRAY_TASK_ID]}
echo animal_time: $animal_time
echo images: $images

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/paper_analyses/04_cross_species_functional_comparison/01_rsa

# Run the job
python 03_rsa.py \
    --human_neural_data_type 'human_fmri' \
    --human_encoding_model 'fmri-nsd_fsaverage-huze' \
    --animal_neural_data_type 'macaque_utah_array' \
    --animal_encoding_model 'utah_array-tvsd-vit_b_32' \
    --animal_time $animal_time \
    --images $images