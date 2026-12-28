#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=berg-04_cross_species_functional_comparison-rsa-02_create_rdms__eeg_DELETE_2
#SBATCH --mail-type=end
#SBATCH --mem=2000
#SBATCH --time=20:00:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a human_eeg_subject_all
declare -a images_all
index=0
for s in '1' '2' '3' '4' '5' '6' '7' '8' '9' '10' ; do
    for i in 'tvsd' 'things_eeg_2' 'nsd' ; do
        human_eeg_subject_all[$index]=$s
        images_all[$index]=$i
        ((index=index+1))
    done
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
human_eeg_subject=${human_eeg_subject_all[$SLURM_ARRAY_TASK_ID]}
images=${images_all[$SLURM_ARRAY_TASK_ID]}
echo human_eeg_subject: $human_eeg_subject
echo images: $images

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/paper_analyses/04_cross_species_functional_comparison/rsa

# Run the job
python 02_create_rdms.py --neural_data_type 'human_eeg' --encoding_model 'eeg-things_eeg_2-dinov2l' --human_eeg_subject $human_eeg_subject --images $images