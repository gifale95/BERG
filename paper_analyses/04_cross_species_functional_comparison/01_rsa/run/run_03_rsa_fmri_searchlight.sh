#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=berg-04_cross_species_functional_comparison-01_rsa-03_rsa_fmri_searchlight
#SBATCH --mail-type=end
#SBATCH --mem=3000
#SBATCH --time=03:00:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a fmri_subject_all
declare -a hemisphere_all
declare -a images_all
index=0
for s in `seq 1 8` ; do
    for h in 'lh' 'rh' ; do
        for i in 'tvsd' 'things_eeg_2' 'nsd' ; do
            fmri_subject_all[$index]=$s
            hemisphere_all[$index]=$h
            images_all[$index]=$i
            ((index=index+1))
        done
    done
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
fmri_subject=${fmri_subject_all[$SLURM_ARRAY_TASK_ID]}
hemisphere=${hemisphere_all[$SLURM_ARRAY_TASK_ID]}
images=${images_all[$SLURM_ARRAY_TASK_ID]}
echo fmri_subject: $fmri_subject
echo hemisphere: $hemisphere
echo images: $images

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/paper_analyses/04_cross_species_functional_comparison/01_rsa

# Run the job
python 03_rsa_fmri_searchlight.py --fmri_subject $fmri_subject --hemisphere $hemisphere --images $images