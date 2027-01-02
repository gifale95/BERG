#!/bin/bash
#SBATCH --mail-user=giffordale95@zedat.fu-berlin.de
#SBATCH --job-name=berg-04_cross_species_functional_comparison-01_rsa-01_generate_insilico_mouse_2pc
#SBATCH --mail-type=end
#SBATCH --mem=5000
#SBATCH --time=02:00:00
#SBATCH --qos=extended

# Create the parameters combinations
declare -a scan_session_all
declare -a images_all
index=0
for s in 'session-4_scan-7' 'session-5_scan-6' 'session-5_scan-7' 'session-6_scan-2' 'session-6_scan-4' 'session-6_scan-6' 'session-6_scan-7' 'session-7_scan-3' 'session-7_scan-5' 'session-8_scan-5' 'session-9_scan-3' 'session-9_scan-4' 'session-9_scan-6' ; do
    for i in 'tvsd' 'things_eeg_2' 'nsd' ; do
        scan_session_all[$index]=$s
        images_all[$index]=$i
        ((index=index+1))
    done
done

# Extract the parameters
echo SLURM_ARRAY_JOB_ID: $SLURM_ARRAY_TASK_ID
scan_session=${scan_session_all[$SLURM_ARRAY_TASK_ID]}
images=${images_all[$SLURM_ARRAY_TASK_ID]}
echo scan_session: $scan_session
echo images: $images

# Activate the Anaconda environment
source /home/giffordale95/anaconda3/etc/profile.d/conda.sh
conda activate berg

# Change to the .py script directory
cd /home/giffordale95/projects/brain-encoding-response-generator/github/BERG/paper_analyses/04_cross_species_functional_comparison/01_rsa

# Run the job
python 01_generate_insilico_mouse_2pc.py --scan_session $scan_session --images $images