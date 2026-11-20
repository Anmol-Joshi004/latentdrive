#!/usr/bin/env bash
# =============================================================================
# post_transfer_blob10.sh — Extract Blob 10, Verify 850 Scenes, Launch Full Pipeline
# =============================================================================
set -euo pipefail

REMOTE_HOST="asrivastava@10.206.5.228"
REMOTE_NUSC="/raid/asrivastava/nuscenes"
WORK_DIR="/raid/asrivastava/latentdrive"
BLOB10_SIZE=41727447974

echo "================================================================="
echo "  [Post-Transfer] Starting at: $(date)"
echo "================================================================="

# Step 1: Verify Blob 10 size on DGX
echo "--> Step 1: Verifying Blob 10 size on DGX..."
REMOTE_10_SZ=$(ssh "${REMOTE_HOST}" "stat -c%s ${REMOTE_NUSC}/v1.0-trainval10_blobs.tgz")
if [ "${REMOTE_10_SZ}" -ne "${BLOB10_SIZE}" ]; then
    echo "  [!] ERROR: Blob 10 size mismatch: ${REMOTE_10_SZ} != ${BLOB10_SIZE}"
    exit 1
fi
echo "  [+] Blob 10 verified: ${REMOTE_10_SZ} bytes!"

# Step 2: Extract Blob 10 on DGX
echo "--> Step 2: Extracting Blob 10 on DGX..."
ssh "${REMOTE_HOST}" "cd ${REMOTE_NUSC} && tar -xzf v1.0-trainval10_blobs.tgz > extract_blob10.log 2>&1 && rm -f v1.0-trainval10_blobs.tgz"
echo "  [+] Blob 10 extraction finished and archive removed!"

# Step 3: Verify 100% scenes in NuScenes (850 scenes)
echo "--> Step 3: Verifying 100% scenes available in NuScenes..."
ssh "${REMOTE_HOST}" "PYTHONNOUSERSITE=1 ${WORK_DIR}/.venv/bin/python -u -c \"
from nuscenes import NuScenes
import os
nusc = NuScenes(version='v1.0-trainval', dataroot='${REMOTE_NUSC}', verbose=False)
complete = []
for s in nusc.scene:
    kf = nusc.get('sample', s['first_sample_token'])
    cam_front = nusc.get('sample_data', kf['data']['CAM_FRONT'])
    if os.path.exists(os.path.join('${REMOTE_NUSC}', cam_front['filename'])):
        complete.append(s['name'])
print(f'Total Complete Scenes Available: {len(complete)} / {len(nusc.scene)} ({len(complete)/len(nusc.scene)*100:.1f}%)')
assert len(complete) == 850, f'Expected 850 scenes, but found {len(complete)}'
\""

# Step 4: Launch full 850-scene training and evaluation pipeline
echo "--> Step 4: Launching Full 850 Pipeline on DGX GPU 7..."
ssh "${REMOTE_HOST}" "cd ${WORK_DIR} && nohup bash run_full850_pipeline.sh > slurm_logs/nohup_full850.log 2>&1 &"

echo "================================================================="
echo "  [+] Full 850 Pipeline successfully launched in background on DGX!"
echo "  Follow logs with: ssh asrivastava@10.206.5.228 'tail -f ${WORK_DIR}/slurm_logs/pipeline_full850.log'"
echo "================================================================="
