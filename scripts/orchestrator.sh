#!/usr/bin/env bash
# =============================================================================
# orchestrator.sh — Automated Pipeline Chaining (Blob 09 -> Extract -> Blob 10 -> Extract -> 850 Run)
# =============================================================================
set -euo pipefail

REMOTE_HOST="asrivastava@10.206.5.228"
REMOTE_NUSC="/raid/asrivastava/nuscenes"
BLOB09_LOCAL="/Users/anmoljoshi/Downloads/v1.0-trainval09_blobs.tgz"
BLOB10_LOCAL="/Users/anmoljoshi/Downloads/v1.0-trainval10_blobs.tgz"
BLOB09_SIZE=33517622306
BLOB10_SIZE=41727447974

echo "================================================================="
echo "  [Orchestrator] Starting at: $(date)"
echo "================================================================="

# Wait for Blob 09 to finish transferring if still active
echo "--> Step 1: Verifying Blob 09 transfer status..."
while true; do
    REMOTE_SZ=$(ssh -o TCPKeepAlive=yes -o ServerAliveInterval=15 "${REMOTE_HOST}" "stat -c%s ${REMOTE_NUSC}/v1.0-trainval09_blobs.tgz 2>/dev/null || echo 0")
    if [ "${REMOTE_SZ}" -eq "${BLOB09_SIZE}" ]; then
        echo "  [+] Blob 09 transfer complete: ${REMOTE_SZ} bytes verified!"
        break
    else
        echo "  [*] Blob 09 in progress: ${REMOTE_SZ} / ${BLOB09_SIZE} bytes ($(( REMOTE_SZ * 100 / BLOB09_SIZE ))%). Sleeping 15s..."
        sleep 15
    fi
done

# Step 2: Trigger extraction of Blob 09 in background on DGX
echo "--> Step 2: Triggering background extraction of Blob 09 on DGX..."
ssh "${REMOTE_HOST}" "cd ${REMOTE_NUSC} && nohup tar -xzf v1.0-trainval09_blobs.tgz > extract_blob09.log 2>&1 && rm -f v1.0-trainval09_blobs.tgz &"
echo "  [+] Blob 09 extraction started in background on DGX."

# Step 3: Stream Blob 10 to DGX
echo "--> Step 3: Streaming Blob 10 to DGX (${BLOB10_SIZE} bytes)..."
rsync -avP --partial --inplace -e "ssh -o TCPKeepAlive=yes -o ServerAliveInterval=15" "${BLOB10_LOCAL}" "${REMOTE_HOST}:${REMOTE_NUSC}/"

# Step 4: Verify Blob 10 size
echo "--> Step 4: Verifying Blob 10 size on DGX..."
REMOTE_10_SZ=$(ssh "${REMOTE_HOST}" "stat -c%s ${REMOTE_NUSC}/v1.0-trainval10_blobs.tgz")
if [ "${REMOTE_10_SZ}" -ne "${BLOB10_SIZE}" ]; then
    echo "  [!] ERROR: Blob 10 size mismatch: ${REMOTE_10_SZ} != ${BLOB10_SIZE}"
    exit 1
fi
echo "  [+] Blob 10 transfer verified: ${REMOTE_10_SZ} bytes!"

# Step 5: Wait for Blob 09 extraction to complete if still running
echo "--> Step 5: Checking Blob 09 extraction status on DGX..."
while true; do
    if ssh "${REMOTE_HOST}" "pgrep -f 'tar.*v1.0-trainval09_blobs.tgz' >/dev/null 2>&1"; then
        echo "  [*] Blob 09 tar extraction still running on DGX. Waiting 15s..."
        sleep 15
    else
        echo "  [+] Blob 09 extraction completed!"
        break
    fi
done

# Step 6: Extract Blob 10 on DGX
echo "--> Step 6: Extracting Blob 10 on DGX..."
ssh "${REMOTE_HOST}" "cd ${REMOTE_NUSC} && tar -xzf v1.0-trainval10_blobs.tgz > extract_blob10.log 2>&1 && rm -f v1.0-trainval10_blobs.tgz"
echo "  [+] Blob 10 extraction completed and archive removed!"

# Step 7: Verify 100% scenes in NuScenes (850 scenes)
echo "--> Step 7: Verifying all 850 scenes complete on DGX..."
ssh "${REMOTE_HOST}" "PYTHONNOUSERSITE=1 /raid/asrivastava/latentdrive/.venv/bin/python -u -c \"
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

# Step 8: Launch full 850-scene training and evaluation pipeline
echo "--> Step 8: Launching Full 850 Pipeline on DGX GPU 7..."
ssh "${REMOTE_HOST}" "cd /raid/asrivastava/latentdrive && nohup bash run_full850_pipeline.sh > slurm_logs/nohup_full850.log 2>&1 &"
echo "================================================================="
echo "  [+] Full 850 Pipeline successfully launched in background on DGX!"
echo "  Follow logs with: ssh asrivastava@10.206.5.228 'tail -f /raid/asrivastava/latentdrive/slurm_logs/pipeline_full850.log'"
echo "================================================================="
