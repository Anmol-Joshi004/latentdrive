#!/usr/bin/env bash
# =============================================================================
# extract_blob05_08.sh — Extract Blobs 05 and 08 on DGX
# =============================================================================
set -uo pipefail

NUSCENES_DIR="/raid/asrivastava/nuscenes"
cd "${NUSCENES_DIR}"

if [ -f "v1.0-trainval05_blobs.tgz" ]; then
    echo "[$(date)] Extracting Blob 05..."
    tar -xzf v1.0-trainval05_blobs.tgz
    echo "[$(date)] Blob 05 extraction complete!"
    # Optional: remove tgz to save 28GB disk space
    # rm v1.0-trainval05_blobs.tgz
else
    echo "[-] Warning: v1.0-trainval05_blobs.tgz not found in ${NUSCENES_DIR}"
fi

if [ -f "v1.0-trainval08_blobs.tgz" ]; then
    echo "[$(date)] Extracting Blob 08..."
    tar -xzf v1.0-trainval08_blobs.tgz
    echo "[$(date)] Blob 08 extraction complete!"
    # Optional: remove tgz to save 30GB disk space
    # rm v1.0-trainval08_blobs.tgz
else
    echo "[-] Warning: v1.0-trainval08_blobs.tgz not found in ${NUSCENES_DIR}"
fi

echo "================================================================="
echo "  Blobs 05 and 08 extracted! Checking scene count..."
echo "================================================================="
source /raid/asrivastava/latentdrive/.venv/bin/activate
python -c "
from nuscenes import NuScenes
import os
nusc = NuScenes(version='v1.0-trainval', dataroot='${NUSCENES_DIR}', verbose=False)
available = [s for s in nusc.scene if os.path.exists(os.path.join('${NUSCENES_DIR}', nusc.get('sample_data', nusc.get('sample', s['first_sample_token'])['data']['CAM_FRONT'])['filename']))]
print(f'Total available scenes now: {len(available)} / {len(nusc.scene)}')
"
