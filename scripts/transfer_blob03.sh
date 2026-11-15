#!/usr/bin/env bash
# =============================================================================
# transfer_blob03.sh — Resilient Auto-Reconnecting Transfer for Blob 03
# =============================================================================
set -uo pipefail

LOCAL_FILE="${HOME}/Downloads/v1.0-trainval03_blobs.tar"
REMOTE="asrivastava@10.206.5.228:/raid/asrivastava/nuscenes/"
TARGET_SIZE=40526643200

echo "Starting resilient transfer of Blob 03..."
attempt=1

while true; do
    echo "=== Transfer Attempt ${attempt} at $(date) ==="
    rsync -avP --append --timeout=20 \
        -e "ssh -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o ConnectTimeout=10 -o TCPKeepAlive=yes" \
        "${LOCAL_FILE}" "${REMOTE}" || true
    
    # Check remote size
    REMOTE_SIZE=$(ssh -o ConnectTimeout=10 asrivastava@10.206.5.228 "stat -c %s /raid/asrivastava/nuscenes/v1.0-trainval03_blobs.tar 2>/dev/null || ls -l /raid/asrivastava/nuscenes/v1.0-trainval03_blobs.tar | awk '{print \$5}'")
    echo "Remote size: ${REMOTE_SIZE} / ${TARGET_SIZE}"
    
    if [ "${REMOTE_SIZE}" -ge "${TARGET_SIZE}" ] 2>/dev/null; then
        echo "[✓] Transfer 100% complete!"
        break
    fi
    
    attempt=$((attempt + 1))
    echo "Reconnecting in 2 seconds..."
    sleep 2
done
