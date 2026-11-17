#!/usr/bin/env bash
# =============================================================================
# transfer_all_new_blobs.sh — Resilient Sequential Transfer for Blobs 06, 05, 07
# =============================================================================
set -uo pipefail

REMOTE_USER="asrivastava"
REMOTE_HOST="10.206.5.228"
REMOTE_DEST="/raid/asrivastava/nuscenes/"
LOCAL_SRC="${HOME}/Downloads"
SSH_CMD="ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=5 -o ConnectTimeout=10 -o TCPKeepAlive=yes"

echo "================================================================="
echo "  NuScenes Blobs 06, 05, 07 Batch Transfer to DGX A100"
echo "================================================================="
echo "  Target Host : ${REMOTE_USER}@${REMOTE_HOST}"
echo "  Destination : ${REMOTE_DEST}"
echo "================================================================="

transfer_archive() {
    local filename="$1"
    local target_size="$2"
    local local_path="${LOCAL_SRC}/${filename}"

    if [ ! -f "${local_path}" ]; then
        echo "[-] Error: ${local_path} not found, skipping."
        return 1
    fi

    echo ""
    echo "================================================================="
    echo "  [+] Processing ${filename} (Target: ${target_size} bytes)..."
    echo "================================================================="

    local attempt=1
    while true; do
        # Check current remote size before rsync
        local remote_size
        remote_size=$(${SSH_CMD} "${REMOTE_USER}@${REMOTE_HOST}" "stat -c %s ${REMOTE_DEST}${filename} 2>/dev/null || echo 0" 2>/dev/null || echo 0)
        
        if [ "${remote_size}" -ge "${target_size}" ] 2>/dev/null; then
            echo "[✓] ${filename} is already 100% complete (${remote_size} bytes verified)!"
            break
        fi

        echo "--- ${filename} Attempt ${attempt} (Current: ${remote_size}/${target_size}) at $(date) ---"
        rsync -avP --append \
            -e "${SSH_CMD}" \
            "${local_path}" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DEST}" || true

        # Re-check remote size
        remote_size=$(${SSH_CMD} "${REMOTE_USER}@${REMOTE_HOST}" "stat -c %s ${REMOTE_DEST}${filename} 2>/dev/null || echo 0" 2>/dev/null || echo 0)
        echo "Remote size: ${remote_size} / ${target_size}"

        if [ "${remote_size}" -ge "${target_size}" ] 2>/dev/null; then
            echo "[✓] ${filename} transfer 100% complete (${remote_size} bytes verified)!"
            break
        fi

        attempt=$((attempt + 1))
        echo "Reconnecting in 3 seconds..."
        sleep 3
    done
}

# 1. Blob 06 (38.88 GB)
transfer_archive "v1.0-trainval06_blobs.tar" 38877255680

# 2. Blob 05 (24.67 GB)
transfer_archive "v1.0-trainval05_blobs.tgz" 24670412530

# 3. Blob 07 (40.38 GB)
transfer_archive "v1.0-trainval07_blobs.tar" 40380815360

echo ""
echo "================================================================="
echo "  All Blobs (06, 05, 07) Transferred Successfully to DGX!"
echo "================================================================="
