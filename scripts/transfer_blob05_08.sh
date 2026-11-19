#!/usr/bin/env bash
# =============================================================================
# transfer_blob05_08.sh — Resilient Auto-Reconnecting Transfer for Blobs 05 & 08
# =============================================================================
set -uo pipefail

REMOTE_USER="asrivastava"
REMOTE_HOST="10.206.5.228"
REMOTE_DEST="/raid/asrivastava/nuscenes/"
LOCAL_SRC="${HOME}/Downloads"
SSH_CMD="ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=5 -o ConnectTimeout=10 -o TCPKeepAlive=yes"

echo "================================================================="
echo "  NuScenes Blobs 05 & 08 Sequential Transfer to DGX A100"
echo "================================================================="
echo "  Source      : ${LOCAL_SRC}"
echo "  Target Host : ${REMOTE_USER}@${REMOTE_HOST}"
echo "  Destination : ${REMOTE_DEST}"
echo "================================================================="

transfer_file() {
    local filename="$1"
    local target_size="$2"
    local local_path="${LOCAL_SRC}/${filename}"

    if [ ! -f "${local_path}" ]; then
        echo "[-] Error: ${local_path} does not exist!"
        return 1
    fi

    echo ""
    echo "================================================================="
    echo "  [+] Transferring ${filename} (Target: ${target_size} bytes)..."
    echo "================================================================="

    local attempt=1
    while true; do
        # Check current remote size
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
            echo "[✓] Transfer of ${filename} 100% complete (${remote_size} bytes verified)!"
            break
        fi

        attempt=$((attempt + 1))
        echo "Reconnecting in 3 seconds..."
        sleep 3
    done
}

# 1. Blob 05 (28,191,611,840 bytes ~ 26.25 GB)
transfer_file "v1.0-trainval05_blobs.tgz" 28191611840

# 2. Blob 08 (30,275,496,199 bytes ~ 28.20 GB)
transfer_file "v1.0-trainval08_blobs.tgz" 30275496199

echo ""
echo "================================================================="
echo "  All Blobs (05 & 08) Transferred Successfully to DGX!"
echo "================================================================="
