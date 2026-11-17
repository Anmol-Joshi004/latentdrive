#!/usr/bin/env bash
# =============================================================================
# transfer_blob06.sh — Resilient Auto-Reconnecting Transfer for Blob 06
# =============================================================================
set -uo pipefail

REMOTE_USER="asrivastava"
REMOTE_HOST="10.206.5.228"
REMOTE_DEST="/raid/asrivastava/nuscenes/"
LOCAL_SRC="${HOME}/Downloads"
FILENAME="v1.0-trainval06_blobs.tar"
LOCAL_PATH="${LOCAL_SRC}/${FILENAME}"
TARGET_SIZE=38877255680
SSH_CMD="ssh -o ServerAliveInterval=10 -o ServerAliveCountMax=5 -o ConnectTimeout=10 -o TCPKeepAlive=yes"

echo "================================================================="
echo "  NuScenes Blob 06 Transfer to DGX A100 (10.206.5.228)"
echo "================================================================="
echo "  Local File  : ${LOCAL_PATH} (${TARGET_SIZE} bytes)"
echo "  Destination : ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DEST}"
echo "================================================================="

if [ ! -f "${LOCAL_PATH}" ]; then
    echo "[-] Error: ${LOCAL_PATH} does not exist!"
    exit 1
fi

attempt=1
while true; do
    echo "--- Transfer Attempt ${attempt} at $(date) ---"
    rsync -avP --append \
        -e "${SSH_CMD}" \
        "${LOCAL_PATH}" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DEST}" || true

    # Check remote size
    REMOTE_SIZE=$(${SSH_CMD} "${REMOTE_USER}@${REMOTE_HOST}" "stat -c %s ${REMOTE_DEST}${FILENAME} 2>/dev/null || ls -l ${REMOTE_DEST}${FILENAME} | awk '{print \$5}'" 2>/dev/null || echo "0")
    echo "Remote size: ${REMOTE_SIZE} / ${TARGET_SIZE}"

    if [ "${REMOTE_SIZE}" -ge "${TARGET_SIZE}" ] 2>/dev/null; then
        echo "[✓] Transfer of ${FILENAME} 100% complete (${REMOTE_SIZE} bytes verified)!"
        break
    fi

    attempt=$((attempt + 1))
    echo "Reconnecting in 3 seconds..."
    sleep 3
done

echo "================================================================="
echo "  Blob 06 Transfer Finished Successfully!"
echo "================================================================="
