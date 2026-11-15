#!/usr/bin/env bash
# =============================================================================
# transfer_to_dgx.sh — Resilient NuScenes 255-Scene Transfer to DGX A100
# =============================================================================
# Safely transfers nuScenes trainval blob archives to /raid/asrivastava/nuscenes
# with automatic reconnect, resume (--append), and SSH keepalives.
# =============================================================================

set -uo pipefail

REMOTE_USER="asrivastava"
REMOTE_HOST="10.206.5.228"
REMOTE_DEST="/raid/asrivastava/nuscenes"
LOCAL_SRC="${HOME}/Downloads"
SSH_CMD="ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=10 -o TCPKeepAlive=yes"

echo "================================================================="
echo "  NuScenes 255-Scene Dataset Transfer to DGX A100"
echo "================================================================="
echo "  Target Host : ${REMOTE_USER}@${REMOTE_HOST}"
echo "  Destination : ${REMOTE_DEST}"
echo "-----------------------------------------------------------------"

transfer_file() {
    local filename="$1"
    local local_path="${LOCAL_SRC}/${filename}"
    if [ ! -f "${local_path}" ]; then
        echo "[-] File ${local_path} does not exist, skipping."
        return 0
    fi

    echo "[+] Transferring ${filename}..."
    local attempts=0
    until rsync -avP --append -e "${SSH_CMD}" "${local_path}" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DEST}/"; do
        attempts=$((attempts + 1))
        echo "[!] Transfer disconnected for ${filename}. Reconnecting in 5s (Attempt ${attempts})..."
        sleep 5
    done
    echo "[✓] Successfully completed transfer of ${filename}!"
}

# Transfer blob files in sequence
transfer_file "v1.0-trainval01_blobs.tgz"
transfer_file "v1.0-trainval02_blobs.tar"
transfer_file "v1.0-trainval03_blobs.tar"

echo "================================================================="
echo "  All Transfers Complete!"
echo "================================================================="
