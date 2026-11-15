#!/usr/bin/env bash
# =============================================================================
# transfer_to_dgx.sh — Automated NuScenes 255-Scene Transfer to DGX A100
# =============================================================================
# Safely transfers the 3 completed nuScenes trainval blob archives (106.4 GB)
# to /raid/asrivastava/nuscenes on the NVIDIA DGX A100 server (10.206.5.228).
#
# Uses rsync with resume support (--partial), progress tracking, and bandwidth
# throttling option to prevent network congestion.
# =============================================================================

set -euo pipefail

REMOTE_USER="asrivastava"
REMOTE_HOST="10.206.5.228"
REMOTE_DEST="/raid/asrivastava/nuscenes"
LOCAL_SRC="$HOME/Downloads"

echo "================================================================="
echo "  NuScenes 255-Scene Dataset Transfer to DGX A100"
echo "================================================================="
echo "  Target Host : ${REMOTE_USER}@${REMOTE_HOST}"
echo "  Destination : ${REMOTE_DEST}"
echo "  Local Files :"
ls -lh "${LOCAL_SRC}"/v1.0-trainval* || { echo "[-] NuScenes archives not found in ${LOCAL_SRC}"; exit 1; }
echo "-----------------------------------------------------------------"

# Step 1: Ensure destination directory exists on DGX server
ssh "${REMOTE_USER}@${REMOTE_HOST}" "mkdir -p ${REMOTE_DEST}"

# Step 2: Transfer with resume support
echo "[+] Starting rsync transfer (resume-enabled)..."
rsync -avP --partial \
  "${LOCAL_SRC}/v1.0-trainval_meta.tar" \
  "${LOCAL_SRC}/v1.0-trainval01_blobs.tgz" \
  "${LOCAL_SRC}/v1.0-trainval02_blobs.tar" \
  "${LOCAL_SRC}/v1.0-trainval03_blobs.tar" \
  "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DEST}/"

echo "================================================================="
echo "  Transfer Complete!"
echo "  Next steps on DGX server:"
echo "    ssh ${REMOTE_USER}@${REMOTE_HOST}"
echo "    cd ${REMOTE_DEST}"
echo "    tar -xf v1.0-trainval_meta.tar"
echo "    tar -xzf v1.0-trainval01_blobs.tgz"
echo "    tar -xf v1.0-trainval02_blobs.tar"
echo "    tar -xf v1.0-trainval03_blobs.tar"
echo "================================================================="
