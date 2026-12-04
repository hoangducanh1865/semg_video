#!/bin/bash
# Download the step-2 datasets, one dataset after another per Google account.
# Each account may upload at most 750 GB/day to Drive (~8.3 MiB/s), so one throttled stream per account is the ceiling;
# --workers 8 keeps that stream full on folders of many small files.
# Order: sources not mirrored elsewhere first, then the big HF-hosted ones (always re-downloadable from the Hub).
# Usage: bash scripts/data/download_all.sh <datasets_dir> <group>
#   group a (Drive that holds work/data): forceband_emg2force, lo6yu_ego_rgbd_emg, emg1_8ch_mocap, motorsense   ~1.15 TB
#   group b (the other account's Drive):  actionsense, emg1_3ch_ego, egomyo                                      ~1.2 TB
set -u
OUT=$1; G=$2; HERE=$(cd "$(dirname "$0")" && pwd); SRC=$HERE/sources
DL="python3 $HERE/download.py --workers 8 --mib_s 8"
run() { local name=$1; shift; until $DL "$@" --out "$OUT/$name"; do echo "[$name] restart in 5 min"; sleep 300; done; }
R2_3CH=https://pub-b29550bc5a1c44e08e91624ebf1cb243.r2.dev/v1.0.1   # EMG-1, encord-team/EMG-1 USAGE.md
R2_8CH=https://pub-91c561c2860c47e9b776fa8dff99271e.r2.dev/v1.0.1
if [ "$G" = a ]; then
  run forceband_emg2force hf:boootaooo/forceband-emg2force
  run lo6yu_ego_rgbd_emg hf:Lo6yu/egocentric_dataset
  run emg1_8ch_mocap "csv:$SRC/emg1_8ch_mocap_files.csv@$R2_8CH"
  run motorsense hf:edessa/motorsense
else
  run actionsense urls:$SRC/actionsense_wearable_urls.txt --strip_prefix https://data.csail.mit.edu/ActionNet/ \
      --exclude '*worldGaze*'
  run emg1_3ch_ego "csv:$SRC/emg1_3ch_ego_files.csv@$R2_3CH"
  run egomyo hf:long2333/EgoMyo
fi
echo ALL DONE
