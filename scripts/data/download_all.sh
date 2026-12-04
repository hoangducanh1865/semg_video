#!/bin/bash
# Download step-2 datasets one after another (one throttled stream per Google account = within 750 GB/day).
# Usage: bash scripts/data/download_all.sh <datasets_dir> <group>
#   group a: forceband_emg2force, lo6yu_ego_rgbd_emg, motorsense  (Drive of the account that holds work/data)
#   group b: actionsense, egomyo                                     (Drive of the other account)
set -u
OUT=$1; G=$2; HERE=$(cd "$(dirname "$0")" && pwd); DL="python3 $HERE/download.py"
run() { local name=$1; shift; until $DL "$@" --out "$OUT/$name"; do echo "[$name] restart in 5 min"; sleep 300; done; }
if [ "$G" = a ]; then
  run forceband_emg2force hf:boootaooo/forceband-emg2force
  run lo6yu_ego_rgbd_emg hf:Lo6yu/egocentric_dataset
  run motorsense hf:edessa/motorsense
else
  run actionsense urls:$HERE/sources/actionsense_wearable_urls.txt --strip_prefix https://data.csail.mit.edu/ActionNet/ \
      --exclude '*worldGaze*'
  run egomyo hf:long2333/EgoMyo
fi
echo ALL DONE
