# Step 2: storage and access to datasets (4 Drive accounts + Hugging Face)

## 1. Where the raw data lives

Google allows at most 750 GB/day of uploads per account, so the downloads are split by account. Each account stores its
share at `MyDrive/it/fpt/work/data/datasets/<name>/`, keeping the layout of the official source (see step 1).

| Group | Account (Colab VM used for the download) | Datasets | Size |
|---|---|---|---|
| a | A, the work account: has `datasets/{emg2pose_data,…}` and `EgoEMG-dataset` | forceband_emg2force, lo6yu_ego_rgbd_emg, emg1_8ch_mocap (+ EgoEMG-dataset shortcut) | ~0.25 TB |
| b | B | actionsense, emg1_3ch_ego | ~0.55 TB |
| c | C | motorsense | ~0.82 TB |
| d | D | egomyo | ~0.67 TB |

The commands are `scripts/data/download_all.sh <datasets_dir> <a|b|c|d>`. They are resumable: rerun the same command on a
new session. Logs are in `/content/claude_logs/download_<g>.log`.

`motorsense_finetune_frames/` on A is not an official release. It holds the frames that the MotorSense paper's
finetuning uses, packed per recording (`colab/prepare_frames.py` in the MotorSense fork).

## 2. One view of every dataset from any account

Each account shares its `datasets/` folder with the other three. Then:
- **On A**, `datasets/` holds A's own folders plus one shortcut per dataset folder of B, C and D. Each shortcut keeps the
  dataset's name.
- **On B, C and D**, there is one shortcut `MyDrive/it/fpt/work/data/hub` that points to A's `datasets/`.

So any Colab session, on any of the four accounts, sees all datasets under one directory:
`/content/drive/MyDrive/it/fpt/work/data/datasets` on A, or `/content/drive/MyDrive/it/fpt/work/data/hub` on B, C and D.
`configs/paths/colab.yaml` lists both, and the code takes the first one that exists. A shortcut costs no storage. Files
stay in the owner's quota.

## 3. Fast access during experiments

Reading many small files straight from a Drive mount is slow. Training jobs therefore stage what a manifest references
onto the VM's local disk first. The script `scripts/data/stage.py <manifest>…` is planned and not written yet.

- Datasets that are also on the Hugging Face Hub (motorsense, egomyo, lo6yu, forceband) are pulled from the Hub. Hub
  downloads on Colab are much faster than DriveFS. The Drive copy is the long-term backup.
- Datasets only on Drive (actionsense, emg1_*, egoemg) are copied from Drive.

## 4. What goes to Hugging Face (`hoangducanh1865/fpt-data`, private)

- `work/semg_video/manifests/<dataset>/<split>.jsonl`. Paths inside are relative to the dataset root, so the same
  manifest works on every machine.
- Small derived artefacts that we compute once and reuse across baselines, such as EMG feature caches and low-res clip
  caches. Each goes in its own folder with a README that names the script and commit that produced it.
- Experiment logs and results, as for the paper reproductions.

Raw datasets are not re-uploaded to the Hub. Some licences are non-commercial or "other", and the originals are
already public.
