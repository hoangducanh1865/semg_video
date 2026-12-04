# Bước 1 — Khảo sát dữ liệu EMG + video egocentric và thiết kế kho dữ liệu

Đề tài: sEMG-conditioned Plausible Action Video Generation.
Ngày: 04/12/2026. Trạng thái: **chờ nghiệm thu** (chưa tải dữ liệu, chưa dùng GPU).

Bước này trả lời hai câu hỏi:
1. Có những bộ dữ liệu nào ghép **sEMG cổ tay/cẳng tay** với **video góc nhìn thứ nhất (egocentric)**, bộ nào tải được?
2. Lưu và truy cập chúng thế nào: thư mục, manifest, nhóm dataset.

---

## 1. Các bộ dữ liệu EMG + video egocentric

Tra cứu ngày 04/12/2026, kiểm tra trực tiếp trên Hugging Face (API) và README của repo chính thức.

### 1.1 Tải được ngay

| # | Bộ | Nguồn chính thức | Dung lượng | Licence | EMG | Video egocentric | Nhãn thêm |
|---|---|---|---|---|---|---|---|
| 1 | **MotorSense** (NeurIPS 2026) | HF `edessa/motorsense` + repo `MotorSense` | ≈ 0.9 TB (frames ≈ 840 GB) | `other` (xem điều khoản dataset card) | 2 tay × 8 kênh + IMU, 500 Hz | Aria Gen 1/2 hoặc điện thoại đội đầu; 70.4 h, 370 recording, JPEG trong `frames.tar` | 5,209 đoạn verb/noun (85 rec, kiểu EPIC-KITCHENS), 4,700 đoạn contact (57 rec), hand box |
| 2 | **EgoMyo** (arXiv 2611.34224) | HF `long2333/EgoMyo` + repo `SunGL001/EgoMyo` | 671 GiB (cả video ngoài + feature) | MIT | 18 kênh cổ tay, raw ADC (`emg/emg_raw.h5`) | `ego/ego.mp4` + timestamp; 50 người, 33,989 trial | pose MANO, contact, **lực** (pressure, lực 7 vùng, lực trên mesh) |
| 3 | **ForceBand** (arXiv 2606.26093) | HF `boootaooo/forceband-emg2force` | 7.7 GB | Apache-2.0 | sEMG + IMU, 1 kHz | 6.37 h có video, 40 rec; **chỉ các rec 12/2025 có `cam_ego`**, còn lại là `camera` 848×480 (cần xác minh có phải góc ego không) | lực đầu ngón (per-finger) |
| 4 | **Egocentric RGB-D + EMG/IMU Daily Activity** | HF `Lo6yu/egocentric_dataset` (bản FiftyOne: `Voxel51/Egocentric-EMG-Force`) | 26 GiB | CC-BY-NC 4.0 | EMG/IMU 2 cổ tay | RGB-D đội đầu, 8 việc nhà | hand keypoint, mask vật, contact, lực từng ngón, **122 đoạn có mô tả tiếng Anh** |

### 1.2 Có nhưng cần bạn quyết định / cần tài khoản

| # | Bộ | Vướng ở đâu |
|---|---|---|
| 5 | **EgoEMG** (arXiv 2605.05712) | Chỉ có trên Baidu Netdisk (mã `eg8m`), cần tài khoản Baidu. Trên HF chỉ có 1 episode mẫu (`IInfact/EgoEMG-snippet`). |
| 6 | **EMG-1** (Encord, 10/2026) | 307 h ngoài thực tế (EMG 3 kênh × 2 cổ tay, video đầu + cổ tay) + 10.4 h lab (8 kênh, mocap). Phải đăng ký tài khoản Encord và chấp nhận điều khoản; mình chưa thấy licence. |
| 7 | **ActionSense** (NeurIPS 2022 D&B) | Myo 8 kênh × 2 cẳng tay; video ego từ kính eye-tracking. Li & Torralba (ICCV 2025) dùng bộ này. Video ≈ 1 TB/người. Mình chưa xác nhận được trang tải còn hoạt động. |

### 1.3 Loại ra (không có video egocentric)

emg2pose (EMG + mocap, không video), NinaPro DB5/DB8, EPN-612, UCI-EMG (không video), Gaddy silent speech (EMG mặt + audio), Muscles in Action (video góc thứ ba). Các bộ này vẫn dùng được để **tiền huấn luyện bộ mã hoá EMG**, nhưng không vào kho EMG + video.

---

## 2. Các repo chính thức đang lưu dữ liệu thế nào

Mình xem cách từng repo chính thức tổ chức dữ liệu, để kho của mình theo chuẩn có sẵn thay vì tự đặt ra:

| Repo | Cách lưu | Đơn vị mẫu |
|---|---|---|
| emg2pose | `metadata.csv` + 1 file HDF5 mỗi (session, tay) | cửa sổ cắt lúc load |
| MotorSense | `recordings/<rec>/{frames/, left.csv, right.csv, camera_poses.csv, hand_bboxes.csv}`, `annotations/`, `metadata/recordings.csv` | đoạn action / contact theo CSV; cửa sổ lúc load |
| EgoMyo | mỗi trial một thư mục `{ego/, emg/, pose/, force/, contact/, trial_info.json}`; split trong `splits_*_final.json`; có bước `prepare` raw → dạng train | trial |
| ForceBand | `segments/<id>/{timeseries.hdf5, rgb_<cam>.mp4, rgb_<cam>_timestamps.npy, meta.json}` | segment |
| Lo6yu | `packages/<task>/...` + `dataset_manifest.json` (danh sách package + modalities) | package / đoạn có mô tả |
| VideoX-Fun (CogVideoX-Fun, Wan2.2-Fun — backbone MotorSense và HOIWorld dùng) | 1 file JSON metadata: mỗi mục `{file_path, text, type}`, path tương đối với thư mục gốc | 1 clip video |
| `internal_ast` của bạn | dữ liệu gốc để nguyên; manifest JSONL, 1 dòng = 1 mẫu; thí nghiệm liệt kê nhiều manifest trong `train_ds.filepaths`; đường dẫn gốc từng máy ở `configs/paths/<server>.yaml` | 1 utterance |

Điểm chung: **không repo nào chuyển dữ liệu gốc sang format khác để lưu**. Loader đọc đúng layout gốc, cắt cửa sổ lúc load. Manifest/metadata chỉ là chỉ mục.

---

## 3. Thiết kế đề xuất

### 3.1 Thư mục

```
work/data/datasets/                     # mỗi bộ một thư mục, GIỮ NGUYÊN layout gốc của script tải chính thức
    motorsense/                         # = layout của scripts/download_motorsense.py
    egomyo/                             # = layout của EgoMyo scripts/download_dataset.py
    forceband_emg2force/                # = layout của `hf download boootaooo/forceband-emg2force`
    lo6yu_ego_rgbd_emg/                 # = layout HF
    ...
work/data/manifests/                    # chỉ mục, nhỏ, đồng bộ HF fpt-data/work/manifests
    <dataset>/<split>.jsonl             # 1 dòng = 1 đoạn (segment) theo đơn vị gốc của bộ đó
    <dataset>/README.md                 # cách tạo, số dòng, số giờ, cột nào có
work/code/semg_video/
    configs/paths/{laptop,colab_drive,colab_local,kaggle}.yaml   # datasets_dir, manifests_dir từng máy
    configs/data/<group>.yaml           # nhóm dataset = danh sách manifest (+ trọng số), như train_ds.filepaths
    semg_video/data/manifest.py         # đọc manifest, nối path với datasets_dir
    semg_video/data/readers/<dataset>.py  # mỗi bộ 1 reader: đoạn manifest → (frames, EMG, text, nhãn)
    scripts/build_manifest_<dataset>.py
```

**Khác `internal_ast` ở một điểm, có chủ ý:** manifest của `internal_ast` ghi đường dẫn tuyệt đối vì chỉ chạy trên 1 server. Ở đây dữ liệu nằm ở laptop, Drive (`/content/drive/...`), đĩa local Colab và Kaggle. Vì vậy manifest ghi **đường dẫn tương đối với `datasets_dir`**, và `configs/paths/<máy>.yaml` cho biết gốc ở đâu. Đây đúng là cách VideoX-Fun làm (path tương đối với thư mục gốc).

### 3.2 Một dòng manifest (schema chung cho mọi bộ)

```json
{"id": "motorsense/S_144/act_0012",
 "dataset": "motorsense", "recording": "S_144", "subject": "S_144", "split": "train",
 "start_s": 41.20, "end_s": 44.73, "duration": 3.53,
 "video_filepath": "motorsense/recordings/S_144/frames", "video_format": "jpg_dir",
 "video_fps": "<từ metadata/recordings.csv>", "video_size": "<[W, H] từ metadata/recordings.csv>", "video_view": "ego", "video_timestamps": "motorsense/recordings/S_144/camera_poses.csv",
 "emg_filepaths": {"left": "motorsense/recordings/S_144/left.csv", "right": "motorsense/recordings/S_144/right.csv"},
 "emg_format": "motorsense_csv", "emg_rate_hz": 500, "emg_channels": 8,
 "text": "cut onion",
 "labels": {"verb": "cut", "noun": "onion", "contact": null, "force": null, "pose": null},
 "license": "motorsense"}
```

- Tên cột theo kiểu `internal_ast` (`*_filepath`, `duration`, `text`), nên đọc quen.
- `video_format`: `jpg_dir` | `mp4` | `tar`. Reader biết cách lấy khung `start_s…end_s` theo `video_timestamps` (đồng hồ chung với EMG), **không** theo fps danh nghĩa (ForceBand ghi rõ fps 30 trong mp4 chỉ là danh nghĩa).
- `labels` chỉ ghi đường dẫn / giá trị nhãn có sẵn, `null` nếu bộ đó không có. Nhờ vậy lọc được, ví dụ "đoạn có nhãn lực".
- Đơn vị dòng = đơn vị gốc của bộ đó: đoạn action/contact (MotorSense), trial (EgoMyo), segment (ForceBand), đoạn có mô tả (Lo6yu). Phần recording không có nhãn → các đoạn dài cố định không chồng lấn. **Cửa sổ clip để sinh video (vd. 49 khung) cắt lúc load**, như emg2pose/MotorSense, không cắt sẵn ra file.
- `split`: dùng split chính thức nếu có (MotorSense actions, EgoMyo `splits_cross_subject_final`, ForceBand `data/splits`). Bộ nào không có split thì sẽ chia theo người/package ở bước sau, và mình hỏi bạn trước.

### 3.3 Nhóm dataset

Không chép manifest thành file mới. Một nhóm là danh sách manifest:

```yaml
# configs/data/ego_emg_force.yaml — các đoạn có nhãn lực
manifests:
  - {path: egomyo/train.jsonl}
  - {path: forceband_emg2force/train.jsonl}
  - {path: lo6yu_ego_rgbd_emg/train.jsonl}
filter: {labels.force: not_null}
```

"Format đồng nhất" ở mức **manifest** (cùng cột). Còn tín hiệu khác nhau thật: 500 Hz × 8 kênh, 1 kHz, 18 kênh ADC… Reader từng bộ trả về cùng kiểu tensor; lấy mẫu lại tần số và chuẩn hoá kênh sẽ quyết định ở bước mô hình, không phải ở bước lưu.

Khi cần train backbone video kiểu VideoX-Fun, sẽ có một script xuất manifest sang JSON `{file_path, text, type}` của họ, chứ không tạo một kho riêng.

### 3.4 Lưu ở đâu

| Bộ | Đề xuất |
|---|---|
| ForceBand (7.7 GB), Lo6yu (26 GiB) | Tải đủ về Drive `work/data/datasets/` |
| MotorSense (0.9 TB), EgoMyo (671 GiB) | **Không chép cả bộ lên Drive.** Metadata, annotation, EMG CSV/H5 (nhỏ) lên Drive; frames/video tải từ HF theo recording về đĩa local của từng session khi cần (như `fetch_local.py` đang làm cho MotorSense, vài phút/recording). |
| Manifest | Drive + HF `fpt-data/work/manifests/` (nhỏ, 2 nick đều đọc được) |

Lý do: HF đã là nơi lưu chính thức, tải nhanh từ Colab/Kaggle; chép 1.6 TB lên Drive tốn dung lượng và thời gian mà không nhanh hơn.

---

## 4. Các bước tiếp theo (dự kiến, mỗi bước chờ nghiệm thu)

1. **(bước này)** Khảo sát + thiết kế kho dữ liệu.
2. Tải các bộ được duyệt + viết reader + dựng manifest; kiểm tra đồng bộ EMG–video trên vài đoạn (vẽ EMG chồng lên khung hình), thống kê số giờ/đoạn mỗi bộ.
3. Chọn backbone sinh video và chạy thử baseline (không EMG) trên dữ liệu này; đo bộ nhớ trên T4.
4. Trở đi: đưa EMG vào, ablation (text / pose / EMG / pose + EMG / EMG xáo trộn), đo plausibility — sẽ đề xuất chi tiết khi tới.

**GPU:** bước 1–2 không cần GPU (tải và dựng manifest chạy trên session CPU). Bước 3 mới cần; lúc đó mình sẽ nói cần bao nhiêu session. Lưu ý trước: các backbone 5B (CogVideoX-5B, Wan2.2-5B) gần như không fine-tune được trên 1 T4 16 GB, nên bước 3 có thể phải dùng bản nhỏ hơn (CogVideoX-2B, LTX-Video) hoặc tính toán nhiều GPU.

---

## 5. Cần bạn quyết định để sang bước 2

1. Nhận những bộ nào? Đề xuất của mình: **MotorSense, EgoMyo, ForceBand, Lo6yu** (4 bộ tải được). EgoEMG chờ Baidu; EMG-1 nếu bạn đăng ký Encord; ActionSense để sau.
2. Có đồng ý cách lưu ở 3.4 (bộ lớn tải theo recording từ HF, không chép cả lên Drive) không? Drive nick hoangxuanvinh.680 còn trống bao nhiêu?
3. Có đồng ý manifest ghi đường dẫn tương đối + `configs/paths/<máy>.yaml` (khác `internal_ast` ở chỗ này) không?
4. Tên thư mục code `work/code/semg_video` được không?

## 6. Nghiệm thu (04/12/2026)

1. Nhận **tất cả** các bộ, kể cả bộ cần tài khoản: việc nào bắt buộc bạn thao tác thì mình đưa link + hướng dẫn.
   ActionSense tải trực tiếp được qua HTTP (`data.csail.mit.edu/ActionNet`, CC BY-NC-SA 4.0): HDF5 cảm biến đeo
   36.4 GiB + video ego không overlay 202 GiB (bỏ bản có overlay ánh mắt 111.7 GiB).
2. Lưu **đủ cả bộ lên Drive** (mỗi nick 5 TB), không tải theo recording. Giới hạn của Google: 750 GB tải lên/ngày/nick
   → tổng ≈ 1.85 TB cần ≥ 3 ngày nếu chỉ 1 nick.
3. Manifest ghi đường dẫn tương đối + `configs/paths/<máy>.yaml`: đồng ý.
4. Code của đề tài là **một git repo** (thư mục này), code xử lý dữ liệu nằm trong repo, không tách thư mục riêng.

## Nguồn

- HF API (license, dung lượng, danh sách file): `edessa/motorsense`, `long2333/EgoMyo`, `boootaooo/forceband-emg2force`, `Lo6yu/egocentric_dataset`, `Voxel51/Egocentric-EMG-Force`, `IInfact/EgoEMG-snippet`.
- README repo: [MotorSense dataset card](https://huggingface.co/datasets/edessa/motorsense), [EgoMyo](https://github.com/SunGL001/EgoMyo), [ForceBand dataset card](https://huggingface.co/datasets/boootaooo/forceband-emg2force), [EgoEMG](https://github.com/zhenqis123/EgoEMG).
- [EMG-1 (Encord)](https://encord.com/data-labs/introducing-emg-1/), [ActionSense dataset info](https://action-net.csail.mit.edu/dataset_info.html), [ActionSense NeurIPS 2022 supplement](https://papers.nips.cc/paper_files/paper/2022/file/5985e81d65605827ac35401999aea22a-Supplemental-Datasets_and_Benchmarks.pdf).
- [Li & Torralba, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Li_MultiModal_Action_Conditioned_Video_Simulation_ICCV_2025_paper.html) (dùng ActionSense; mình chưa thấy code).
- `internal_ast`: `src/data/extra_train/build_manifests.py`, `configs/paths/dgx.yaml`, `configs/experiment/_template.yaml`.
