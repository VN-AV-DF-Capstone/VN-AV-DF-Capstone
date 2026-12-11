# VN-AV-DF-Capstone - Đồ án tốt nghiệp

Đồ án về **phát hiện deepfake lip-sync trong video tiếng Việt**: tự xây bộ dữ liệu người nói thật, sinh fake bằng nhiều generator và giọng AI, rồi thử nhiều detector qua từng phiên bản.

Repo này là **nhật ký và mã nguồn của toàn bộ quá trình làm** (dữ liệu, sinh fake, các vòng thử detector). Nó không phải trang giới thiệu model chính.

> **Model chính M3-R** (`trihead_v5`, do Linh thiết kế) được mô tả, train và báo cáo ở repo [linhxm/vn-av-df-forensics](https://github.com/linhxm/vn-av-df-forensics). Repo này giữ bản sao code của các phiên bản đó (`src/models/v003`-`v006`) để chạy chung một pipeline, cùng các đề xuất riêng v007 · M6 và v008 · M7.

Quy ước trong file này: **●** = đã chạy, có kết quả lưu ở link đi kèm; **○** = mới có code hoặc mới là đề xuất. Số AUC là tác vụ "AI?" (mẫu có bị AI can thiệp không) trên tập test, trừ khi ghi khác.

## Quá trình làm

| Giai đoạn | Thời gian | Đã làm | Kết quả, tài liệu |
|---|---|---|---|
| 0. Thu thập ban đầu, AVSP-Net | 05 - 09/2026 | Thu video YouTube theo tier, cắt clip, pilot AVSP-Net với pseudo-fake | Đóng 13/09/2026, lưu ở [docs/archives/legacy_avsp](docs/archives/legacy_avsp/README.md); số liệu trong đó chỉ đúng cho population cũ |
| 1. v001, v002 (Linh) | 16/09 - 14/10/2026 | v001: pseudo-fake FATE, so sánh ô 2×2. v002: MechFake (pseudo-fake rẻ) + TriCue | ● [Báo cáo v001](docs/reports/2026-10-15_V001_REPORT.md), [v002](docs/reports/2026-10-15_V002_REPORT.md); code ở `src/models/v001`, `v002` (chỉ tham khảo) |
| 2. Pipeline Wav2Lip đầu tiên (pre-v003) | 09 - 12/10/2026 | `dataset_v1` (1 người) + part1 cũ, 946 cặp Wav2Lip, nén CRF 23 / 32, feature AV-HuBERT, detector y_001, model căn chỉnh align_001/002, điểm khớp không cần train peak_sync_001 | ● y_001 đạt test AUC 1,000 nhưng chỉ nhìn hình cũng 1,000, chỉ nghe ~0,50: detector học vết mờ của Wav2Lip chứ không học lệch tiếng–môi. Đây là lý do các vòng sau tách đầu hình / tiếng / lệch. [Báo cáo 11/10](docs/reports/2026-10-11_WAV2LIP_SYNC_RESULTS.md), [experiments/](experiments/README.md), code ở tag `pre-v003` |
| 3. Thử fake khó hơn | 12 - 14/10/2026 | Fake từng đoạn (partial), LatentSync 1.5, giọng nhân bản F5-TTS, thử trên 5 clip | ○ Chỉ smoke test trên máy local, không commit; dừng khi nhóm thống nhất thiết kế v003 (có sẵn ô fake từng đoạn và giọng AI) |
| 4. Dữ liệu real v003 | 18 - 22/10/2026 | Pipeline `src/data/` bước 00-10: tải, cắt 4-7 s theo chỗ ngắt hơi, nhận người (khuôn mặt + giọng), duyệt tay, sửa lệch tiếng-hình mỗi video, chia part | ● 3 part × 40 người (20 nam + 20 nữ) × 20 clip = **2.400 clip, 120 người**; chi tiết [docs/v003_data.md](docs/v003_data.md) |
| 5. Sinh fake v003 | 20/10 - 01/11/2026 | Sáu ô hình × tiếng, 6 generator, 7 nguồn giọng AI; chạy trên Kaggle (2 tài khoản, T4×2) và máy local (RTX 4050, Wav2Lip + MuseTalk), part1, part2 mỗi part ~65 giờ máy | ● **23.242 mẫu** (bảng dưới); thiết kế [docs/v003_generation.md](docs/v003_generation.md) |
| 6. Detector v003 → v006 (Linh) | 18/10 - 12/11/2026 | v003: baseline + M1 `trihead_v2`, M2 `avh_align_plus` (part1). v004: nhãn lệch đo bằng AV-HuBERT + SyncNet, M3 `trihead_v4`, train 3 part. v005: M3-R `trihead_v5` học thêm bản nén. v006: v005 train lại seed 43 | ● Kết quả ở bảng detector dưới; v006 chỉ có ở repo của Linh |
| 7. v007 · M6, v008 · M7 (đề xuất của MN) | 30/10 - 23/11/2026 | M6 = nền M3-R + hậu xử lý P4 / định vị P6. M7 ViSyl = model theo âm tiết tiếng Việt, luật khép môi | ○ M6: có code, chưa chạy phiên test. ● M7: train 3 seed trên Kaggle, test 1 lần ([kết quả](docs/v008_results/report.md)) |
| 8. Nén video | 07/11 - 28/11/2026 | v004-v005: mức nén c480 (480p, CRF 30, AAC 64k), c360 (360p, CRF 35, AAC 32k). v009: thêm r360 (chỉ giảm độ phân giải) và q35 (chỉ tăng CRF) để tách hai yếu tố | ● v004-v005 trong báo cáo của Linh. ● v009 chạy trên Kaggle với checkpoint của Linh; notebook và bảng số chưa đưa vào repo |
| 9. Đánh giá chéo bộ dữ liệu, demo (Linh) | 11/2026 | Chấm zero-shot trên bộ dữ liệu công khai, kiểm tra rò rỉ dữ liệu, demo | Repo riêng [vn-av-df-crossdata](https://github.com/VN-AV-DF-Capstone/vn-av-df-crossdata), [vn-av-df-demo](https://github.com/VN-AV-DF-Capstone/vn-av-df-demo) |

## Dữ liệu

### Real

| | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| Người | 40 (20 nam + 20 nữ) | 40 | 40 |
| Clip train / validation / test | 480 / 120 / 200 | 480 / 120 / 200 | 480 / 100 / 220 |

Clip 4-7 giây, 720p, chia train / validation / test **theo người** (người xuất hiện chung video được xếp cùng split). Không có người hay video nào nằm ở hai part.

### Fake (sáu ô)

| | Tiếng gốc | Tiếng thật bị ghép | Giọng AI |
|---|---|---|---|
| **Video thật** | ① real | ② sham (cả câu + một đoạn) | ③ giọng AI: cả câu, hoặc một cụm ghép vào; test thêm inpainting |
| **Video đã lip-sync** | ④ source | ⑤ donor | ⑥ cả hai |

- **Generator:** Wav2Lip, MuseTalk 1.5, IP-LAP, VideoReTalking ở cả ba split; LatentSync 1.5 và Diff2Lip **chỉ ở test**.
- **Giọng AI:** VieNeu-TTS, F5-TTS tiếng Việt, OmniVoice, Seed-VC ở cả ba split; VoxCPM2, viXTTS và F5 inpainting **chỉ ở test**.
- Fake thừa hưởng split của clip real gốc.

| Part | Mẫu (real + fake) | Train / validation / test | Chốt |
|---|---|---|---|
| 1 | 7.622 | 4.234 / 1.052 / 2.336 | 25/10/2026; 56/1.800 job lip-sync bị bỏ (39 không thấy mặt, 17 lỗi generator). Kiểm tra lối tắt bắt được khoảng lặng cuối của sham / donor (AUC 0,08) nên cắt 0,4 s cuối mọi file (AUC về 0,49) |
| 2 | 7.772 | 4.310 / 1.070 / 2.392 | 30/10/2026; sửa lối tắt ngay lúc sinh (`donor_fit`), không cờ lối tắt nào |
| 3 | 7.848 | 4.314 / 894 / 2.640 | 01/11/2026; không cờ lối tắt nào |
| **Tổng** | **23.242** | 12.858 / 3.016 / 7.368 | Khoảng 2/3 mẫu có thành phần AI |

Media không nằm trong git. Part đã chốt nằm ở `data/vn-av-df-data-partN` trên máy chạy (xem [data/README.md](data/README.md)).

## Detector qua các phiên bản

Từ v004 mọi model dùng cùng tập test: **7.368 mẫu, 31 người** của 3 part.

| Phiên bản | Model | AI? AUC test (gốc / 480p / 360p) | Nguồn |
|---|---|---|---|
| pre-v003 | peak_sync_001 (không train) | 0,875 (chỉ Wav2Lip, dữ liệu cũ) | ● [báo cáo 11/10](docs/reports/2026-10-11_WAV2LIP_SYNC_RESULTS.md) |
| v003 | M1 `trihead_v2` / M2 `avh_align_plus` / BL-M/sup | 0,947 / 0,908 / 0,843 (chỉ part1, 10 người test) | ● [docs/v003_model.md](docs/v003_model.md) §5 |
| v004 | M3 `trihead_v4` / BL-Ens-AV / M2 | 0,968 / 0,930 / 0,927 (bản gốc) | ● [docs/v004_report.md](docs/v004_report.md) |
| v005 | **M3-R** `trihead_v5` (seed 42) | 0,973 / 0,962 / 0,914 | ● [docs/v005_report.md](docs/v005_report.md) |
| v005 | M2 / BL-Ens-AV (seed 42) | 0,930 / 0,907 / 0,851 và 0,935 / 0,913 / 0,848 | ● [docs/v005_report.md](docs/v005_report.md) |
| v006 | đội hình v005, seed 43 | | ● ở [repo của Linh](https://github.com/linhxm/vn-av-df-forensics) |
| v007 | M6 (nền M3-R + P4, P6) | chưa chạy | ○ [đề xuất](docs/v007-v008_de-xuat-detector.md) |
| v008 | M7 `visyl` (3 seed) | 0,961 / 0,949 / 0,902 | ● [docs/v008_results/report.md](docs/v008_results/report.md) |

Những điều rút ra (mỗi ý có số ở link tương ứng):

- **Detector dễ học lối tắt.** y_001 (pre-v003) phân biệt Wav2Lip hoàn toàn chỉ bằng hình. Ở v004 đầu hình vẫn dễ nhờ độ nét vùng miệng và vết xử lý cả khung hình ([v004 report](docs/v004_report.md)).
- **Nén video là điểm yếu lớn nhất.** M3 rút gọn của v004 tụt từ 0,965 (gốc) xuống 0,761 (360p), và ở ngưỡng chọn trên bản gốc thì 93 % clip real ở 360p bị báo là fake. M3-R học thêm bản nén nên giữ được 0,914, nhưng ở 360p vẫn báo nhầm 8,5 % real (mục tiêu 5 %).
- **Phần riêng của M7 không được dữ liệu ủng hộ.** Bỏ hoặc xáo thẻ âm vị, hay bỏ cả đơn vị âm tiết, không làm AUC giảm (0,960-0,968, ablation 1 seed). M7 hơn M2 nhưng thấp hơn M3-R khoảng 0,012 ở cả ba mức: đây là kết quả âm tính có kiểm chứng.
- **Điểm còn yếu chung:** giọng AI chưa thấy (VoxCPM2, F5 inpainting quanh 0,91 với M3-R), định vị đoạn giả gần như chưa làm được (AP@0.5 khoảng 0,02-0,05).
- **Giới hạn khi đọc số:** cùng 31 người test được dùng từ v004 tới v008 và M3-R được thiết kế sau khi thấy các lần thất bại trước, nên số test không còn hoàn toàn "mù". Thứ tự các model trên validation giống trên test. Một bộ test mới chưa ai xem sẽ cần thêm người mới.

## Cách chạy

Môi trường conda `vn-av-df` (Python 3.11), chạy mọi lệnh từ thư mục gốc repo:

```powershell
conda create -n vn-av-df python=3.11 -y
conda activate vn-av-df
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # Windows + GPU NVIDIA (PyPI chỉ có bản CPU)
python -m pip install -r requirements.txt   # src/data/preparation + package vn_av_df, mọi extra
python -m pytest        # tests/ + tests/data
```

Cần `ffmpeg` và `ffprobe` trong PATH; tải dữ liệu YouTube cần thêm Node.js. Cấu hình local (part, model, đường dẫn môi trường worker) nằm trong `settings.py`.

- Dữ liệu real (URL YouTube → part sạch): [src/data/README.md](src/data/README.md), từng lệnh ở [src/data/RUNBOOK.md](src/data/RUNBOOK.md).
- Sinh fake, trích feature, train, test, báo cáo (local hoặc Kaggle): [PIPELINE.md](PIPELINE.md).
- Môi trường worker (generator, TTS, AV-HuBERT): [environments/README.md](environments/README.md).
- Chạy lại đúng một phiên bản model cũ: [src/models/README.md](src/models/README.md).

Test tự động dùng media tổng hợp, generator và ASR giả: qua test chỉ chứng minh pipeline chạy được, không chứng minh detector chính xác.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `src/data/` | Bước 00-10 của dữ liệu real (plan, tải, cắt, nhận người, duyệt, chia part, export, archive, dọn, trạng thái); code hỗ trợ ở `preparation/` (package `vn_av_data`) |
| `src/generators/` | Bước 00-04 sinh fake: setup, plan, phiên giọng, phiên lip-sync, finalize |
| `src/models/` | `v003/`-`v008/`: bước 00-05 (encoder, feature, train, test, báo cáo, đo thời gian) của từng phiên bản; `v001/`, `v002/` là code cũ lưu để tham khảo ([README](src/models/README.md)) |
| `src/vn_av_df/` | Package chung: `generation/` (ô, plan, giọng, adapter generator), `training/` (dữ liệu, model, train, test, báo cáo), `features/`, `demo/`, `tracking.py` (W&B) |
| `configs/` | `data.yaml` (luật cắt, part, model nhận diện) và mẫu `urls.example.csv` |
| `notebooks/` | `generate`, `prepare`, `train`, `demo` cho Kaggle, sinh từ `tools/make_notebooks.py`; `LA_draft/` là bản nháp riêng |
| `environments/`, `tools/` | Môi trường worker; công cụ Kaggle và sinh notebook |
| `tests/` | Test end-to-end và từng phần trên dữ liệu tổng hợp; `tests/data/` cho dữ liệu real |
| `docs/` | Thiết kế v003, báo cáo v004 / v005, kết quả v008, đề xuất v007-v008, báo cáo cũ ([chỉ mục](docs/README.md)) |
| `data/`, `cache/`, `runs/`, `weights/`, `checkpoints/` | Dữ liệu, feature, kết quả train và weight ở máy; không commit |
| `experiments/` | CSV kết quả trước v003 (Wav2Lip, 09-11/10/2026) |

## Dữ liệu và đạo đức

Chỉ dùng video của nhóm hoặc đã được phép. Video gốc và mẫu fake của người thật **không phân phối lại**, chỉ dùng cho nghiên cứu. Không commit media, weight, `.env`, cookie hay dữ liệu riêng tư.
