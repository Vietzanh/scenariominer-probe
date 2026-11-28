# ADAS-24 ScenarioMiner — scenario_probe

Code thử nghiệm của nhóm **ADAS-24 ScenarioMiner**: khai thác tình huống nguy hiểm (cut-in, hard braking,
pedestrian crossing) từ log lái thực của nhiều dataset → chuẩn hoá → xuất kịch bản OpenSCENARIO chạy trên esmini.

Repo **chỉ chứa code và kết quả nhỏ**; dataset gốc (AV2 Motion, SinD, AMIT, VRUD, CityArtery, UIT-ADrone, …) và
output nặng (`tracks_clean.parquet`, kịch bản esmini, input ScenarioMiner) không được đưa lên.

## Đọc gì trước

| File | Nội dung |
|---|---|
| [Detector_Rules.md](Detector_Rules.md) | Định nghĩa + ngưỡng của từng detector (đọc file này để hiểu detector) |
| [scenario_probe/detectors.py](scenario_probe/detectors.py) | Cài đặt `hard_braking`, `cut_in`, `pedestrian_crossing` |
| [scenario_probe/qa.py](scenario_probe/qa.py) | QA mức actor trước khi detect (lấp gap, làm mượt, khử lật heading, đổi nhãn, …) |
| [scenario_probe/loaders.py](scenario_probe/loaders.py) | Đọc từng dataset về bảng chung `log_id, track_id, type, f (10 Hz), x, y, yaw, v_raw, length, width, is_ego` |
| [CLAUDE.md](CLAUDE.md) | Ghi chú kỹ thuật đầy đủ: đặc điểm từng dataset, các quyết định đã thống nhất, kết quả, việc còn mở |
| [Dataset_Analysis.md](Dataset_Analysis.md), [ScenarioMiner_Research.md](ScenarioMiner_Research.md) | Phân tích dataset, research đối thủ/metric |
| [processed/dataset_stats.md](processed/dataset_stats.md) | Bảng tổng hợp số scene / thời lượng / số tình huống theo dataset |
| `processed/<dataset>/events.csv` | Danh sách tình huống detector tìm được (ứng viên, chưa có nhãn tay) |
| `processed/<dataset>/fig_*.png` | Hình các ca mẫu vẽ trong hệ toạ độ xe chủ thể |

## Luồng xử lý

```
loaders.py  →  qa.py  →  detectors.py  →  run.py (events.csv, summary.json, hình)
                                       →  esmini_export.py (.xosc + .xodr, replay esmini)
                                       →  sm_prep.py (cửa sổ 11 s dạng AV2 Motion cho ScenarioMiner)
```

Module phụ: `maps.py`, `lanemap.py`, `imglanes.py` (map/làn từ Lanelet2, `.xodr` hoặc ảnh drone),
`uit.py`, `uit_map.py` (dựng quỹ đạo từ box COCO của UIT-ADrone), `viz.py`, `stats.py`.

## Chạy

Python 3.13, `pip install -r requirements.txt`. Cần dataset đặt đúng thư mục như mô tả trong `CLAUDE.md`
(mục *Bố cục*); chạy từ thư mục gốc repo:

```powershell
python -m scenario_probe.run --dataset sind|amit|av2|vrud|cityartery|uit [--limit N]
python -m scenario_probe.stats
python -m scenario_probe.esmini_export --dataset sind --event cut_in --headless
```

`esmini_export` cần esmini v3.11.0 đặt ở `tools/esmini_pkg/esmini-demo/` (không có trong repo).
