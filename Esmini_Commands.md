# Lệnh xem kịch bản esmini theo dataset

Chạy từ `d:\TestDatasets` (PowerShell).

Mỗi (dataset, loại tình huống) có 1 scene cố định, khai báo trong `SCENES` của `scenario_probe/esmini_export.py`.

Trước khi xem, phải có `processed/<ds>/tracks_clean.parquet`, tức là đã chạy `python -m scenario_probe.run --dataset <ds>`. Cả 6 dataset đã chạy xong bước này.

## Lệnh

| Dataset | Cut-in | Hard braking | Pedestrian crossing |
|---|---|---|---|
| AV2 | `python -m scenario_probe.esmini_export --dataset av2 --event cut_in` | `python -m scenario_probe.esmini_export --dataset av2 --event hard_braking` | `python -m scenario_probe.esmini_export --dataset av2 --event pedestrian_crossing` |
| SinD | `python -m scenario_probe.esmini_export --dataset sind --event cut_in` | `python -m scenario_probe.esmini_export --dataset sind --event hard_braking` | `python -m scenario_probe.esmini_export --dataset sind --event pedestrian_crossing` |
| AMIT | `python -m scenario_probe.esmini_export --dataset amit --event cut_in` | `python -m scenario_probe.esmini_export --dataset amit --event hard_braking` | `python -m scenario_probe.esmini_export --dataset amit --event pedestrian_crossing` |
| VRUD | `python -m scenario_probe.esmini_export --dataset vrud --event cut_in` | `python -m scenario_probe.esmini_export --dataset vrud --event hard_braking` | `python -m scenario_probe.esmini_export --dataset vrud --event pedestrian_crossing` |
| CityArtery | `python -m scenario_probe.esmini_export --dataset cityartery --event cut_in` | `python -m scenario_probe.esmini_export --dataset cityartery --event hard_braking` | `python -m scenario_probe.esmini_export --dataset cityartery --event pedestrian_crossing` |
| UIT | `python -m scenario_probe.esmini_export --dataset uit --event cut_in` | `python -m scenario_probe.esmini_export --dataset uit --event hard_braking` | `python -m scenario_probe.esmini_export --dataset uit --event pedestrian_crossing` |

## Tuỳ chọn (thêm vào cuối lệnh)

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--ego subject` / `--ego other` | Chọn xe nào làm ego. Mặc định: cut-in và pedestrian crossing lấy xe bị chen hoặc xe có người đi bộ cắt qua; hard braking lấy xe phía sau. Riêng VRUD và UIT không có xe phía sau, nên ego là chính xe phanh và không dùng được `--ego other`. |
| `--camera top` / `orbit` / `driver` | Góc nhìn camera |
| `--headless` | Không mở cửa sổ, chỉ chạy esmini và in sai số replay |

## Ghi chú

- Lần cập nhật 2026-11-26 (cut-in mới không cần làn; sửa toạ độ AMIT bị lật gương):
  - Đổi scene cut-in của SinD và UIT, vì scene cũ không còn khớp với định nghĩa cut-in mới.
  - Thêm cut-in và hard braking cho VRUD, hard braking cho UIT.
- Kiểm tra headless (`--headless`):
  - Đã chạy lại 6 scene vừa đổi hoặc thêm, cùng AMIT cut-in: sai số replay lớn nhất 0,11–0,40 m.
  - Chưa chạy lại 10 scene không đổi; trong đó AMIT hard braking và AMIT pedestrian crossing chưa được kiểm tra lại sau khi sửa toạ độ AMIT.
- Logic phát hiện từng loại tình huống: xem `Detector_Rules.md`.

## Viewer bị đứng hình

- **Triệu chứng:** cửa sổ esmini đôi khi đứng hình ngay sau khi mở. Nguyên nhân là driver đồ hoạ Intel UHD (OpenGL, bản 01/2022) của máy, không phải kịch bản: chạy `--headless` không bao giờ treo.
- **Watchdog có sẵn:** lệnh xem tự phát hiện cửa sổ "Not Responding", tắt và mở lại tối đa 5 lần.
- **Giới hạn của watchdog:** không bắt được kiểu treo mà cửa sổ vẫn phản hồi nhưng hình đứng yên. Gặp kiểu này thì đóng cửa sổ (Esc, hoặc tắt tiến trình `esmini.exe`) rồi chạy lại lệnh.
- **Kiểm tra số liệu không cần xem hình:** dùng `--headless`.
- **Hết hẳn:** cập nhật driver Intel UHD, hoặc dùng Mesa (render bằng CPU).
