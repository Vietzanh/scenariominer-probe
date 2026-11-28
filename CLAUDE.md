# CLAUDE.md — ScenarioMiner dataset workspace

Workspace phân tích dataset cho đề tài nhóm **ADAS-24 ScenarioMiner**: khai thác tình huống (cut-in, hard braking,
pedestrian crossing, …) từ log lái thực → kịch bản logic có tham số → OpenSCENARIO (`.xosc`/`.xodr`) chạy trên esmini.
Thư mục này là nơi chứa dataset, code thử nghiệm (`scenario_probe/`) và kết quả (`processed/`). Từ 2026-11-28 là
**repo git** (nhánh `main`, remote `origin` = `github.com/Vietzanh/scenariominer-probe`, private) nhưng `.gitignore`
dạng **whitelist**: chỉ code, file `.md`, `requirements.txt` và kết quả nhỏ (`processed/<ds>/{events.csv, summary.json, fig_*.png}`, `dataset_stats.*`). Dataset / output nặng không bao giờ commit; thêm file mới ở gốc phải mở whitelist.
Giao tiếp với người dùng bằng **tiếng Việt**.

## Bố cục

| Đường dẫn | Nội dung |
|---|---|
| `AV2 Motion/` | 8.264 scenario AV2 Motion (`<uuid>/scenario_<uuid>.parquet` + `log_map_archive_<uuid>.json`) |
| `SinD/` | Clone repo SOTIF-AVLab/SinD; 4 bản ghi mẫu (Git LFS, đã verify SHA-256) trong `SinD/Data/<City>/<rec>/` |
| `AMIT/A01/` | AMIT-SI, chỉ giao lộ A01 (4 video). Bản đầy đủ có A01–A06 |
| `VRUD/` | Repo VRUD + dữ liệu được cấp: `site19-*/site19/`, `site22-*/site22/` (tracks + `input/mapfiles/*.xodr`), `Scenarios-*/Scenarios/` (tình huống VRUD tự trích) |
| `Waymo/scenario/` | Chỉ split `testing`, `testing_interactive` (xem cảnh báo bên dưới) |
| `CityArtery/` | Mendeley 10.17632/ftzzmh2cmt.1, CC BY 4.0, public — bản đầy đủ (24 file, khớp SHA-256 nguồn). Pipeline dùng `Dataset/Processed Data/` |
| `Vehicle_Tracking/` | **Đã bỏ khỏi pipeline (2026-11-26).** Zenodo 10.5281/zenodo.18195750, CC BY 4.0, public — bản đầy đủ (khớp MD5 zip). Pipeline dùng `VNTraffic/` (Hà Nội); `AICC22-Custom/` là video Mỹ, chỉ ô tô — không dùng |
| `UIT/` | UIT-ADrone (Drive gốc: `train/frames` 41 video, `test/frames` 51, `videos/` 51 mp4, `snippets/`, `train.json`, `test.json`; không công bố dung lượng). **Split train = ảnh của chính 41 video có đoạn bình thường** (10 video vắng mặt đều ~100% bất thường); 206.194 − 147.005 test = ~59.189 ảnh train → không thêm cảnh quay mới, chỉ có thể thêm box (46.011 frame bình thường của 41 video chưa có box trong test.json). Ở đây **chỉ split test**: 65 zip `test-*.zip` (~131 GB, frame JPG của 1 video rải khắp 11–42 zip — đọc thẳng từ zip, không giải nén), `test.json` (COCO), 1 phần `snippets-*.zip` (mp4 30 fps). Train không có |
| `scenario_probe/` | Code pipeline (Python package) |
| `processed/<dataset>/` | Output pipeline; `processed/esmini/<dataset>_<event>/` kịch bản esmini |
| `tools/esmini_pkg/esmini-demo/` | esmini v3.11.0 (bin + models). `tools/esmini-demo_Windows.zip` là file gốc |
| `ScenarioMiner_Research.md` | Research đối thủ/dataset/metric (tài liệu nhóm) |
| `Dataset_Analysis.md` | Phân tích 6 dataset ban đầu (viết trước khi có pipeline QA/detector/esmini và VRUD — một số nhận định đã được cập nhật trong file này) |

Không sửa nội dung trong các thư mục dataset. Script tạm để ở scratchpad, code lâu dài trong `scenario_probe/`, kết quả trong `processed/`.

## Môi trường (Windows)

- Shell: PowerShell 5.1 (Bash cũng có). Python 3.13; thư viện (pandas, pyarrow, scipy, matplotlib, cv2, openpyxl) nằm ở **user site-packages**.
  - **Không dùng `python -I`** (tắt user site → mất pandas). Script đọc dữ liệu chạy từ scratchpad dùng `python -P`.
  - Chạy pipeline từ `d:\TestDatasets`: `python -m scenario_probe.<module>`.
- Pipe text từ PowerShell vào `python -` / `json.load(sys.stdin)` có thể dính BOM → đọc file với `encoding="utf-8-sig"` hoặc ghi ra file trước.
- `curl` trong Bash từng không tải được GitHub release; dùng `curl.exe` trong PowerShell.
- Các process `python.exe` khác trên máy (venv `D:\AI20K\...`, VS Code formatter) **không phải** của workspace này — không kill.

## Sự thật đã kiểm chứng về dataset

| Dataset | Định dạng / đặc điểm quan trọng | Vai trò |
|---|---|---|
| **AV2 Motion** | 110 bước = 11 s @10 Hz; track `AV` = ego (100% scenario); **không có length/width** (gán mặc định); track non-ego (perception) **nhiễu** + **lật heading 180°** ở xe chậm; map JSON (lane boundaries, pedestrian_crossings) cùng hệ toạ độ | Nguồn chính cut-in; nhiều dữ liệu |
| **SinD** | 10 Hz (`timestamp_ms` ~100 ms); `Veh_smoothed_tracks.csv` có heading, length, width, a_lon; ped có `track_id` dạng `P..`; Lanelet2 lưu mét dưới dạng lat/lon quanh (0,0): `x = lon·111319.49`, `y = lat·111319.49`. Khớp quỹ đạo 90–95% (Tianjin, Changchun, Xi'an), **Chongqing chỉ 48%**. Mỗi map dùng quy ước crosswalk khác nhau. Chỉ Tianjin có `Veh_tracks_meta.csv` (CrossType, red-light running) | Pedestrian crossing, giao lộ có đèn, có nhãn sẵn |
| **AMIT** | 10 Hz; vị trí = trung điểm Front/Rear, yaw = hướng Rear→Front; `Speed` m/s; cột `Acceleration` **không tin được** (tính lại từ vị trí); mã class suy luận: c=car, m=motorcycle, p=pedestrian, b=bus, t≈car(taxi?), u≈bicycle, h=unknown — **chưa xác nhận**; không có lane map (chỉ stop/exit line). **Toạ độ là mét ảnh: X = u·GSD, Y = v·GSD (y hướng XUỐNG)** → loader đổi dấu y và yaw (trước 2026-11-26 scene bị lật gương). Có `*_background.jpg` (ảnh nền drone đã xoá xe) + GSD từng video và số làn thật từng nhánh trong `A01_metadata.docx` (A: 2, B: 1, C: 2, D: 1) | Giao thông nhiều xe máy |
| **VRUD** | 64 bản ghi (site19: 23, site22: 41), 30 fps → lấy mỗi frame thứ 3; **heading là phương vị la bàn (độ, 0=+y, 90=+x, cùng chiều kim đồng hồ) → yaw = radians(90 − heading)**; cột `width` = **chiều dài**, `height` = chiều rộng; class trong `*_META.csv` (0 car,1 truck,2 bus,3 ped,4 bicycle,5 tricycle,6 motorcycle); `.xodr` có sẵn, cùng hệ toạ độ; tốc độ thấp (median 3,5 m/s) | Pedestrian crossing / VRU; tốc độ thấp → rất ít hard braking (2 ca / 64 bản ghi), cut-in 50 ca |
| **UIT-ADrone** | Drone nhìn thẳng xuống (nadir) vòng xuyến VN, ~5 địa điểm, 51 video test, 1920×1080. **Không phải dataset quỹ đạo**: benchmark phát hiện bất thường + detection. Frame trích = mỗi frame thứ 5 của video 30 fps (6 Hz); `test.json` COCO: 84.265 ảnh / 1,08 triệu box, 8 class (motorbike 77% box), **không track ID, không toạ độ thực**; chỉ ~3,9 h có box (nhiều video chỉ gán một đoạn, có gap); DJI_0140 không có box; 33 box trỏ image_id không tồn tại; vài frame bị liệt kê 2 lần. **Box của ảnh k khớp ảnh k−5** (lệch 1 ảnh trích, đo trên 2 clip, ổn định) → `uit.py` dời −5. `test_frame_mask/*.npy` = nhãn bất thường theo frame (nhiều video 100% = 1). Drone trôi ≤ 40 px/90 s → cần bù homography. Tỉ lệ m/px từ chiều dài ô tô (giả định 4,5 m) — ở clip `50m_*` suy ra HFOV ≈ 90° (hợp lý). Trong 1 video tỉ lệ giữa các clip lệch ~4% (trung vị, max 13%); giữa các video nhóm DJI ~6%, nhóm 50 m ~13,5% | Đã tiền xử lý **toàn bộ split test** (273 clip ≈ 3,78 h): xe máy, vòng xuyến, nhập dòng |
| Waymo | Chỉ `testing*`: **11 bước (1,1 s), tương lai bị ẩn** → không dùng được cho mining; có 11 file `.gstmp` tải dở. Cần tải `validation` hoặc `training_20s` | Chưa dùng |
| **CityArtery** | Đông Quan (TQ), trục đô thị ~330×190 m. `Processed Data/ssh_data_*.csv`: long table **~1 Hz**, mét SUMO (`x_sumo, y_sumo`), `Time [s]-new` liên tục qua 3 đoạn video nối tiếp (`vedio-id`), `Track ID-new` xuyên đoạn; không heading/kích thước → loader nội suy PCHIP lên 10 Hz (không qua gap > 2,5 s). `Intersection_trajectory/`: trùng byte-by-byte giữa Intersection1/2/3 **ngay tại nguồn** (Mendeley cùng SHA-256), `Intersection1_6.csv` hỏng → không dùng. "Pedestrian" nhiều ca chạy tốc độ xe đạp (xe đạp điện?) → QA đổi nhãn | Trục đô thị nhiều làn, có đèn; cut-in nhiều; ít xe máy (~11%) |
| **VNTraffic** (Vehicle_Tracking) | Hà Nội, ngã tư Quang Trung – Lê Trọng Tấn, camera CCTV chéo, **17 s**, 1920×1080 @30 fps; GT dạng MOT pixel (`frame,id,x,y,w,h,…`), **không class, không người đi bộ**, không calibration. Loader: chân box → mặt đường bằng **calibration xấp xỉ** (horizon + độ cao camera fit từ chiều cao box với giả định vật cao 1,55 m; HFOV giả định 70°) → horizon v≈272 px, camera ≈10,7 m, pitch ≈11°; class suy luận (khớp 29/32 với kiểm tra mắt); 30 fps → 10 Hz. Track đứt đoạn nhiều (median 3,2 s) | Gần VN nhất (xe máy ~57%), nhưng toạ độ mét chỉ gần đúng |

## Pipeline `scenario_probe/`

| File | Vai trò |
|---|---|
| `common.py` | Loại actor chuẩn, kích thước mặc định, giới hạn tốc độ/gia tốc, `to_frame()` |
| `loaders.py` | `load_av2/sind/amit/vrud/cityartery/vntraffic` → bảng chung: `log_id, track_id, type, raw_type, f (10 Hz), x, y, yaw, v_raw, length, width, is_ego` |
| `qa.py` | QA **mức actor**: dedupe, lấp gap ≤3 frame / tách track ở gap dài & nhảy vị trí, loại track <1 s, làm mượt Savitzky-Golay **thích nghi theo nhiễu** (1,1 s / 2,1 s / 3,1 s), khử lật heading 180°, đổi nhãn "người đi bộ" chạy tốc độ xe đạp → bicycle, giữ kích thước đo được (chỉ thay khi bất khả), phát hiện track trùng & người lái bị nhận là người đi bộ, cờ `parked`. Cột thêm: `aid, v, a_lon, vx, vy, ok, edge, parked, pos_noise` |
| `detectors.py` | `hard_braking`, `cut_in`, `pedestrian_crossing` |
| `run.py` | load → QA → detect → `processed/<ds>/{tracks_clean.parquet, qa_actors.csv, events.csv, summary.json, fig_*.png}` |
| `viz.py` | Hình các ca mẫu trong hệ toạ độ xe chủ thể |
| `maps.py` | Map → `.xodr` (mỗi lane = 1 road, không có junction topology); AMIT dựng **xấp xỉ** từ stop/exit line; VRUD dùng nguyên `.xodr` có sẵn; CityArtery & VNTraffic không có map → `ground_plane()` (mặt nền phẳng, chỉ để hiển thị) |
| `uit.py` | UIT: box COCO → quỹ đạo (đọc ảnh từ zip, bù chuyển động drone bằng ORB+homography, tracking Hungarian, scale từ ô tô, 6→10 Hz) → `processed/uit_prep/<video>_<f0>_<f1>.parquet` + `<clip>_prep.json`; `load_uit` đọc các file này. `--all`: chia mọi đoạn có box thành clip 2700 frame (90 s; đoạn đuôi < 11 s gộp vào clip trước) → 273 clip, nhật ký `processed/uit_prep/all_clips.csv` (resume; `--retry-failed` chạy lại clip lỗi). **Tỉ lệ m/px** (`scale_source`): `clip` nếu clip có ≥ 3 ô tô đang chạy; nếu không thì `fallback_scale` mượn từ các clip đo được: `video` (trung vị các clip cùng video) → `group` (trung vị các video cùng nhóm `DJI` / `<độ cao>m`) → `altitude` (độ cao × trung vị tỉ lệ/độ cao) |
| `uit_map.py` | UIT: bản đồ **số hoá tay** theo địa điểm (pixel trên ảnh tham chiếu của clip, `SITES`) → `.xodr` có cung tròn thật cho vòng xuyến, làn theo vạch kẻ, dải phân cách, vạch qua đường. Hiện có `DJI_0141` (98,9% điểm xe đang chạy nằm trên làn). Map gắn với **hệ toạ độ của 1 clip**; clip khác cùng địa điểm cần homography về ảnh tham chiếu |
| `esmini_export.py` | Xuất 1 scene cố định (`SCENES`) → `.xosc` + `.xodr`, chạy esmini, đo sai số replay |
| `sm_prep.py` | **Preprocessing cho ScenarioMiner (D:\P-055)**: mỗi bản ghi → QA → cắt cửa sổ 110 frame (11 s, stride 80 = chồng 3 s) → thư mục scene dạng AV2 Motion `scenariominer/<ds>/<sid>/{scenario_<sid>.parquet, log_map_archive_<sid>.json, map_<sid>.xodr}` + `manifest.csv`, `summary.json`. Resume: scene ghi nguyên tử (thư mục tạm → rename), log xong khi có `_state/<log>.json`; cache QA `_cache/`, map `_maps/`. AV2 chỉ validate (ScenarioMiner đọc thẳng `AV2 Motion/`) |
| `imglanes.py` | Làn + vạch qua đường từ **ảnh nền nhìn thẳng xuống** (AMIT: `*_background.jpg` + GSD từ metadata; UIT: median các frame đã bù homography): top-hat sáng (ngưỡng median + 10 MAD) + vàng theo độ bão hoà, tách thành phần trắng/vàng, mảnh mảnh-dài → nối thành đường theo baseline 10 m, bỏ đường cắt ngang dòng xe (dây điện, bóng cột), làn giữa 2 đường cách 2,3–5,8 m, làn sát lề theo phạm vi xe chạy (≤ 4 m), vạch qua đường = cụm sọc (DBSCAN). Kiểm chứng AMIT A01-01: nhánh Tây 2 làn/chiều 3,3–3,7 m (khớp metadata), 4 vạch qua đường; UIT 50m_…: vòng xuyến không có vạch → gần như toàn bộ do suy luận. `sm_prep` lưu `_maps/<key>.background.jpg`, `<key>.lanes.jpg` để soi |
| `lanemap.py` | Map dạng AV2 (`lane_segments` + neighbor/succ/pred + `pedestrian_crossings`) từ Lanelet2 (SinD), `.xodr` qua `odrplot` (VRUD, UIT DJI_0141), hoặc từ **ảnh** (`imglanes`: AMIT, UIT clip chưa có map số hoá) + **suy làn từ quỹ đạo** cho phần không có vạch / CityArtery ( dò hành lang giao thông → chia làn ảo 3,3 m). Làn được đảo chiều theo dòng xe; map nguồn phủ < 60% điểm xe → thay bằng map suy luận |

Lệnh:
```powershell
python -m scenario_probe.uit [--clip VIDEO:F0:F1 ...]   # UIT: dựng quỹ đạo cho clip (mặc định DJI_0141 & 50m_..._ngatuanninh_16_3, 0–2700) ~1–2 phút/clip
python -m scenario_probe.uit --all [--retry-failed]     # UIT: toàn bộ split test (273 clip, ~3,8 h quỹ đạo), resume theo all_clips.csv
python -m scenario_probe.run --dataset sind|amit|av2|vrud|cityartery|uit [--limit N]   # AV2 ~0,6 s/scene; VRUD ~12 s/bản ghi; CityArtery ~4,5 phút toàn bộ
python -m scenario_probe.stats [--datasets av2 sind ...]   # bảng tổng hợp scene / thời lượng / số tình huống / xe máy -> processed/dataset_stats.{csv,md}
python -m scenario_probe.sm_prep --dataset sind amit uit cityartery vrud av2 | all   # ScenarioMiner input, chạy lại cùng lệnh = resume
python -m scenario_probe.sm_prep --status
python -m scenario_probe.esmini_export --dataset sind|amit|av2|vrud|cityartery|uit [--event cut_in|hard_braking|pedestrian_crossing] [--ego subject|other] [--camera top|orbit|driver] [--headless]
```
Lần chạy gần nhất: **toàn bộ** mọi dataset (AV2 8.264 scenario, VRUD 64 bản ghi). `run.py` ghi `tracks_clean.parquet` theo đợt 200 scene (RAM máy 16 GB, không gom hết được) + `logs.csv` (frame đầu/cuối mỗi log). Chạy song song:
```powershell
# 4 tiến trình nền, mỗi cái 1/4 số scene -> processed/av2_shard{0..3}; AV2 đầy đủ ~31 phút
foreach ($k in 0..3) { Start-Process python -ArgumentList '-m','scenario_probe.run','--dataset','av2','--shard',"$k/4" -WindowStyle Hidden }
python -m scenario_probe.run --dataset av2 --merge 4      # gộp vào processed/av2
```
Thư mục `processed/<ds>_shardK/` là kết quả trung gian (có thể xoá sau khi merge). `esmini_export` đọc `processed/<ds>/tracks_clean.parquet` → phải chạy `run.py` trước.

## Quyết định đã thống nhất với người dùng (không tự ý đổi)

1. **QA không bao giờ bỏ cả scene** vì một actor lỗi; ego và non-ego xử lý như nhau. Gia tốc nhiễu chỉ đánh dấu frame `ok=False`, không loại actor.
2. **Detector không phụ thuộc ego**: bất kỳ xe cơ giới nào (car/truck/bus/motorcycle/tricycle) đều có thể là xe chủ thể; khi sinh kịch bản, ego mô phỏng có thể là bất kỳ actor nào của tình huống.
3. **Pedestrian crossing = người đi bộ tạt qua đầu một xe bất kỳ**, KHÔNG phải "có người đi trên vạch qua đường". Cài đặt: người đi bộ cắt **quỹ đạo thực** của xe, đi qua điểm xung đột **trước** xe, xe tới sau 0 < PET ≤ 4 s, góc cắt ≥ 30°, xe có mặt và cách ≤ 40 m (`path_conflict`). Nhóm phụ `stopped_vehicle`: xe đang dừng tạm (không phải xe đỗ), người đi qua ≤ 6 m trước đầu xe.
4. **Cut-in** (đổi 2026-11-26, **không cần làn, góc bất kỳ**): xe khác đi từ ngoài vào **đường đi thực tế** phía trước xe chủ thể, sát (THW ≤ 2 s) — chen làn, nhập dòng/vòng xuyến, **hoặc cắt qua trước đầu** (chéo hay vuông góc đều tính). `cut_type`: `merge` (ở lại phía trước, cùng hướng ≥ 1 s), `cross` (đi xuyên sang phía bên kia đường đi), `enter` (vào ≥ 0,5 s rồi ra lại cùng phía); chạm thoáng qua < 0,5 s thì loại. Cài đặt (`detectors.cut_in`): toạ độ dọc/ngang theo quỹ đạo xe chủ thể; trước đó xe chen ở ngoài (|d| ≥ nửa tổng bề rộng + 0,3 m) bên cạnh/phía trước, trong ≤ 4 s vào đường đi (chồng ngang ≥ 1/3 xe hẹp hơn, gap ≥ 0, THW ≤ 2 s) sau khi dịch ngang ≥ max(1 m; 0,8 × nửa tổng bề rộng); xe chủ thể ≥ 2 m/s. Quy kết cho xe chen (không phải xe chủ thể tự lấn sang): xe chủ thể giữ quỹ đạo (khớp 1 cung tròn/đường thẳng ≤ 0,8 m từ 2 s trước), không đổi hướng nhiều hơn xe chen > 10°, không tự dịch ngang về phía xe chen > 1 m và > xe chen + 0,5 m. Chỉ áp dụng trong workspace; detector của ScenarioMiner (P-055) vẫn là bản dựa làn.
5. **Hard braking**: a_lon ≤ −3 m/s² ≥ 0,5 s, v0 ≥ 4 m/s, Δv ≥ 2 m/s, bỏ 1 s đầu/cuối track, xác nhận lại bằng tốc độ tính từ quãng đường 1 s trước/sau. Kèm xe phía sau (gap > 0, THW).
6. Scene esmini: mỗi dataset hard-code scene trong `SCENES` (`esmini_export.py`); ego = `subject` hoặc `other` của tình huống (không cho ego là người đi bộ).

## Lưu ý kỹ thuật esmini (đã gặp và đã sửa)

- Model esmini có gốc ở **trục sau** → toạ độ tâm hộp được dời theo `REAR_AXLE` (tỉ lệ chiều dài); `BoundingBox.Center.x` = offset tương ứng.
- Toạ độ được trừ origin (vị trí ego đầu scene) cho cả `.xosc` và `.xodr` sinh ra; **riêng VRUD giữ nguyên toạ độ** (dùng `.xodr` gốc).
- Actor xuất hiện giữa chừng: Init teleport tới chỗ ẩn (−5000, −5000), bắt đầu `FollowTrajectory` (timing absolute, mode `position`) đúng lúc xuất hiện. Khi rời log: teleport về chỗ ẩn **và SpeedAction = 0** (esmini giữ tốc độ cuối sau khi trajectory kết thúc).
- `--fixed_timestep` = chạy **tách khỏi thời gian thực** (nhanh nhất có thể): chỉ dùng cho `--headless`. Viewer phải chạy real time (không truyền cờ này), nếu không scene 12 s xong trong ~1–2 s và cửa sổ đóng → trông như "đứng hình". `--pause` mở viewer ở trạng thái dừng.
- Viewer chạy với `--disable_stdout` và stdout/stderr → DEVNULL: nếu esmini ghi ra console PowerShell, một cú click vào console (QuickEdit) chặn mọi lần ghi → esmini treo giữa scene, không tự tắt. Log vẫn ở `esmini_log.txt`.
- **Viewer treo ngẫu nhiên (2026-11-26)**: chỉ khi có cửa sổ đồ hoạ; headless real-time 3/3 không treo, cũng treo khi mở esmini trực tiếp (không qua Python) → lỗi đồ hoạ, không phải kịch bản. Máy chỉ có Intel UHD, driver OpenGL 30.0.101.1298 (01/2022). Hai kiểu: (1) cửa sổ Not Responding, CPU 0% (thường ở 0–1,3 s đầu); (2) cửa sổ vẫn phản hồi nhưng mô phỏng đứng yên. `esmini_export` có watchdog (`run_viewer_with_watchdog`, `IsHungAppWindow`) tự kill + mở lại tối đa 5 lần — chỉ bắt kiểu (1); thử 8 lần: 5 chạy được, 2 hỏng cả 5 lần thử, 1 kiểu (2) không bắt được. Đã thử `--threads`, `--SingleThreaded`, `--aa_mode 0`: không hết. Hướng triệt để: cập nhật driver Intel, hoặc Mesa (opengl32.dll render phần mềm) cạnh esmini.exe.
- `--csv_logger` ghi bảng rộng: mỗi entity một khối cột (`#k Entity_Name … World_Position_X/Y … World_Heading_Angle`); parser trong `replay_error()`.
- VRUD `.xodr` sinh lỗi vô hại "Unsupported object type" (ô `parkingSpace`). `odrplot.exe <xodr>` xuất `track.csv` để vẽ kiểm tra map.
- Sai số replay hiện tại: ≤ 0,3 m (max) cho 14/16 scene (SinD 3, AMIT 3, AV2 3, VRUD 1, CityArtery 3, UIT 2 — cut-in DJI_0141 max 0,38 m, ped 0,09 m); VNTraffic 1 scene max 0,7 m (xe buýt gần đứng yên, heading từ chuyển động dao động).

## Kết quả hiện tại (tóm tắt)

Toàn bộ dữ liệu (`python -m scenario_probe.stats`, file `processed/dataset_stats.{csv,md}`):

| | AV2 | SinD | AMIT | VRUD | CityArtery | UIT (273 clip) | **Tổng** |
|---|---|---|---|---|---|---|---|
| Scene | 8.264 | 4 | 4 | 64 | 5 | 273 | 8.614 |
| Thời lượng | 25h15m | 1h20m | 1h17m | 3h42m | 1h08m | 3h50m | 36h32m |
| Cut-in (merge/cross/enter) | 874 (550/165/159) | 139 (63/68/8) | 416 (309/87/20) | 195 (135/49/11) | 1.387 (1.253/95/39) | 8.646 (1.292/7.138/216) | 11.657 |
| Hard braking | 2.870 | 39 | 19 | 2 | 202 | 45 | 3.177 |
| Pedestrian crossing (path_conflict / stopped) | 262 (98/164) | 81 (44/37) | 79 (24/55) | 393 (200/193) | 421 (61/360) | 109 (108/1) | 1.345 |
| Xe máy / actor (sau QA) | 979 / 390.725 (0,3%) | 316 / 2.755 (11,5%) | 4.762 / 7.937 (60%) | 5.197 / 15.345 (33,9%) | 850 / 7.821 (10,9%) | 16.988 / 20.746 (81,9%) | 29.092 / 445.329 (6,5%) |

Số liệu trên dùng cut-in mới (2026-11-26, xem `Detector_Rules.md`); AMIT sau khi sửa lật gương; UIT = toàn bộ split test (2026-11-27, `run.py` UIT ~15 phút). UIT cut-in 83% là `cross` (vòng xuyến: xe cắt qua đầu nhau) — mật độ ~38 ca/phút, gấp ~20 lần CityArtery → cần soi mắt precision trước khi dùng.

"Xe máy" = mọi loại xe máy theo nhãn gốc của dataset (không phân biệt phân khối); xe đạp, xe ba bánh tính riêng.

VRUD đối chiếu với `Scenarios/` của VRUD: 42% ca `path_conflict` (xe chủ thể car/truck/bus) cũng được VRUD gắn nhãn; mọi cặp PET_CROSSING mình bỏ sót đều là **xe đi qua trước** (người đi sau đuôi xe) → khác định nghĩa, không phải lỗi.

## Việc còn mở

- UIT: đã chạy toàn bộ split test (273 clip; 3,5 h tỉ lệ `clip`/`video`, ~0,28 h tỉ lệ mượn `group`/`altitude` kém chắc hơn — lọc bằng cột `scale_source` trong `scenariominer/uit/manifest.csv`; 1.167 scene cũ không có cột = `clip`). ~30% track < 1 s bị QA loại do đứt track ở chỗ dày đặc. Ở vòng xuyến, detector cut-in bắt cả ca **xe nhập vòng xuyến cắt đầu** xe đang lưu thông — cần nhóm quyết định có tách loại không..
  - Split train: ảnh ~55–56 GB (59.189 ảnh × 0,94 MB) nhưng nhiều khả năng trùng ảnh test → **chỉ tải `train.json`** (~250–350 MB, ước tính) để xem có box mới không: thêm ~0 MB (nếu chỉ trùng) đến ~+100–150 MB / ~+2,1 h quỹ đạo.
  - Map mới số hoá cho địa điểm DJI_0141 (thiếu khe giữa 2 nửa nhánh Bắc x 940–1100); ~4 địa điểm còn lại chưa làm; chưa có homography clip → ảnh tham chiếu địa điểm.

- Chưa có nhãn tay → chưa có precision/recall; số liệu trên là ứng viên (đã soi mắt mẫu 6 ca/loại).
- AV2 non-ego vẫn nhiễu hơn ego (tỉ lệ xe có hard braking 3,2% vs 1,9%).
- Cut-in mới chưa đo precision; soi mắt mẫu UIT (vòng xuyến) và AV2. Ngưỡng tốc độ xe chủ thể 2 m/s loại nhiều ca ở vòng xuyến đông xe máy (UIT DJI_0141: 39 ứng viên).
- Map SinD Chongqing lệch; map AMIT trong `esmini_export` (maps.lanes_amit) vẫn chỉ xấp xỉ từ stop/exit line — bản trích từ ảnh (`imglanes`) mới dùng trong `sm_prep`; map sinh ra không có junction/lane topology (chỉ đủ cho replay bằng WorldPosition).
- **VNTraffic đã bỏ khỏi pipeline (2026-11-26, chỉ 17 s)**: không còn trong `LOADERS`, `sm_prep`, `stats`, `esmini_export` (hàm `load_vntraffic` còn trong code; `processed/vntraffic*` là kết quả cũ). CityArtery: 1 Hz nên gia tốc/hard braking chỉ gần đúng.
- Chưa làm: tham số hoá + quét tham số, `.xosc` dạng logical scenario, Waymo split có tương lai, chạy full AV2/VRUD, mở rộng SinD bản đầy đủ (đã gửi yêu cầu).
