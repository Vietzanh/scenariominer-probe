# ScenarioMiner – Phân tích các dataset hiện có

**Cập nhật:** 20/11/2026
**Phạm vi:** AMIT, AV2 Motion, CityArtery, SinD, Vehicle_Tracking, Waymo. Phân tích dựa trên phần dữ liệu đã tải về trong `d:\TestDatasets`. Mọi con số trong mục "Thống kê thực đo" đều được đo trực tiếp trên các file này, không lấy từ số liệu công bố. VRUD chưa có dữ liệu nên chưa đưa vào.

---

## 0. Kết luận nhanh

| Hạng | Dataset | Vai trò đề xuất trong ScenarioMiner | Lý do chính |
|---|---|---|---|
| 1 | **AV2 Motion** | **Nguồn chính P0**: phát triển detector (cut-in, phanh gấp, ngược chiều, người đi bộ băng ngang), sinh `.xosc`, đo độ khớp replay | Log on-board có ego (`AV`) trong 100% scenario, 10 Hz, HD map vector (lane topology, crosswalk), dữ liệu sạch và đồng nhất |
| 2 | **SinD** | **Nguồn nhãn & giao lộ có đèn**: đo precision/recall với nhãn có sẵn, tình huống vượt đèn đỏ, người đi bộ, xe máy | Có **nhãn có sẵn** (CrossType, red-light running, nhãn ngữ nghĩa rủi ro), bản đồ Lanelet2, pha đèn, kích thước xe |
| 3 | **Waymo Open Motion** | Kiểm tra tổng quát hóa (P1), **nhưng phải tải lại split khác** | Phần đã tải là `testing`/`testing_interactive`: **chỉ có 1,1 s lịch sử, tương lai bị ẩn**, nên gần như **không dùng được** để khai thác tình huống |
| 4 | **AMIT (AMIT-SI)** | Kiểm tra khả năng chuyển giao sang giao thông **xe máy chiếm ưu thế** (gần bối cảnh Việt Nam) | 10 Hz, 59–60% track là xe máy, có pha đèn theo từng hướng/làn rẽ; nhưng không có bản đồ làn, không có ego |
| 5 | **CityArtery** | Phụ trợ (tín hiệu đèn, tuyến trục đô thị); **chưa nên dùng** trước khi làm sạch | Phần lớn dữ liệu ở **~1 Hz**; file **trùng lặp** giữa các giao lộ; có file hỏng và giá trị ngoại lai |
| 6 | **Vehicle_Tracking** | Chỉ dùng cho nhánh perception/tracking (video → track) | Chỉ có bounding box pixel 2D; không có tọa độ thực, bản đồ, ego hay class |

> **Khuyến nghị:** P0 dùng **AV2 Motion + SinD** (AV2 cho pipeline ego-centric, SinD cho đo P/R bằng nhãn có sẵn). P1 tải **Waymo `validation` hoặc `training_20s`** và dùng AMIT để kiểm tra giao thông xe máy. CityArtery và Vehicle_Tracking chỉ dùng sau.

---

## 1. Tiêu chí đánh giá mức phù hợp với ScenarioMiner

Đề tài yêu cầu chuỗi `log → phát hiện tình huống → kịch bản logic có tham số → quét tham số → OpenSCENARIO → mô phỏng → thư viện + HITL`, đo bằng **precision/recall, tỷ lệ chạy hợp lệ, sai số quỹ đạo tái hiện và độ đa dạng**. Từ đó, một dataset "tốt" cho ScenarioMiner cần:

| # | Tiêu chí | Vì sao cần |
|---|---|---|
| C1 | Quỹ đạo **tọa độ mét** (không phải pixel), có vị trí, heading, vận tốc | Tính TTC/THW/gap, xuất `WorldPosition`/`FollowTrajectory` trong `.xosc` |
| C2 | Tần số **≥ 10 Hz** | Phát hiện phanh gấp, cut-in cần độ phân giải dưới 1 s; sai số replay đo theo từng bước |
| C3 | **Kích thước** đối tượng (length/width) | `BoundingBox` trong OpenSCENARIO, kiểm tra va chạm hình học |
| C4 | **Ego vehicle** xác định | Kịch bản OpenSCENARIO xoay quanh ego; cut-in/phanh gấp được định nghĩa tương đối với ego |
| C5 | **Bản đồ làn** (lane topology, hướng làn, crosswalk) | Cut-in (đổi làn vào trước ego), ngược chiều (so hướng làn), người đi bộ băng ngang (crosswalk); chuyển sang OpenDRIVE |
| C6 | **Đèn tín hiệu** | Vượt đèn đỏ, người đi bộ sang đường đúng/sai pha |
| C7 | **Nhãn tình huống có sẵn** | Đo precision/recall mà không phải gán nhãn tay từ đầu |
| C8 | Đa dạng **loại tác nhân** (xe máy, xe đạp, người đi bộ) | Kịch bản VRU, giao thông hỗn hợp |
| C9 | Quy mô & giấy phép | Đủ dữ liệu để gom nhóm và tính độ đa dạng; dùng hợp pháp cho đồ án |

---

## 2. Phân tích từng dataset

### 2.1 AV2 Motion Forecasting (Argoverse 2)

**Mục đích gốc:** benchmark **dự đoán quỹ đạo** (motion forecasting). Mỗi scenario dài 11 s: 5 s quan sát và 6 s cần dự đoán cho một *focal track*. Dữ liệu được ghi từ xe tự hành Argo AI tại 6 thành phố Mỹ.

**Dữ liệu trên máy:** `AV2 Motion/`, **8.264 scenario** (~2,0 GB), một tập con của split train/val. Mọi scenario đều đủ 110 bước nên đây không phải split test.

**Cấu trúc:**
```
AV2 Motion/
└── <scenario_uuid>/
    ├── scenario_<uuid>.parquet          # quỹ đạo mọi tác nhân, dạng long-table
    └── log_map_archive_<uuid>.json      # HD map vector cục bộ
```

`scenario_*.parquet`, mỗi dòng ứng với một tác nhân tại một timestep:

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `scenario_id`, `city`, `start_timestamp`, `end_timestamp`, `num_timestamps` | str/float/int | Thông tin scenario |
| `track_id` | str | ID tác nhân; **`"AV"` = ego vehicle** |
| `object_type` | str | vehicle, pedestrian, cyclist, motorcyclist, bus, riderless_bicycle, static, background, construction, unknown |
| `object_category` | int | 0 = track phụ, 1 = unscored, 2 = scored, **3 = focal** |
| `focal_track_id` | str | ID tác nhân trọng tâm |
| `timestep` | int | 0…109 (10 Hz) |
| `observed` | bool | Thuộc phần 5 s quan sát hay không |
| `position_x`, `position_y` | float | Tọa độ mét (hệ city) |
| `heading` | float | rad |
| `velocity_x`, `velocity_y` | float | m/s |

`log_map_archive_*.json`: `lane_segments` (centerline, biên trái/phải, loại vạch, `is_intersection`, `lane_type`, `predecessors`/`successors`, `left/right_neighbor_id`), `pedestrian_crossings` (polygon), `drivable_areas`.

**Thống kê thực đo (8.264 scenario):**
- 110 timestep/scenario (11 s × 10 Hz) ở **100%** scenario; **100% có track `AV`**.
- Track/scenario: trung vị 52, tối đa 216.
- Thành phố: miami 2.225 · austin 1.731 · pittsburgh 1.721 · washington-dc 1.078 · dearborn 994 · palo-alto 515.
- Số track theo loại: vehicle 336.468 · pedestrian 45.394 · static 32.504 · background 22.086 · construction 6.769 · riderless_bicycle 6.753 · bus 5.147 · cyclist 3.417 · motorcyclist 980 · unknown 711.
- Loại của focal track: vehicle 7.281 · pedestrian 550 · bus 267 · cyclist 122 · motorcyclist 44.

**Mức tương đồng với ScenarioMiner:**

| Tình huống / yêu cầu | Khả năng | Ghi chú |
|---|---|---|
| Cut-in | ✅ Tốt | Có ego + lane topology + neighbor lanes; phát hiện tác nhân chuyển từ làn kề sang làn của ego phía trước |
| Phanh gấp | ✅ Tốt | Suy gia tốc từ `velocity` (vi phân 10 Hz) |
| Xe đi ngược chiều | ✅ Khá | So heading tác nhân với hướng centerline của lane chứa nó |
| Người đi bộ băng ngang | ✅ Tốt | Có pedestrian và polygon `pedestrian_crossings` |
| Đèn tín hiệu (C6) | ❌ | Motion dataset không có trạng thái đèn |
| Kích thước (C3) | ❌ | **Không có length/width**; phải gán kích thước mặc định theo `object_type` |
| Nhãn tình huống (C7) | ❌ | Không có. Benchmark RefAV/Scenario Mining dùng AV2 *Sensor*, không phải Motion. Cần tự gán nhãn tập đánh giá |
| Chuyển sang OpenSCENARIO | ✅ | Ego + tác nhân được replay bằng `FollowTrajectory`/`WorldPosition`; lane JSON cần converter riêng sang OpenDRIVE nếu muốn dùng `LanePosition` |

**Hạn chế:** mỗi scenario chỉ dài 11 s, nên tình huống kéo dài hơn sẽ bị cắt. Dataset không có kích thước vật thể và không có đèn. Giấy phép là CC BY-NC-SA 4.0 (phi thương mại).

---

### 2.2 SinD (Signalized Intersection Dataset)

**Mục đích gốc:** dataset **drone** tại **giao lộ có đèn** ở Trung Quốc, phục vụ nghiên cứu tương tác đa tác nhân, hành vi vi phạm đèn và đánh giá an toàn **SOTIF**. SinD 2.0 bổ sung nhãn rủi ro ngữ nghĩa và một toolchain mô phỏng.

**Dữ liệu trên máy:** repo GitHub đầy đủ cùng **4 bản ghi mẫu** (Tianjin, Chongqing, Changchun, Xi'an), khoảng 256 MB CSV. Bản đầy đủ phải gửi email xin quyền truy cập.

**Cấu trúc:**
```
SinD/
├── Data/<City>/
│   ├── <map>.osm, <map>.png                 # bản đồ Lanelet2 + ảnh nền
│   └── <recording>/
│       ├── Veh_smoothed_tracks.csv          # xe (car/truck/bus/motorcycle/bicycle/tricycle)
│       ├── Ped_smoothed_tracks.csv          # người đi bộ
│       ├── Traffic_Lights.csv | TrafficLight_*.csv   # pha đèn theo frame
│       ├── Veh_tracks_meta.csv, Ped_tracks_meta.csv, recording_metas.csv  # (chỉ Tianjin)
├── datasets/SinD_dataset/
│   ├── Lanelet_maps_SinD/*.osm              # 6 bản đồ Lanelet2 (cc, cqIR, cqNR, cqR, tj, xasl)
│   ├── output_json/*_map.json               # bản đồ đã xử lý
│   └── Semantic_labels/{scenarios_sample.json, schema.json}   # nhãn rủi ro ngữ nghĩa
├── Simulation_test_toolchain/               # chạy kiểm thử closed-loop (Risk-IDM, diffuser policy)
├── SIND-Vis-tool/                           # trực quan hóa
└── src/trajdata/                            # loader trajdata có module sind
```

`Veh_smoothed_tracks.csv`:

| Cột | Ý nghĩa |
|---|---|
| `track_id`, `frame_id`, `timestamp_ms` | ID và thời gian (100,1 ms/bước ≈ **10 Hz**) |
| `agent_type` | car, truck, bus, motorcycle, bicycle, tricycle |
| `x`, `y` | mét, hệ tọa độ cục bộ của giao lộ |
| `vx`, `vy`, `ax`, `ay` | vận tốc, gia tốc |
| `yaw_rad`, `heading_rad` | hướng |
| `length`, `width` | **kích thước** |
| `v_lon`, `v_lat`, `a_lon`, `a_lat` | thành phần dọc/ngang theo thân xe |

`Ped_smoothed_tracks.csv` gồm `track_id` (dạng `P1`…), `frame_id`, `timestamp_ms`, `agent_type`, `x`, `y`, `vx`, `vy`, `ax`, `ay`.

`Veh_tracks_meta.csv` (Tianjin) gồm `trackId`, `initialFrame`, `finalFrame`, `width`, `length`, `class`, **`CrossType`** (StraightCross / LeftTurn / RightTurn / Others) và **`Signal_Violation_Behavior`** (No violation / red-light running / yellow-light running).

Bảng đèn tín hiệu ghi theo `RawFrameID`, `timestamp(ms)` và một cột cho mỗi đèn. Giá trị gặp được là 0/1/3, nhiều khả năng ứng với đỏ/xanh/vàng (cần đối chiếu `Format.md`). Bản ghi Chongqing có thêm **đèn người đi bộ**.

**Thống kê thực đo:**

| Bản ghi | Thời lượng | Track xe | Track người đi bộ | Thành phần xe |
|---|---|---|---|---|
| Tianjin 8_2_1 | 1.202 s | 611 | 66 | car 268, motorcycle 171, bicycle 131, tricycle 33, bus 4, truck 4 |
| Changchun 507_009 | 1.541 s | 1.362 | 49 | car 1.175, motorcycle 96, truck 70, bicycle 14, tricycle 7 |
| Chongqing 6_22_NR_1 | 1.161 s | 190 | 40 | car 147, motorcycle 34, truck 5, tricycle 4 |
| Xi'an 412_m1 | 911 s | 423 | 16 | car 357, bicycle 40, motorcycle 16, tricycle 5, truck 3, bus 2 |

- Tianjin meta: **101 xe vượt đèn đỏ, 15 xe vượt đèn vàng** trên 611 xe. CrossType gồm StraightCross 282, RightTurn 160, LeftTurn 141, Others 28.
- Nhãn ngữ nghĩa mẫu (`scenarios_sample.json`, schema v1.0) có **68 scenario**: `visual_shielding` 24 (bị che khuất tầm nhìn: ego / vật che / vật bị che), `narrow_feasible_area` 24 (vùng khả dụng hẹp), `high_risk_mprttc` 20 (MPrTTC thấp: ego / challenger). Mỗi nhãn có `time_window` (frame bắt đầu/kết thúc), `agents` và các giá trị định lượng. **Lưu ý:** phần lớn nhãn trỏ tới bản ghi *không* có trong mẫu; chỉ khoảng 4 nhãn khớp với bản ghi đang có (`cqNR_6_22_NR_1`, `xasl_xian_412_m1`).

**Mức tương đồng với ScenarioMiner:**

| Tình huống / yêu cầu | Khả năng | Ghi chú |
|---|---|---|
| Phanh gấp | ✅ Tốt | Có `a_lon` |
| Người đi bộ băng ngang | ✅ Tốt | Có ped track, crosswalk trong Lanelet2 và đèn người đi bộ (Chongqing) |
| Vượt đèn đỏ / xung đột rẽ trái | ✅ **Rất tốt** | Có pha đèn kèm nhãn `Signal_Violation_Behavior` làm **ground truth** |
| Cut-in | ⚠️ Hạn chế | Ở giao lộ ít khi có đổi làn; có Lanelet2 để thử nghiệm |
| Xe đi ngược chiều | ⚠️ Khá | So hướng với lanelet; xe máy/xe đạp đi ngược chiều thường gặp |
| Ego (C4) | ⚠️ | Drone nên **không có ego thật**; phải chọn ego giả (vd. xe có tương tác, như `ego_id` trong nhãn ngữ nghĩa) |
| Nhãn để đo P/R (C7) | ✅ | Nhãn vi phạm đèn, CrossType, nhãn rủi ro ngữ nghĩa |
| Chuyển sang OpenSCENARIO | ✅ | Có kích thước, heading, 10 Hz; Lanelet2 → OpenDRIVE cần converter (vd. qua CommonRoad Scenario Designer, cần kiểm chứng) |

**Hạn chế:** mẫu chỉ có 4 bản ghi, và chỉ Tianjin có file meta đầy đủ. Góc nhìn drone có vùng quan sát giới hạn quanh giao lộ. File `LICENSE` của repo là CC0 1.0, còn code có `LICENSE_CODE` riêng. Điều khoản của bản đầy đủ cần kiểm tra khi được cấp.

---

### 2.3 Waymo Open Motion Dataset (Scenario proto)

**Mục đích gốc:** benchmark **dự đoán chuyển động** và **dự đoán tương tác** từ log on-board của Waymo. Bản đầy đủ có hơn 100 nghìn segment, có bản đồ 3D vector và trạng thái đèn theo lane.

**Dữ liệu trên máy:** `Waymo/scenario/`
- `testing/`: 75 shard hoàn chỉnh trên tổng 150 (14,8 GB) và **3 file `.gstmp` tải dở** (0,5 GB).
- `testing_interactive/`: 39 shard hoàn chỉnh (7,5 GB) và **8 file `.gstmp` tải dở** (1,5 GB).
- Khoảng 285 scenario/shard, nên tổng số là ≈ 21.700 (testing) và ≈ 11.000 (interactive).

**Cấu trúc:** TFRecord, mỗi record là một protobuf `Scenario`:

| Trường | Ý nghĩa |
|---|---|
| `scenario_id`, `timestamps_seconds`, `current_time_index` | Định danh và trục thời gian |
| `tracks[]`: `id`, `object_type` (vehicle/pedestrian/cyclist/other), `states[]` | Mỗi state gồm `center_x/y/z`, **`length/width/height`**, `heading`, `velocity_x/y`, `valid` |
| `sdc_track_index` | **Ego (self-driving car)** |
| `objects_of_interest`, `tracks_to_predict` | Tác nhân tương tác / cần dự đoán |
| `dynamic_map_states[]` | **Trạng thái đèn theo lane** tại từng timestep |
| `map_features[]` | lane, road_line, road_edge, stop_sign, crosswalk, speed_bump, driveway |

**Thống kê thực đo** (giải mã protobuf trực tiếp trên 120 scenario/split):
- **`n_steps` = 11, `current_time_index` = 10 ở 100% scenario**, tức chỉ có 1,1 s lịch sử. Toàn bộ tương lai bị ẩn do đây là split dùng để chấm điểm.
- Testing: vehicle 6.900, pedestrian 793, cyclist 37 track (trung vị 50 track/scenario); interactive: trung vị 62,5 track, `objects_of_interest` trung vị 2.
- Map rất đầy đủ (lane, crosswalk, stop sign, speed bump…), luôn có `sdc_track_index`.

**Mức tương đồng với ScenarioMiner:**

| Yêu cầu | Đánh giá |
|---|---|
| Schema | ✅ **Tốt nhất trong các dataset**: có ego + kích thước 3D + đèn tín hiệu + map vector |
| Dữ liệu đang có | ❌ **Không dùng được để khai thác tình huống**: 1,1 s không đủ để thấy cut-in, phanh gấp hay người đi bộ băng ngang trọn vẹn, cũng không đo được sai số replay |
| Việc cần làm | Tải split **`validation`** (9,1 s, có tương lai) hoặc **`training_20s`** (khoảng 20 s, phù hợp nhất cho mining). Xóa các file `.gstmp` tải dở |
| Đọc dữ liệu | Không cần `waymo_open_dataset`: có thể đọc TFRecord và giải mã protobuf thủ công (đã làm trong phân tích này), hoặc cài `waymo-open-dataset` trên Python ≤ 3.11 |

**Hạn chế:** chỉ có 3 lớp tác nhân (không tách xe máy). Giấy phép Waymo Dataset License là phi thương mại.

---

### 2.4 AMIT-SI (Motorcycle-dominated mixed traffic, Signalized Intersection)

**Mục đích gốc:** dataset quỹ đạo **UAV độ phân giải cao** cho **giao thông hỗn hợp có xe máy chiếm ưu thế**, phần 1 là giao lộ có đèn ở Đài Loan (NYCU Dataverse, CC BY-NC 4.0). Bản đầy đủ có 6 giao lộ (A01–A06).

**Dữ liệu trên máy:** chỉ **A01** (giao lộ Zhongxiao Rd × Zhongzheng Rd, Tainan), gồm 4 video (A01-01…04, ghi ngày 04/07/2023), khoảng 172 MB.

**Cấu trúc:**
```
AMIT/A01/
├── A01-0X_TRJ.csv           # quỹ đạo
├── A01-0X_signal.csv        # pha đèn theo hướng & làn rẽ
├── A01-0X_linemarking.csv   # vạch dừng (stopline) 4 hướng A–D
├── A01-0X_background.jpg    # ảnh nền
├── A01_linemarking.jpg
└── A01_metadata.docx        # vị trí, drone, độ cao 120 m, 29,97 fps, cấu hình làn, giới hạn 50 km/h, GSD ~0,079 m/px
```

`*_TRJ.csv`:

| Cột | Ý nghĩa |
|---|---|
| `Timestep`, `Frame` | 0,1 s/bước (**10 Hz**) |
| `Vehicle ID` | ID tác nhân |
| `Front X/Y`, `Rear X/Y` | Tọa độ mét (cục bộ, khoảng 0–155 × 0–86 m) của **điểm đầu và đuôi xe**, từ đó suy ra heading |
| `Length`, `Width` | **Kích thước** (m) |
| `Speed`, `Acceleration` | m/s, m/s² (suy luận: p99 tốc độ ≈ 12 m/s, phù hợp giới hạn 50 km/h) |
| `intersection in` / `intersection out` | Nhánh vào/ra: `AI`…`DI` = vào từ A–D, `AO`…`DO` = ra về A–D, `AB`/`BC`/`CD`/`DA` (nhiều khả năng là đi giữa hai nhánh kề, chưa xác nhận), `X` = không đi qua giao lộ |
| `class` | Xem bảng dưới |

Mã `class` không có trong metadata đi kèm. Bảng dưới là **suy luận từ kích thước và tốc độ thực đo** (A01-03); cần đối chiếu file "Data format v1.3" trên Dataverse:

| Mã | Số track | L × W trung vị | v95 | Suy luận |
|---|---|---|---|---|
| `m` | 1.469 | 2,11 × 0,96 m | 10,5 m/s | xe máy |
| `c` | 535 | 4,82 × 2,16 m | 8,7 m/s | ô tô |
| `p` | 355 | 0,96 × 0,94 m | 2,0 m/s | người đi bộ |
| `t` | 103 | 4,71 × 2,27 m | 7,9 m/s | chưa rõ: kích thước giống ô tô (taxi? xe tải nhẹ?) |
| `u` | 17 | 1,96 × 0,98 m | 5,1 m/s | chưa rõ (xe đạp?) |
| `b` | 1–3 | 11,05 × 3,19 m | — | bus |
| `h` | 1 | — | — | chưa rõ |

`*_signal.csv` gồm `Timestep`, `Duration` và 12 cột `AL, AT, AR, …, DL, DT, DR` (hướng A–D × Left/Through/Right) với giá trị r/g/y. Đây là **đèn theo từng hướng rẽ**, rất phù hợp để phát hiện vượt đèn đỏ.

**Thống kê thực đo (4 video, khoảng 77 phút):**

| Video | Thời lượng | Track | Xe máy (m) | Ô tô (c) | Người đi bộ (p) |
|---|---|---|---|---|---|
| A01-01 | 1.200 s | 1.597 | 959 | 386 | 90 |
| A01-02 | 952 s | 1.373 | 816 | 346 | 146 |
| A01-03 | 1.252 s | 2.482 | 1.469 | 535 | 355 |
| A01-04 | 1.249 s | 2.486 | 1.518 | 598 | 275 |

Gia tốc p1/p99 nằm trong khoảng −4,9 đến +5,1 m/s², đủ biên độ để bắt các ca phanh gấp.

**Mức tương đồng với ScenarioMiner:**

| Tình huống / yêu cầu | Khả năng | Ghi chú |
|---|---|---|
| Phanh gấp | ✅ | Có `Acceleration` |
| Vượt đèn đỏ, xung đột rẽ trái | ✅ Tốt | Pha đèn theo hướng rẽ kết hợp `intersection in/out` cho biết hướng di chuyển |
| Người đi bộ băng ngang | ⚠️ | Có class `p`, nhưng **không có polygon crosswalk**; phải vẽ tay từ `background.jpg` |
| Cut-in / chen ngang xe máy | ⚠️ | Không có bản đồ làn, chỉ có stopline; phải dùng heuristic khoảng cách ngang/tương đối |
| Ngược chiều | ⚠️ | So heading với hướng nhánh in/out |
| Ego (C4) / nhãn (C7) | ❌ | Drone, không có ego; không có nhãn tình huống |
| Bối cảnh Việt Nam | ✅ **Gần nhất** | Xe máy chiếm khoảng 60% track, giao thông hỗn hợp |

**Hạn chế:** mới có 1/6 giao lộ. Mã class và mã nhánh chưa được tài liệu hóa trong bộ đã tải. Không có OpenDRIVE nên phải tự dựng đường. Giấy phép CC BY-NC 4.0.

---

### 2.5 CityArtery

**Mục đích gốc:** dataset UAV về **tuyến trục đô thị dài khoảng 1 km với 2–3 giao lộ có đèn** ở Đông Quan, Trung Quốc (04–07/06/2024, 3 drone DJI Mini4Pro, CC BY 4.0, Southeast University), phục vụ nghiên cứu luồng giao thông trên trục và ảnh hưởng của chu kỳ đèn.

**Dữ liệu trên máy:** khoảng 123 MB.
```
CityArtery/CityArtery/Dataset/
├── Intersection_trajectory/Intersection{1,2,3}/{afternoon,evening}/IntersectionN_K.csv
├── Processed Data/ssh_data_2024060{4,5}_K.csv        # 5 file
└── Signal Timing Records.xlsx                       # phase plan theo khung giờ (sáng/thấp điểm/chiều)
```

**Định dạng 1: `Intersection_trajectory`** (dạng xuất của phần mềm phân tích video drone). Mỗi dòng là **một track**, phân tách bằng `;`, số thập phân dùng dấu `,`:
`Track ID; Type; Entry Gate; Entry Time; Exit Gate; Exit Time; Traveled Dist.; Avg. Speed; Trajectory(x; y; Speed[km/h]; Tan.Acc; Lat.Acc; Time; ...lặp lại)`. Tọa độ x/y theo kiểu **UTM** (≈ 797.1xx; 2.541.7xx).

**Định dạng 2: `Processed Data`** (long-table, phân tách bằng `,`): `Track ID, Type, …, x_sumo, y_sumo, Speed [km/h], Tan. Acc., Lat. Acc., Time [s], x [px], y [px], Time [s]-new, Track ID-new, vedio-id, lane_id`. Có **tọa độ hệ SUMO** và **`lane_id`** (40–42 lane/file), có thể đã được chuẩn bị cho mô phỏng SUMO. Nghĩa của các cột này chưa được tài liệu hóa trên trang dataset.

**Thống kê thực đo:**
- **Tần số lấy mẫu ≈ 1 Hz** (`Time` = 0; 1,001; 2,002…) ở mọi file Intersection_trajectory và 4/5 file Processed. Riêng `ssh_data_20240604_2.csv` có bước khoảng 0,067 s (~15 Hz) ở đầu file, tức không đồng nhất.
- Mỗi file evening có khoảng 815–925 track, mỗi file Processed có 1.145–2.044 track; loại phương tiện gồm Car, Medium/Heavy Vehicle, Bus, Motorcycle, Bicycle, Pedestrian, Tuk-Tuk.
- Tổng track trong 5 file Processed là 7.850.

**Vấn đề chất lượng phát hiện được:**
1. **File trùng lặp:** `IntersectionN_1…5.csv` (evening) **giống hệt nhau từng byte (cùng MD5)** giữa Intersection1, 2 và 3; `Intersection2_6.csv` ≡ `Intersection3_6.csv`. Thực chất chỉ có khoảng 6 file khác nhau chứ không phải 18. Lỗi này có thể nằm ở dữ liệu gốc hoặc do khâu tải/chép, cần tải lại để kiểm tra.
2. **File hỏng:** `Intersection1/afternoon/Intersection1_6.csv` (58 KB) dùng `,` vừa làm dấu phân tách vừa làm dấu thập phân nên **không parse được**, và có dấu hiệu bị cắt cụt.
3. **Giá trị ngoại lai:** `Intersection2_6.csv` có 216/501 track với quãng đường > 2 km và 222 track có tốc độ trung bình > 150 km/h (tối đa khoảng 3,9 triệu km/h). `Intersection1_3.csv` cũng có 20 track > 150 km/h.

**Mức tương đồng với ScenarioMiner:**

| Yêu cầu | Đánh giá |
|---|---|
| Tần số (C2) | ❌ **~1 Hz là quá thưa** để phát hiện phanh gấp/cut-in và đo sai số replay |
| Kích thước (C3), ego (C4) | ❌ Không có |
| Bản đồ / làn | ⚠️ Có `lane_id` và tọa độ SUMO trong Processed Data, nhưng không kèm file mạng lưới đường |
| Đèn | ⚠️ Chỉ có phase plan tĩnh theo khung giờ, không đồng bộ theo frame |
| Giá trị | Nghiên cứu luồng trên trục và ảnh hưởng chu kỳ đèn; ít phù hợp với mining ở mức micro |

---

### 2.6 Vehicle_Tracking (Zenodo: AICC22-Custom, VNTraffic)

**Mục đích gốc:** dataset **phát hiện & theo vết đa đối tượng (MOT)** trên video giao thông. VNTraffic là video giao thông Việt Nam.

**Dữ liệu trên máy:** khoảng 39 MB.
```
Vehicle_Tracking/{AICC22-Custom,VNTraffic}/
├── *_Original-video.mp4        # video gốc
├── *_GroundTruth-video.mp4     # video có vẽ GT
├── *_GroundTruth.txt           # MOT format
└── *_GroundTruth.json          # {track_id: {frames: [đường dẫn ảnh], boxes: [[x,y,w,h], ...]}}
```

`*_GroundTruth.txt` theo định dạng **MOTChallenge**: `frame, id, x, y, w, h, conf(=1), -1, -1, -1`, đơn vị **pixel**.

**Thống kê thực đo:**

| Bộ | Video | Frame có GT | Số ID | Box (dòng) | bbox w×h trung vị |
|---|---|---|---|---|---|
| AICC22-Custom | 1280×720, 10 fps, 200 frame (20 s) | 198 | 21 | 1.185 | 68×57 px |
| VNTraffic | 1920×1080, 30 fps, 510 frame (17 s) | 501 | 85 | 16.036 | 88×76 px |

**Mức tương đồng với ScenarioMiner:** ❌ **Thấp nếu dùng trực tiếp.** Dữ liệu chỉ có toạ độ pixel, không có hiệu chuẩn camera/homography, không có class (cột class = −1), bản đồ hay ego, và độ dài chỉ khoảng 20 s. Chỉ hữu ích cho **nhánh perception** (nâng cao: *video → tracker → quỹ đạo*) hoặc minh họa cho bối cảnh Việt Nam. Video có thể chứa **biển số và khuôn mặt (PII)**, nên phải làm mờ trước khi đưa vào web app.

---

## 3. Ma trận so sánh

| Tiêu chí | AV2 Motion | SinD | Waymo (đã tải) | Waymo (val/20s) | AMIT | CityArtery | Vehicle_Tracking |
|---|---|---|---|---|---|---|---|
| Góc nhìn | On-board | Drone | On-board | On-board | Drone | Drone | Camera cố định |
| C1 Tọa độ mét | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ (UTM/SUMO) | ❌ pixel |
| C2 ≥10 Hz | ✅ 10 Hz | ✅ 10 Hz | ✅ 10 Hz | ✅ 10 Hz | ✅ 10 Hz | ❌ ~1 Hz | 10/30 fps (pixel) |
| Độ dài liên tục | 11 s | 15–26 phút | **1,1 s** | 9,1 s / ~20 s | 16–21 phút | ~5 phút | ~20 s |
| C3 Kích thước | ❌ | ✅ | ✅ (3D) | ✅ (3D) | ✅ | ❌ | bbox pixel |
| C4 Ego | ✅ `AV` | ❌ (ego giả) | ✅ SDC | ✅ SDC | ❌ | ❌ | ❌ |
| C5 Bản đồ làn | ✅ vector | ✅ Lanelet2 | ✅ vector | ✅ vector | ⚠️ stopline | ⚠️ lane_id | ❌ |
| C6 Đèn tín hiệu | ❌ | ✅ theo frame | ✅ theo lane | ✅ theo lane | ✅ theo hướng rẽ | ⚠️ phase plan | ❌ |
| C7 Nhãn tình huống | ❌ | ✅ vi phạm đèn + rủi ro | ⚠️ objects_of_interest | ⚠️ | ❌ | ❌ | ❌ |
| C8 Xe máy / VRU | ⚠️ ít | ✅ | ⚠️ không có xe máy | ⚠️ | ✅✅ | ✅ | ✅ (không class) |
| Cut-in | ✅ | ⚠️ | ❌ | ✅ | ⚠️ | ❌ | ❌ |
| Phanh gấp | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ | ❌ |
| Ngược chiều | ✅ | ⚠️ | ❌ | ✅ | ⚠️ | ❌ | ❌ |
| Người đi bộ băng ngang | ✅ | ✅ | ❌ | ✅ | ⚠️ | ⚠️ | ❌ |
| Vượt đèn đỏ | ❌ | ✅✅ | ❌ | ✅ | ✅ | ⚠️ | ❌ |
| Giấy phép | CC BY-NC-SA 4.0 | CC0 (repo) / theo yêu cầu | Waymo (NC) | Waymo (NC) | CC BY-NC 4.0 | CC BY 4.0 | chưa kiểm tra |

---

## 4. Ánh xạ sang schema chung (Canonical Track IR)

Để pipeline phát hiện tình huống không phụ thuộc dataset, nên chuẩn hóa mọi nguồn về một bảng track chung: `source, log_id, track_id, is_ego, agent_type, t [s], x [m], y [m], yaw [rad], vx, vy [m/s], ax [m/s²], length, width [m]`, cộng với map và đèn tách riêng.

| Trường IR | AV2 Motion | SinD | Waymo | AMIT | CityArtery (Processed) |
|---|---|---|---|---|---|
| log_id | `scenario_id` | thư mục recording | `scenario_id` | tên file video | file + `vedio-id` |
| track_id | `track_id` | `track_id` | `tracks[].id` | `Vehicle ID` | `Track ID-new` |
| is_ego | `track_id=="AV"` | chọn theo luật | `sdc_track_index` | chọn theo luật | chọn theo luật |
| agent_type | `object_type` | `agent_type` | `object_type` | `class` (c/m/p/…) | `Type` |
| t | `timestep × 0,1` | `timestamp_ms / 1000` | `timestamps_seconds` | `Timestep` | `Time [s]` |
| x, y | `position_x/y` | `x`, `y` | `center_x/y` | trung điểm `Front`/`Rear` | `x_sumo`, `y_sumo` |
| yaw | `heading` | `heading_rad` (xe) / tính từ v (người) | `heading` | `atan2(Front − Rear)` | tính từ vị trí |
| vx, vy | `velocity_x/y` | `vx`, `vy` | `velocity_x/y` | `Speed` × hướng | `Speed`/3,6 × hướng |
| ax | vi phân | `a_lon` | vi phân | `Acceleration` | `Tan. Acc.` |
| length, width | **mặc định theo type** | `length`, `width` | `length`, `width` | `Length`, `Width` | mặc định theo type |
| valid | luôn có (theo dòng) | luôn có | `valid` | luôn có | luôn có |
| Map | lane JSON | Lanelet2 `.osm` | `map_features` | stopline CSV + ảnh | — |
| Đèn | — | Traffic_Lights CSV | `dynamic_map_states` | signal CSV | xlsx (tĩnh) |

---

## 5. Đề xuất sử dụng & việc cần làm tiếp

**Phân vai dataset:**
1. **AV2 Motion (P0, nguồn chính):** xây detector theo luật cho 4 loại tình huống (cut-in, phanh gấp, ngược chiều, người đi bộ băng ngang). Gán nhãn tay một tập đánh giá (vd. 300–500 scenario) để đo P/R. Xuất `.xosc` dùng `FollowTrajectory` để đo sai số tái hiện (ADE/FDE) trong esmini.
2. **SinD (P0, nguồn nhãn):** dùng `Signal_Violation_Behavior`, `CrossType` và nhãn ngữ nghĩa làm ground truth để **đo P/R thật** cho detector vượt đèn đỏ / rẽ trái / người đi bộ. Đồng thời đây là ca kiểm thử đầu tiên cho bước chuyển Lanelet2 → OpenDRIVE.
3. **Waymo (P1):** tải **`validation`** hoặc **`training_20s`** (vài shard là đủ) để kiểm tra tổng quát hóa của detector trên một nguồn on-board khác, có cả đèn và kích thước 3D.
4. **AMIT (P1):** kiểm tra độ bền vững trên giao thông **xe máy chiếm ưu thế**: chen ngang xe máy, vượt đèn đỏ theo hướng rẽ.
5. **CityArtery, Vehicle_Tracking (P2):** chỉ dùng sau khi làm sạch, hoặc cho nhánh perception.

**Việc cần làm với dữ liệu hiện có:**
- [ ] **Waymo:** xóa 11 file `*.gstmp` tải dở. Tải split có tương lai (`validation` hoặc `training_20s`). Có thể giữ hoặc xóa split `testing*` (khoảng 22 GB) vì gần như không dùng được cho mining.
- [ ] **CityArtery:** tải lại từ Mendeley để kiểm tra các file trùng lặp/hỏng. Nếu dữ liệu gốc vốn như vậy, ghi nhận và loại các file trùng.
- [ ] **AMIT:** tải "Data format v1.3" và "Data description v1.3" từ Dataverse để xác nhận mã `class` (`t`, `u`, `h`) và mã nhánh (`AB`, `BC`, …). Cân nhắc tải thêm A02–A06.
- [ ] **SinD:** gửi yêu cầu bản đầy đủ để có thêm bản ghi khớp với nhãn ngữ nghĩa (hiện chỉ khoảng 4/68 nhãn khớp với dữ liệu mẫu) và có meta cho mọi bản ghi.
- [ ] **AV2:** gán kích thước mặc định theo `object_type`. Viết converter lane JSON → OpenDRIVE, hoặc bắt đầu bằng replay theo `WorldPosition` (cần kiểm chứng trên esmini).
- [ ] Viết loader chung cho từng dataset theo schema IR ở mục 4, lưu dưới dạng Parquet để pipeline phía sau dùng chung.

---

### Phụ lục: phương pháp

- Mọi thống kê được tính bằng script Python (pandas/pyarrow) chạy trên toàn bộ file đã tải. Riêng Waymo được lấy mẫu 120 scenario/split bằng cách đọc TFRecord và giải mã protobuf trực tiếp, không dùng thư viện `waymo_open_dataset`.
- Phần trùng lặp của CityArtery được kiểm tra bằng MD5.
- Ý nghĩa mã class của AMIT là **suy luận** từ kích thước/tốc độ, chưa phải định nghĩa chính thức.
- Nguồn tham khảo: [AV2 Motion guide](https://argoverse.github.io/user-guide/datasets/motion_forecasting.html) · [Waymo Motion](https://waymo.com/open/data/motion/) · [SinD repo](https://github.com/SOTIF-AVLab/SinD) · [AMIT-SI Dataverse](https://dataverse.lib.nycu.edu.tw/dataset.xhtml?persistentId=doi:10.57770/2SFJ2G) · [CityArtery (Mendeley)](https://data.mendeley.com/datasets/ftzzmh2cmt) · [Vehicle Tracking Dataset (Zenodo)](https://zenodo.org/records/18195750)
