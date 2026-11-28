# Logic rule-based: Cut-in, Hard braking, Pedestrian crossing

Code: `scenario_probe/detectors.py` (workspace d:\TestDatasets). Cập nhật 2026-11-26.
Detector của ScenarioMiner (D:\P-055, `pipeline_core/detect.py`) là bản khác, dựa trên làn, không mô tả ở đây.

## Đầu vào chung

- **Dữ liệu**: quỹ đạo đã qua QA (`qa.clean_log`), 10 Hz. Vị trí, tốc độ `v`, gia tốc dọc `a_lon` và hướng `yaw` đã làm mượt bằng Savitzky–Golay.
- **Xe chủ thể**: bất kỳ xe cơ giới nào (car, truck, bus, motorcycle, tricycle), không chỉ ego. Người đi bộ không bao giờ là xe chủ thể.
- **Cờ của QA**:
  - `ok = False` đánh dấu frame có gia tốc hoặc tốc độ quay đầu bất thường; frame này không dùng để kích hoạt sự kiện.
  - `edge` là 1 s đầu và 1 s cuối mỗi track.
  - `parked` là xe không bao giờ chạy quá 1 m/s.
- **Kết quả**: mỗi sự kiện có `subject`, `other`, `f_start`, `f_key`, `f_end`, cùng các đại lượng đo được.

---

## 1. Hard braking: xe phanh gấp

**Điều kiện**, tất cả phải thoả:

| # | Điều kiện | Ngưỡng |
|---|---|---|
| 1 | Gia tốc dọc | `a_lon ≤ −3 m/s²`, chỉ tính frame `ok` và không thuộc `edge` |
| 2 | Thời lượng | ≥ 5 frame (0,5 s); các đoạn cách nhau ≤ 0,5 s được gộp làm một |
| 3 | Tốc độ lúc bắt đầu | `v₀ ≥ 4 m/s` |
| 4 | Tốc độ giảm thật | `v₀ − v(kết thúc + 0,5 s) ≥ 2 m/s` |
| 5 | Xác nhận không qua đạo hàm | Tốc độ trung bình tính từ quãng đường 1 s trước khi phanh, trừ tốc độ 1 s sau khi phanh xong, phải ≥ 2 m/s (cần ít nhất 0,5 s dữ liệu mỗi phía) |

Điều kiện 5 có để loại các ca "phanh ảo" do nhiễu khi lấy đạo hàm vị trí.

**Xe phía sau** (dùng khi muốn đặt ego ở xe sau): tại lúc bắt đầu phanh, tìm xe cơ giới gần nhất phía sau thoả:
- khoảng hở > 0 và nằm trong 40 m;
- lệch ngang `|lat| < 1,5 m`;
- lệch hướng < 30°.

Kết quả ghi `gap_m` và `thw_s`.

**Trường xuất**: `v_start`, `v_end`, `a_min`, `dv`, `f_key` (frame có gia tốc nhỏ nhất), `other`, `gap_m`, `thw_s`.

---

## 2. Cut-in: xe khác chen hoặc cắt qua trước đầu xe chủ thể

Định nghĩa theo quyết định 2026-11-26: **không cần làn, góc bất kỳ**. Một xe khác đi từ ngoài vào **đường đi thực tế** phía trước xe chủ thể, ở khoảng cách sát.

**Hệ toạ độ**: `s` (dọc) và `d` (ngang) đo theo **quỹ đạo thật của xe chủ thể**, nối thêm một đoạn thẳng 80 m theo hướng cuối. Nhờ vậy đường cong và vòng xuyến vẫn tính đúng.

Ký hiệu dùng trong bảng:
- `hw` = nửa tổng bề rộng hai xe;
- `d_in` = `hw − bề rộng xe hẹp hơn / 3`;
- `gap` = khoảng hở dọc giữa đuôi xe này và đầu xe kia.

**Bước 1. Xe khác đi vào đường đi**

| # | Điều kiện | Ngưỡng |
|---|---|---|
| 1 | Trước đó ở ngoài đường đi, bên cạnh hoặc phía trước | `|d| ≥ hw + 0,3 m` |
| 2 | Trong vòng ≤ 4 s thì vào đường đi | `|d| ≤ d_in` (thân hai xe chồng ngang ≥ 1/3 xe hẹp hơn) và `gap ≥ 0` |
| 3 | Đã thực sự dịch ngang | Từ điểm xa nhất về điểm vào ≥ `max(1 m; 0,8 × hw)`, khoảng 1,5 m với ô tô–ô tô và 1 m với xe máy–xe máy |
| 4 | Sát | `THW = gap / v_chủ thể ≤ 2 s` lúc vào |
| 5 | Xe chủ thể đang chạy | `v ≥ 2 m/s` |

**Bước 2. Phân loại theo việc xe kia làm tiếp, trong 3 s sau khi vào**

| `cut_type` | Điều kiện |
|---|---|
| `merge` | Ở trong đường đi, phía trước, lệch hướng ≤ 20°, liên tục ≥ 1 s (chen làn, nhập dòng, nhập vòng xuyến) |
| `cross` | Đi xuyên sang phía bên kia đường đi (cắt chéo hoặc vuông góc) |
| `enter` | Ở trong đường đi ≥ 0,5 s rồi ra lại cùng phía (tạt đầu) |
| (loại) | Chỉ chạm thoáng qua dưới 0,5 s |

**Bước 3. Quy kết: chính xe kia chen vào, không phải xe chủ thể tự lấn sang.** Ca nào vi phạm một trong ba điều kiện sau thì bị loại:

1. Xe chủ thể phải **giữ quỹ đạo** từ 2 s trước khi xe kia tiếp cận đến 1 s sau khi vào: đường đi của nó khớp một cung tròn hoặc đường thẳng với sai lệch ≤ 0,8 m. Xe chạy vòng đều trong vòng xuyến vẫn đạt; xe bắt đầu rẽ hoặc đổi làn thì không.
2. Xe chủ thể **không đổi hướng nhiều hơn** xe kia quá 10°. Điều kiện này loại ca xe chủ thể rẽ, hoặc ra khỏi vòng xuyến, rồi đi vào sau một xe đang chạy thẳng.
3. Xe chủ thể **không tự dịch ngang** về phía xe kia quá 1 m và quá mức xe kia tự dịch thêm 0,5 m (mỗi xe đo trong hệ toạ độ của chính nó). Điều kiện này loại ca xe chủ thể đổi làn sang làn của xe kia.

**Ghi chú**: mỗi cặp xe chỉ lấy 1 ca cho mỗi lần tiếp cận.

**Trường xuất**: `cut_type`, `gap_m`, `thw_s`, `ttc_min_s`, `from_side`, `lateral_move_m`, `entry_angle_deg` (nhỏ nghĩa là đổi làn, lớn nghĩa là nhập dòng hoặc cắt ngang), `subject_turn_deg`, `subject_lat_toward_m`.

---

## 3. Pedestrian crossing: người đi bộ tạt qua trước đầu xe

Định nghĩa: **người đi bộ cắt qua đường đi thực tế của xe, trước khi xe tới**. Không gắn với vạch qua đường.

**Ứng viên**: cặp (xe cơ giới, người đi bộ) mà người đi bộ có lúc ở phía trước xe trong khoảng 0–45 m, lệch ngang ≤ 10 m. Mỗi cặp cho tối đa 1 ca, thuộc một trong hai nhóm.

**Nhóm `path_conflict`** (xe đang chạy): quỹ đạo người đi bộ **cắt** quỹ đạo thật của xe tại một điểm xung đột. Xét điểm cắt sớm nhất về phía người đi bộ, cần thoả:

| # | Điều kiện | Ngưỡng |
|---|---|---|
| 1 | Người đi qua điểm xung đột **trước**, xe tới sau | `0 < PET ≤ 4 s` |
| 2 | Cắt ngang thật | Góc giữa hai quỹ đạo ≥ 30° |
| 3 | Xe có mặt và hợp lệ lúc người đi qua | Frame xe ở thời điểm đó phải `ok` |
| 4 | Xe ở phía trước gần | Quãng đường dọc theo quỹ đạo xe tới điểm xung đột (trừ nửa thân xe) > 0 và ≤ 40 m |
| 5 | Người đi bộ thật sự di chuyển | `v ≥ 0,4 m/s` |
| 6 | Dữ liệu liên tục | Cả hai đoạn quỹ đạo chứa điểm cắt phải liên tục, không đứt frame |

**Nhóm `stopped_vehicle`**: xe đang dừng tạm, không phải xe đỗ. Chỉ xét khi không có `path_conflict`. Các điều kiện:
- xe có `v < 0,5 m/s`;
- người đi bộ đi qua đường tâm của xe, tức lệch ngang đổi dấu giữa hai frame liên tiếp;
- chỗ đi qua nằm trong 0–6 m trước mũi xe;
- trong 3 s trước đó, người đi bộ có lúc ở ngoài hành lang xe (`|lat| ≥ nửa bề rộng xe + 0,5 m`), tức là đi từ ngoài vào chứ không đứng sẵn trước mũi xe.

**Trường xuất**: `category` (`path_conflict` hoặc `stopped_vehicle`), `pet_s`, `crossing_angle_deg`, `gap_m`, `v_start` (tốc độ xe), `v_other` (tốc độ người đi bộ).

---

## Bảng ngưỡng (tên hằng trong code)

| Loại | Hằng số |
|---|---|
| Hard braking | `HB_A = −3 m/s²`, `HB_MIN = 5 frame`, `HB_V0 = 4 m/s`, `HB_DV = 2 m/s` |
| Cut-in | `CI_THW = 2 s`, `CI_LOOKBACK = 4 s`, `CI_OUT_M = 0,3 m`, `CI_IN_FRAC = 1/3`, `CI_MOVE = 1 m`, `CI_MOVE_FRAC = 0,8`, `CI_ALIGN = 20°`, `CI_AFTER = 1 s`, `CI_ENTER_MIN = 0,5 s`, `CI_POST = 3 s`, `CI_SUBJ_DEV = 0,8 m`, `CI_PRE = 2 s`, `CI_TURN_MARGIN = 10°`, `CI_SUBJ_TOW = 1 m`, `CI_ATTR_MARGIN = 0,5 m`, `CI_V_MIN = 2 m/s` |
| Pedestrian crossing | `PC_PET_MAX = 4 s`, `PC_ANGLE = 30°`, `PC_DMAX = 40 m`, `PC_LATSPD = 0,4 m/s`, `PC_STOP_AHEAD = 6 m`, `PC_MARGIN = 0,5 m` |

Cả ba loại mới là **ứng viên**: precision và recall chưa đo vì chưa có nhãn tay. Số lượng theo dataset xem `processed/dataset_stats.md`.
