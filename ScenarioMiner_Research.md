# ScenarioMiner – Research tổng hợp

**Cập nhật:** 20/11/2026 · **Phạm vi:** đối thủ, dataset, benchmark/metric và hướng phát triển.

## 1. Sản phẩm tương tự trên thị trường

> “Chưa làm rõ” nghĩa là tài liệu công khai chưa chứng minh/công bố đủ, không khẳng định sản phẩm không có chức năng đó.

| Sản phẩm | Đã làm được | Chưa làm rõ / cơ hội cho ScenarioMiner |
|---|---|---|
| **Foretellix – Foretify LogIQ** | Tìm scenario trong drive log bằng thư viện chuẩn hoặc định nghĩa riêng; phân rã hành vi; trích xuất tham số, KPI, pass/fail và coverage; phát hiện anomaly; hỗ trợ tái tạo scenario trong mô phỏng. Foretify Generate bổ sung sinh biến thể bằng constrained-random testing. | Giải pháp doanh nghiệp, gắn với hệ sinh thái Foretify. Tài liệu nhấn mạnh OpenSCENARIO DSL; cần xác minh workflow xuất/trao đổi `.xosc` XML với simulator cụ thể. Chưa có benchmark độc lập công khai đủ để so trực tiếp độ chính xác mining và replay fidelity. |
| **dSPACE – Traffic Virtualizer** | Xử lý trajectory/object list từ dữ liệu ghi nhận; tạo **replay scenario** và **logical scenario** có tham số; sinh road từ sensor data; hỗ trợ OpenSCENARIO/OpenDRIVE; phục vụ ADAS/AD V&V và SOTIF. | Công cụ thương mại trong hệ sinh thái dSPACE. Tài liệu công khai chưa mô tả đủ thuật toán và benchmark P/R, sai số replay theo từng loại scenario. ScenarioMiner có thể tạo kết quả thực nghiệm mở, tái lập được. |
| **MathWorks – Scenario Builder / RoadRunner** | Scenario Builder dùng AI trích xuất road network, actor trajectory và critical events từ GPS/IMU, camera, LiDAR hoặc object list. RoadRunner Scenario cho phép tạo/chỉnh sửa, sinh biến thể bằng API, mô phỏng và xuất OpenSCENARIO XML/DSL. | Có giấy phép và hệ sinh thái thương mại. Không nên mô tả MathWorks là chỉ dựng scenario thủ công: tài liệu hiện tại đã có trích xuất sự kiện tự động. Cơ hội của ScenarioMiner là pipeline mở, đánh giá định lượng từng tầng và truy vết output về log gốc. |
| **TNO – StreetWise** | Pipeline tự động chuyển driving data thành activities, scenarios, parameters và statistics; lưu/query scenario đã tham số hóa; phân tích phân phối tham số, exposure/completeness; sinh test case OpenSCENARIO/OpenDRIVE, gồm các bài test Euro NCAP. | Giải pháp hướng tới khách hàng công nghiệp, không phải pipeline mã nguồn mở để tái lập toàn bộ. Công khai chưa đủ để kiểm chứng độc lập mọi tầng bằng cùng dataset và protocol. Không nên tuyên bố StreetWise thiếu chức năng chỉ vì tài liệu không đề cập. |

**Kết luận cạnh tranh:** các sản phẩm trên đã bao phủ phần lớn chuỗi `log → mining → parameterization → simulation/variation → KPI/coverage`. ScenarioMiner không nên định vị là “công cụ đầu tiên chuyển log thành OpenSCENARIO”. Hướng khả thi hơn là **một pipeline mở, tái lập trên dataset công khai, có bằng chứng và metric cho từng scenario**.

Nguồn: [Foretify LogIQ](https://www.foretellix.com/introducing-foretify-logiq-industry-first-scenario-based-drive-log-analysis/), [Foretify Generate](https://www.foretellix.com/foretify-generate/), [dSPACE Traffic Virtualizer](https://www.dspace.com/en/inc/home/products/sw/traffic-virtualizer.cfm), [dSPACE Scenario Generation](https://www.dspace.com/en/pub/home/applicationfields/foo/scenario_generation.cfm), [MathWorks Scenario Builder](https://www.mathworks.com/products/scenario-builder.html), [RoadRunner Scenario](https://www.mathworks.com/help/roadrunner-scenario/), [TNO StreetWise](https://www.tno.nl/en/digital/smart-traffic-transport/safety-assessment-automated-driving/streetwise/).

## 2. Dataset

Các dataset có góc nhìn khác nhau: **on-board/ego-centric** (AV2, Waymo), **drone trajectory** (SinD, AMIT-SI, VRUD, CityArtery, HetroD) và **video/tracking annotation** (Vehicle Tracking, UIT-ADrone). Chúng không thay thế trực tiếp cho nhau. Các mục ghi "**Đã kiểm tra**" được nhóm xác minh trên file thực tế bằng pipeline `scenario_probe` (đọc dữ liệu → QA từng actor → detector → xuất `.xosc`/`.xodr` → replay trên esmini); các mục khác lấy từ mô tả công bố.

### 2.1 Tổng quan

| Dataset | Nội dung chính | Giá trị / giới hạn cần lưu ý |
|---|---|---|
| **AV2 Motion** | 250.000 scenario, 11 giây/scenario (110 bước, 10 Hz), vị trí/heading/vận tốc, nhiều actor class, HD map vector (lane segment có quan hệ trước/sau/trái/phải, vạch qua đường). | **Đã kiểm tra 8.264 scenario:** 100% có track `AV` (ego); **không có kích thước actor** (phải gán mặc định theo loại); track của actor khác (perception) **nhiễu** và **lật heading 180°** ở xe chậm → cần QA trước khi tính gia tốc. Xe máy chỉ chiếm 0,3% actor. Nguồn chính cho cut-in/pedestrian crossing có ego thật; hard braking của non-ego dễ báo nhầm do nhiễu. Giấy phép CC BY-NC-SA 4.0. |
| **AV2 Sensor** | 1.000 log, khoảng 4,2 giờ; mỗi log khoảng 15 giây; LiDAR 10 Hz, 9 camera, 3D cuboid, calibration, ego pose 6-DoF và HD map. | Chưa kiểm tra trực tiếp. Hữu ích cho nhánh perception và liên kết sensor–track–ego–map. Khoảng 1 TB sau giải nén; không cùng schema với AV2 Motion. RefAV/Scenario Mining là benchmark riêng trên AV2 Sensor. |
| **Waymo Open Motion** | 103.354 segment × 20 giây ở 10 Hz, object track có kích thước 3D, map vector và trạng thái đèn theo lane; 3 lớp: vehicle, pedestrian, cyclist. | **Đã kiểm tra:** split `testing` / `testing_interactive` chỉ có **11 bước (1,1 s), tương lai bị ẩn** → không dùng được cho mining hay đo replay. Phải dùng `validation` (9,1 s) hoặc `training_20s`. Schema tốt nhất cho `.xosc` (ego + kích thước + đèn), nhưng không có lớp xe máy riêng. |
| **HetroD** | Drone, khoảng 65.400 trajectory, 17,5 giờ; 69,9% VRU; có scooter/xe máy, người đi bộ; hỗ trợ OpenDRIVE. Tình huống: hook-turn, overtaking, queue cutting, congested crossing. | Chưa kiểm tra trực tiếp. Giá trị cao cho transfer sang giao thông hỗn hợp. **69,9% là VRU tổng hợp, không phải tỷ lệ xe máy.** Không có ego on-board. |
| **AMIT-SI** | UAV tại 6 giao lộ có đèn ở Đài Loan, xe máy chiếm ưu thế; 10 Hz; vị trí điểm đầu/đuôi xe, kích thước, tốc độ; đèn theo từng hướng rẽ; vạch dừng/vạch xuất; ảnh nền. | **Đã kiểm tra giao lộ A01 (4 video, 1h17m):** xe máy chiếm **60% actor** (65% xe cơ giới đang chạy) – gần bối cảnh Việt Nam nhất trong các dataset đủ chất lượng. Hạn chế: mã class (`c, m, p, t, b, u, h`) không được giải thích trong file (nhóm suy luận từ kích thước); cột `Acceleration` không tin được (tính lại từ vị trí); **không có bản đồ làn** (`.xodr` phải dựng xấp xỉ). Public, CC BY-NC 4.0. |
| **VRUD** | Drone tại khu dân cư đô thị (Thâm Quyến, Trường Xuân); bản kiểm kê 11/2026: 3 site, 151 bản ghi, 8,5 giờ, 30.554 trajectory, **74,4% VRU**; 4K/30 Hz; OpenDRIVE cho mọi site; tình huống trích sẵn theo VTTC/PET. | **Đã nhận và kiểm tra 2 site (64 bản ghi, 3h42m):** dữ liệu rất sạch; `heading` là phương vị la bàn, cột `width` thực chất là chiều dài; cột `laneId` có nhưng **trống**; `.xodr` có sẵn, khớp quỹ đạo. Xe máy 34% actor, tốc độ thấp (trung vị 3,4 m/s) → nhiều pedestrian crossing, rất ít hard braking. Có nhãn tình huống của nhóm tác giả để đối chiếu. **Không kèm video gốc.** Truy cập phải điền form đăng ký. (Số liệu cũ trong preprint – 4 giờ, 87% VRU – đã được thay bằng bản kiểm kê mới.) |
| **SinD** | Drone tại giao lộ có đèn ở Trung Quốc; khoảng 7 giờ, hơn 13.000 road users; quỹ đạo đã làm mượt 10 Hz (gốc 29,97 fps); 7 loại actor; pha đèn theo frame; bản đồ Lanelet2. v2 bổ sung nhiều thành phố, semantic label và toolchain. | **Đã kiểm tra 4 bản ghi mẫu public (1h20m):** có kích thước, heading, gia tốc; bản đồ Lanelet2 khớp quỹ đạo 90–95% (**Chongqing chỉ 48%**); mỗi bản đồ dùng quy ước vạch qua đường khác nhau. Bản Tianjin có **nhãn vi phạm đèn đỏ/vàng** và hướng đi → dùng được làm ground truth. Bản đầy đủ phải gửi email xin. |
| **UIT-ADrone** | 51 video drone, khoảng 6,5 giờ/206.194 frame, tại các vòng xuyến TP.HCM; 10 loại sự kiện bất thường. | Chưa kiểm tra trực tiếp. Gần bối cảnh Việt Nam; hữu ích cho perception/anomaly detection. Không có trajectory theo mét, HD map hay ego pose → phải tracking, hiệu chỉnh camera và quy đổi tọa độ trước khi sinh `.xosc`. |
| **CityArtery** | UAV tại Đông Quan (Trung Quốc), trục đô thị khoảng 1 km với 2–3 giao lộ có đèn; 14.490 trajectory; 3 drone, 4 ngày. | **Đã kiểm tra bản đầy đủ (public, CC BY 4.0):** chỉ thư mục `Processed Data` dùng được – tọa độ mét (hệ SUMO), có **`lane_id`** cho mọi điểm, nhưng **chỉ ~1 Hz** (phải nội suy, gia tốc chỉ gần đúng), không có heading/kích thước, không kèm file bản đồ; "signal timing" chỉ là phase plan tĩnh. Thư mục `Intersection_trajectory` **trùng byte-by-byte giữa 3 giao lộ ngay tại nguồn** và có file hỏng. Xe máy ~11%; có nhiều "người đi bộ" chạy tốc độ xe đạp (nhiều khả năng xe đạp điện). |
| **Vehicle Tracking Dataset (Zenodo)** | `AICC22-Custom` (video ở Mỹ, 20 s, chỉ ô tô) và `VNTraffic` (CCTV ngã tư Quang Trung – Lê Trọng Tấn, Hà Nội, 17 s, 85 track); frame, track ID, bounding box. | **Đã kiểm tra (public, CC BY 4.0):** chỉ có box theo pixel, **không có nhãn loại phương tiện, không có người đi bộ**, không có hiệu chỉnh camera; 2 file GT (JSON và TXT) không thống nhất. Nhóm đã chiếu VNTraffic xuống mặt đường bằng hiệu chỉnh ước lượng và suy loại phương tiện (khớp ~91% kiểm tra bằng mắt) → chạy được pipeline nhưng tọa độ chỉ gần đúng. Giá trị chính: minh họa bối cảnh Việt Nam (xe máy ~57%) và thử detector/tracker. |

### 2.2 Kết quả chạy pipeline trên dữ liệu đã có

Chạy toàn bộ dữ liệu trên máy (`python -m scenario_probe.stats`). Số tình huống là **ứng viên do detector theo luật phát hiện**, chưa đo precision/recall bằng nhãn tay. Detector không phụ thuộc ego: xe chủ thể có thể là bất kỳ xe cơ giới nào.

| Dataset | Scene | Thời lượng | Cut-in | Hard braking | Pedestrian crossing | Xe máy / actor |
|---|---|---|---|---|---|---|
| AV2 Motion | 8.264 | 25h15m | 290 | 2.870 | 262 | 0,3% |
| SinD (mẫu) | 4 | 1h20m | 29 | 39 | 81 | 11,5% |
| AMIT-SI (A01) | 4 | 1h17m | 106 | 19 | 79 | 60,0% |
| VRUD (2 site) | 64 | 3h42m | 50 | 2 | 393 | 33,9% |
| CityArtery | 5 | 1h08m | 1.154 | 202 | 421 | 10,9% |
| VNTraffic | 1 | 17 s | 2 | 0 | — | 58,7% |
| **Tổng** | **8.342** | **32h43m** | **1.631** | **3.132** | **1.236** | 2,9% |

- **Replay trên esmini:** 14 scene mẫu (đủ 6 dataset) chạy được; sai số vị trí so với log ≤ 0,3 m ở 13/14 scene (VNTraffic 0,7 m).
- **Bản đồ `.xodr`:** VRUD có sẵn; SinD và AV2 sinh tự động từ bản đồ gốc (chưa có kết nối làn/giao lộ); AMIT dựng xấp xỉ; CityArtery và VNTraffic không có bản đồ (chỉ mặt nền phẳng).
- **Lane ID trên quỹ đạo:** chỉ CityArtery có; AV2, SinD, VRUD có ID làn trong bản đồ nên phải tự khớp quỹ đạo với bản đồ.

### 2.3 Truy cập và giấy phép

| Dataset | Truy cập | Giấy phép |
|---|---|---|
| AV2 Motion / Sensor | Tải công khai | CC BY-NC-SA 4.0 |
| Waymo Open Motion | Đăng ký tài khoản, đồng ý điều khoản | Waymo Dataset License (phi thương mại) |
| SinD | Mẫu public trên GitHub; bản đầy đủ gửi email xin | Repo: CC0 1.0; bản đầy đủ theo điều khoản khi được cấp |
| AMIT-SI | Tải công khai (NYCU Dataverse) | CC BY-NC 4.0 |
| VRUD | Điền form đăng ký, nhóm tác giả gửi link | "For research use" – điều khoản theo gói được cấp |
| CityArtery | Tải công khai (Mendeley Data) | CC BY 4.0 |
| Vehicle Tracking | Tải công khai (Zenodo) | CC BY 4.0 |
| HetroD, UIT-ADrone | Chưa kiểm tra | Chưa kiểm tra |

### 2.4 Vai trò đề xuất trong ScenarioMiner

1. **AV2 Motion – nguồn chính:** có ego thật, nhiều dữ liệu, HD map; dùng cho cut-in và pedestrian crossing. Cần QA chống nhiễu cho track non-ego.
2. **SinD và VRUD – nguồn có nhãn đối chiếu:** SinD có nhãn vi phạm đèn; VRUD có nhãn tình huống của nhóm tác giả và `.xodr` sẵn. Hợp cho pedestrian crossing và tương tác VRU.
3. **AMIT-SI và VRUD – kiểm tra giao thông nhiều xe máy** (gần Việt Nam nhất). Cần thống nhất định nghĩa cut-in cho xe máy và ngưỡng cho giao thông tốc độ thấp.
4. **CityArtery – bổ trợ** cho trục đô thị nhiều làn (cut-in), nhưng 1 Hz nên không dùng để đánh giá hard braking.
5. **Waymo – tổng quát hóa on-board**, sau khi tải split `validation`/`training_20s`.
6. **Vehicle Tracking (VNTraffic), UIT-ADrone – nhánh perception** và minh họa bối cảnh Việt Nam; muốn dùng cho mining cần hiệu chỉnh camera thật (≥ 4 cặp điểm ảnh ↔ tọa độ thực).

### Link tải và trang mô tả

- [AV2 overview](https://www.argoverse.org/av2.html) · [AV2 Motion guide](https://argoverse.github.io/user-guide/datasets/motion_forecasting.html) · [AV2 Sensor guide](https://argoverse.github.io/user-guide/datasets/sensor.html)
- [Waymo Open Dataset](https://waymo.com/open/about/) · [Waymo Motion](https://waymo.com/open/data/motion/)
- [HetroD](https://hetroddata.github.io/HetroD/) · [AMIT-SI Dataverse](https://dataverse.lib.nycu.edu.tw/dataset.xhtml?persistentId=doi:10.57770/2SFJ2G)
- [VRUD paper](https://arxiv.org/abs/2604.01134) · [VRUD project](https://zzi4.github.io/VRUD/) · [VRUD repository](https://github.com/zzi4/VRUD) · [VRUD access form](https://lab.autozyx.com/vrud.zh.html) · [SinD repository](https://github.com/SOTIF-AVLab/SinD)
- [UIT-ADrone](https://uit-together.github.io/datasets/UIT-ADrone/) · [CityArtery](https://data.mendeley.com/datasets/ftzzmh2cmt) · [Vehicle Tracking Dataset](https://zenodo.org/records/18195750)

## 3. Benchmark và metric

Không có một benchmark đơn lẻ đánh giá đủ chuỗi `log → scenario → .xosc → simulator`. Nên báo cáo theo từng tầng:

| Tầng | Metric | Dùng để đánh giá |
|---|---|---|
| **Scenario detection** | Precision, Recall, F1 theo class; Temporal IoU; sai số start/end time | Phát hiện đúng loại sự kiện và định vị đúng khoảng thời gian. Cần quy định rõ điều kiện match prediction–ground truth. |
| **Actor localization/tracking** | HOTA-Temporal (khi có actor localization theo thời gian, như RefAV); HOTA/IDF1 nếu đánh giá tracking | Xác định đúng actor liên quan theo thời gian. HOTA không thay thế event-level F1. |
| **Confidence/HITL** | ECE hoặc Brier Score; reliability diagram; số mẫu reviewer phải duyệt để đạt recall mục tiêu | Kiểm tra confidence có được hiệu chuẩn và có giảm công sức review không. Cần tập validation gán nhãn tin cậy. |
| **File và execution validity** | XSD/XML validation; ASAM Quality Checker; tỷ lệ load/run thành công trong esmini | Tách `XML Valid`, `QC Passed`, `Simulation Passed`. File hợp lệ về XML chưa chắc chạy được. |
| **Replay fidelity** | ADE/FDE, RMSE vị trí/vận tốc, heading error; sai số min distance, TTC, thời điểm cut-in | So trajectory mô phỏng với log sau khi đồng bộ thời gian/hệ tọa độ. Báo cáo theo actor và từng scenario, không chỉ global average. |
| **Variant realism** | Phân phối speed/acceleration/gap/TTC/THW; out-of-range rate; Wasserstein/KL khi phù hợp | Kiểm tra parameter sweep có tạo biến thể hợp lý với dữ liệu thật hay không. |
| **Coverage/diversity** | Unique scenarios sau dedup; coverage theo tag/ODD; parameter-space coverage | Đo độ đa dạng và phần không gian tình huống đã được bao phủ. |
| **Criticality** | TTC, THW, PET, DRAC; collision rate nếu simulator có ego policy phù hợp | Mô tả mức độ nguy hiểm của tương tác; đây không phải metric đo độ chính xác detector. |
| **Performance** | Processing time/log, time/scenario, throughput, failure rate | Đánh giá khả năng mở rộng. |

**Benchmark/chuẩn tham chiếu:**

- [AV2 Scenario Mining / RefAV](https://www.argoverse.org/ScenarioMining.html): HOTA-Temporal cho actor localization theo thời gian; top score 2025 được công bố là 53,38. Đây là baseline cho bài toán RefAV, không phải toàn pipeline `.xosc`.
- [nuPlan](https://nuplan.org/) có thể làm tham chiếu rule-based scenario mining/tagging; cần thống nhất định nghĩa class và temporal boundaries trước khi so.
- **ConScenD** là công trình gần với chuyển trajectory highD thành OpenSCENARIO và kiểm tra trong simulator; cần đọc paper và tái lập đúng protocol trước khi dùng số RMSE làm baseline.
- [ASAM Quality Checker](https://www.asam.net/standards/asam-quality-checker/) kiểm tra chất lượng OpenSCENARIO XML/OpenDRIVE, vượt ra ngoài kiểm tra XSD đơn thuần.
- [esmini](https://github.com/esmini/esmini) công bố hỗ trợ OpenSCENARIO XML 1.0–1.3 với coverage tính năng còn giới hạn. Trong khi đó [ASAM OpenSCENARIO XML 1.4.0](https://www.asam.net/standards/detail/openscenario-xml/) đã phát hành 19/05/2026; cần cố định version theo simulator mục tiêu.
- [ISO 34504:2024](https://www.iso.org/standard/78953.html): phân loại scenario bằng tag; [ISO 34502:2022](https://www.iso.org/standard/78951.html): framework đánh giá an toàn dựa trên scenario (phạm vi tiêu chuẩn nêu limited-access highways); [ISO 34505:2025](https://www.iso.org/standard/78954.html): đánh giá scenario và sinh test case.

## 4. Hướng phát triển để ScenarioMiner tạo khác biệt

1. **Pipeline mở, tái lập:** chạy được trên dataset công khai; công bố config, annotation guideline, schema, script đánh giá và kết quả.
2. **Bằng chứng cho từng scenario:** lưu source log/frame/time range, actor liên quan, tham số, confidence, map/version, `.xosc`, kết quả QC, simulator log và replay error. Reviewer truy ngược được về dữ liệu gốc.
3. **IR có schema và compiler xác định:** chuyển track/map thành canonical scenario record (JSON), sau đó dùng template/compiler sinh `.xosc`. LLM chỉ hỗ trợ diễn giải/tag/review, không tự viết XML tùy ý.
4. **Đo replay fidelity riêng:** tách `XML Valid`, `QC Passed`, `Simulation Passed` và `Replay Fidelity`. Chạy được không đồng nghĩa tái hiện đúng.
5. **Mixed-traffic robustness:** khai thác tương tác bằng relative trajectory, gap, hướng chuyển động và vùng xung đột; không phụ thuộc hoàn toàn vào lane ID. Kiểm tra transfer trên HetroD, AMIT-SI, VRUD hoặc SinD.
6. **Human-in-the-loop có ưu tiên:** hiệu chuẩn confidence trên tập nhãn; đưa ca bất định/rủi ro cao lên đầu review queue; lưu feedback của reviewer.
7. **Coverage và biến thể có căn cứ:** lưu phân phối tham số từ dữ liệu thật, sinh biến thể trong miền hợp lý, đo coverage/diversity thay vì chỉ đếm file `.xosc`.

**Định vị đề xuất:** *ScenarioMiner là pipeline mở để khai thác scenario từ driving data, chuyển chúng thành OpenSCENARIO có thể kiểm tra và chạy mô phỏng, đồng thời cung cấp bằng chứng truy vết và độ khớp tái hiện cho từng scenario.*

**Ưu tiên triển khai:** P0 dùng AV2 Motion, tập trung một hoặc hai loại scenario và hoàn thiện `IR → .xosc → QC → esmini → replay metrics`. P1 kiểm tra transfer trên một dataset drone nhiều xe máy (AMIT-SI hoặc HetroD); xem đây là đánh giá tương tác đa tác nhân, không thay thế ego-centric evaluation. P2 dùng UIT-ADrone/Vehicle Tracking Dataset cho perception/tracking sau khi xử lý calibration và quy đổi tọa độ.
