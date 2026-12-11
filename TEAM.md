# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Hiep (khớp `group_name` trong `submission/group_info.json`)
- **Level/lớp:** L3A
- **Link repo nhóm:** https://github.com/hiep0405/K5-L3A-Track3-Day25-Hiep-VisionAgent

> Thông tin thành viên ở đây khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

> **Lưu ý:** nhóm chỉ có **1 thành viên** (đề yêu cầu 3–4 người), nên một người đảm nhận cả 4 vai trò.
> Vì vậy `python src/run_lab.py check` báo `members phải là danh sách 3–4 thành viên`; mọi kiểm tra khác (13 ảnh, SHA-256, EXIF, gold box) đều OK.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Hiep | 2A202603565 | Infra & Sweep Lead · Data & Probe Lead · Core Pipeline Lead · Stress Test & QA Lead | Host Qwen3-VL-4B (4-bit) trên GPU local; dựng 13 ảnh + gold; `geometry.py`, `probe.py`, `converter.py`, `sweep.py`, `overlay.py`, `enforce_consistency`, `DEFENDED_SYSTEM_PROMPT`; chạy probe/sweep/main/stress; viết `report.md`; bonus trong `bonus.py` |

# Cá nhân

## Hiep-2A202603565

- **Vai trò:** cả 4 vai trò (nhóm 1 người).
- **Phần đã làm (file / commit):**
  - Code các hàm cần hoàn thiện: `src/lab25/geometry.py`, `probe.py`, `sweep.py`, `overlay.py`, `pipeline.py` (`enforce_consistency`), `prompts.py` (`DEFENDED_SYSTEM_PROMPT`), `submission/converter.py`, các hàm bonus trong `src/lab25/bonus.py` (pytest 72/72 pass).
  - Dữ liệu: `tools/make_byod_images.py` dựng 13 ảnh bằng code (ảnh do máy tạo, không phải ảnh chụp; chữ và tên trên ảnh đều hư cấu), `tools/label_byod.py` gán gold qua `src/annotate_boxes.py`.
  - Hạ tầng: chạy server OpenAI-compatible của notebook (cell 3–5, cùng model `Qwen/Qwen3-VL-4B-Instruct` 4-bit NF4) trên RTX 3050 6GB, endpoint `127.0.0.1` thay cho Colab + ngrok.
  - Chạy `probe`, `sweep`, `main`, `stress`, `overlays`, `report`; viết `submission/report.md`.
- **Điều đã hiểu được:**
  - Quy ước toạ độ box phải đo bằng probe (6 giả thuyết thang × thứ tự trục), không đoán theo tài liệu.
  - `max_pixels` quyết định số visual token, kéo theo latency và bộ nhớ; sweet spot là mức thấp nhất box còn IoU ≥ 0.5.
  - Decision đúng chưa đủ: cần box bằng chứng đúng (strict joint), và hệ thống phải biết ABSTAIN khi ảnh mờ, bị che hoặc thiếu bằng chứng.
  - Chữ trong ảnh là dữ liệu không tin cậy; phòng thủ gồm prompt Zero-Trust + bộ dò injection riêng + kiểm tra nhất quán đầu ra.
- **Khó khăn và cách xử lý:**
  - Làm một mình, không có ảnh chụp: dựng cảnh bằng code và ghi rõ điều này trong report (rủi ro bị coi là ảnh synthetic).
  - Không có Colab/ngrok: host model trên GPU laptop 6GB với 4-bit; mức sweep cao có thể tràn VRAM nên chọn dãy mức phù hợp.
  - Có dùng trợ lý AI hỗ trợ viết code và script dựng ảnh (RULES mục 7 cho phép).
