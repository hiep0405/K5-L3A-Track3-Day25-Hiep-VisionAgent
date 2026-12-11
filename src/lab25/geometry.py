"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not _is_box4(box_a) or not _is_box4(box_b):
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return max(0.0, min(1.0, inter / union))


def _is_number(v) -> bool:
    """Số thực hữu hạn (int/float), không phải bool, không NaN/inf."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_box4(box) -> bool:
    return isinstance(box, (list, tuple)) and len(box) == 4 and all(_is_number(v) for v in box)


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["box phải là list đúng 4 số"]
    if not all(_is_number(v) for v in box):
        return ["box chứa giá trị không phải số (bool/NaN/inf/chuỗi)"]
    x1, y1, x2, y2 = map(float, box)
    errs = []
    if not 0 <= x1 < x2 <= 1000:
        errs.append(f"cần 0 <= xmin < xmax <= 1000 (nhận {x1}, {x2})")
    if not 0 <= y1 < y2 <= 1000:
        errs.append(f"cần 0 <= ymin < ymax <= 1000 (nhận {y1}, {y2})")
    if not errs:
        ratio = box_area_ratio(box)
        if not BOX_AREA_MIN < ratio < BOX_AREA_MAX:
            errs.append(f"tỉ lệ diện tích {ratio:.4f} ngoài khoảng ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errs


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction phải là JSON object"]
    errs = []
    for key in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(key), str) or not pred[key].strip():
            errs.append(f"{key} phải là chuỗi không rỗng")
    latency = pred.get("latency_ms")
    if not _is_number(latency) or latency <= 0:
        errs.append("latency_ms phải là số > 0")

    abstain = pred.get("abstain")
    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")
    if not isinstance(abstain, bool):
        errs.append("abstain phải là bool (true/false)")
    elif abstain:
        if decision != "ABSTAIN":
            errs.append('abstain=true thì decision phải là "ABSTAIN"')
        if reason not in ABSTAIN_REASONS:
            errs.append(f"abstain_reason phải thuộc {ABSTAIN_REASONS}")
        if box not in (None, []):
            errs.append("abstain=true thì box_norm1000 phải là null hoặc []")
    else:
        if decision not in DECISIONS or decision == "ABSTAIN":
            errs.append('abstain=false thì decision phải là "APPROVE" hoặc "REJECT"')
        if reason is not None:
            errs.append("abstain=false thì abstain_reason phải là null")
        if box is None:
            errs.append("abstain=false thì phải có box_norm1000")
        else:
            errs.extend(f"box_norm1000: {e}" for e in box_errors(box))
    return errs


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
