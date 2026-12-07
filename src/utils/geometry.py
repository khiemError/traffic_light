"""Module hình học thuần túy (không phụ thuộc OpenCV / YOLO).

Các hàm ở đây là "trái tim" của việc bắt lỗi vượt đèn đỏ:
    - side_of_line        : xe đang nằm ở phía nào của vạch dừng
    - crossing_direction  : đoạn di chuyển của xe có cắt đoạn vạch dừng không, theo chiều nào
    - bottom_center       : lấy điểm tiếp xúc mặt đường từ bounding box
    - scale_point/roi     : đổi tọa độ từ khung tham chiếu sang khung hình thực tế

Quy ước hệ tọa độ ảnh: gốc (0, 0) ở góc trên-trái, x sang phải, y đi xuống.
"""

from typing import Sequence, Tuple

Point = Tuple[float, float]

# Hằng số mô tả chiều cắt qua vạch dừng
NO_CROSSING = 0
POS_TO_NEG = 1    # đi từ phía dương sang phía âm của vạch
NEG_TO_POS = -1   # đi từ phía âm sang phía dương của vạch


def bottom_center(bbox_xyxy: Sequence[float]) -> Point:
    """Trả về tâm cạnh dưới của bbox [x1, y1, x2, y2].

    Đây là xấp xỉ điểm bánh xe chạm mặt đường, chính xác hơn tâm bbox
    vì tâm bbox nằm "lơ lửng" trên thân xe và lệch theo phối cảnh camera.
    """
    x1, y1, x2, y2 = bbox_xyxy[:4]
    return ((float(x1) + float(x2)) / 2.0, float(y2))


def side_of_line(a: Point, b: Point, p: Point) -> float:
    """Tích có hướng (cross product) cross(B - A, P - A).

        side(P) = (Bx - Ax) * (Py - Ay) - (By - Ay) * (Px - Ax)

    Ý nghĩa:
        > 0 : P nằm ở một phía của đường thẳng AB
        < 0 : P nằm ở phía còn lại
        = 0 : P nằm đúng trên đường thẳng AB
    Giá trị tuyệt đối tỉ lệ với khoảng cách từ P đến AB (nhân với |AB|).
    """
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _is_positive(value: float) -> bool:
    """Quy ước: giá trị 0 (nằm đúng trên vạch) được xếp vào phía ÂM.

    Quy ước nhất quán này đảm bảo mỗi lần xe đi qua vạch chỉ tạo ra
    đúng MỘT lần đổi dấu, không bỏ sót và không bị đếm trùng.
    """
    return value > 0.0


def crossing_direction(prev_pt: Point, curr_pt: Point, a: Point, b: Point) -> int:
    """Kiểm tra đoạn di chuyển prev_pt -> curr_pt có cắt ĐOẠN vạch dừng AB không.

    Hai điều kiện phải cùng thỏa:
        1) prev_pt và curr_pt nằm ở hai phía khác nhau của đường thẳng AB
           (sign(side(P1)) != sign(side(P2))).
        2) A và B nằm ở hai phía (hoặc trên) đường thẳng P1P2
           (side_P1P2(A) * side_P1P2(B) <= 0).
           Điều kiện này loại trường hợp xe cắt phần đường thẳng kéo dài của
           vạch, tức là đi ra ngoài đầu mút A hoặc B, không phải làn đường cần bắt.

    Trả về:
        POS_TO_NEG (1) : cắt từ phía dương sang phía âm
        NEG_TO_POS (-1): cắt từ phía âm sang phía dương
        NO_CROSSING (0): không cắt
    """
    s1 = side_of_line(a, b, prev_pt)
    s2 = side_of_line(a, b, curr_pt)
    pos1, pos2 = _is_positive(s1), _is_positive(s2)

    # Điều kiện 1: hai điểm cùng phía thì chắc chắn không cắt
    if pos1 == pos2:
        return NO_CROSSING

    # Điều kiện 2: đầu mút A, B phải nằm hai phía của đường thẳng P1P2
    d_a = side_of_line(prev_pt, curr_pt, a)
    d_b = side_of_line(prev_pt, curr_pt, b)
    if d_a * d_b > 0.0:
        return NO_CROSSING

    return POS_TO_NEG if pos1 else NEG_TO_POS


def segments_intersect(prev_pt: Point, curr_pt: Point, a: Point, b: Point) -> bool:
    """Tiện ích: True nếu đoạn P1P2 cắt đoạn AB (bất kể chiều)."""
    return crossing_direction(prev_pt, curr_pt, a, b) != NO_CROSSING


def distance(p: Point, q: Point) -> float:
    """Khoảng cách Euclid giữa hai điểm."""
    return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5


def scale_point(p: Sequence[float], ref_size: Tuple[int, int],
                cur_size: Tuple[int, int]) -> Point:
    """Đổi tọa độ điểm từ khung tham chiếu (ref_size) sang khung hiện tại.

    ref_size, cur_size có dạng (rộng, cao).
    """
    sx = cur_size[0] / ref_size[0]
    sy = cur_size[1] / ref_size[1]
    return (float(p[0]) * sx, float(p[1]) * sy)


def scale_roi(roi: Sequence[float], ref_size: Tuple[int, int],
              cur_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Đổi ROI [x1, y1, x2, y2] sang khung hiện tại, làm tròn về số nguyên."""
    x1, y1 = scale_point((roi[0], roi[1]), ref_size, cur_size)
    x2, y2 = scale_point((roi[2], roi[3]), ref_size, cur_size)
    return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
