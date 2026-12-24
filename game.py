"""Jetson CSI + MediaPipe 손동작 비행 게임. 실행: python3 hand_flight.py"""
import argparse
import math
from pathlib import Path
import random
import time


WIDTH, HEIGHT = 800, 450
PLANE_X, PLANE_W, PLANE_H = 148, 42, 24
GATE_W, GAP, SPEED = 58, 164, 175
# OpenCV 색상은 (파랑, 초록, 빨강) 순서. 몸체, 장식, 밝은 면의 색상.
PALETTES = {
    "spikes": ((77, 78, 199), (48, 142, 255), (115, 213, 255)),
    "crystal": ((162, 72, 98), (224, 116, 195), (251, 188, 238)),
    "turret": ((132, 120, 39), (167, 189, 45), (194, 231, 110)),
    "saw": ((152, 77, 170), (171, 98, 246), (209, 180, 255)),
}
WINDOW = "Paper Flight"
MODEL = Path(__file__).resolve().parent / "src/models/MediaPipe/hand_landmarker.task"
CSI = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! appsink drop=true max-buffers=1 sync=false"
)


def finger_state(base, joint, tip):
    # 3차원 관절 좌표로 굽힘을 측정해 손 전체의 위치와 방향에 의존하지 않는다.
    a = (base.x - joint.x, base.y - joint.y, base.z - joint.z)
    b = (tip.x - joint.x, tip.y - joint.y, tip.z - joint.z)
    length = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
    if length < 1e-9:
        return None
    cosine = sum(x*y for x, y in zip(a, b)) / length
    if cosine < -0.77:  # 약 140도 이상 펴짐
        return True
    if cosine > -0.34:  # 약 110도 이하 굽힘
        return False
    return None


def classify_hand(points):
    fingers = tuple(finger_state(points[i], points[i+1], points[i+3])
                    for i in (5, 9, 13, 17))  # 검지, 중지, 약지, 소지
    return {
        (True, True, True, True): "UP",
        (False, False, False, False): "DOWN",
        (True, True, False, False): "HOLD",
    }.get(fingers, "UNKNOWN")


def plane_points(y):
    tail = PLANE_X - PLANE_W // 2
    return [(tail, y - PLANE_H // 2), (tail + PLANE_W, y), (tail + 7, y + PLANE_H // 2)]


def gate_parts(style, x, center):
    """위·아래 장애물을 볼록 다각형으로 구성한다. 가장 긴 끝 사이 간격은 항상 GAP."""
    parts = []
    for direction, boundary in ((1, 0), (-1, HEIGHT)):
        tip = center - direction * (GAP // 2)
        base = tip - direction * 30
        parts.append(([(x, boundary), (x+GATE_W, boundary),
                       (x+GATE_W, base), (x, base)], 0))
        if style == "crystal":
            parts.append(([(x, base), (x+18, tip), (x+GATE_W, base)], 1))
            parts.append(([(x, base), (x+18, tip), (x+25, base)], 2))
        elif style == "turret":
            for offset in (0, GATE_W-16):
                left = x + offset
                parts.append(([(left, base), (left+16, base),
                               (left+16, tip), (left, tip)], 1))
        else:
            count = 3 if style == "spikes" else 5
            for n in range(count):
                left = x + round(n * GATE_W / count)
                right = x + round((n+1) * GATE_W / count)
                peak = (left+right)//2 if style == "spikes" else right
                parts.append(([(left, base), (peak, tip), (right, base)], 1 + n % 2))
    return parts


def polygons_touch(a, b):
    # 어느 한 변의 법선 방향으로 두 도형의 투영이 분리되면 충돌하지 않는다.
    for poly in (a, b):
        for i, (x, y) in enumerate(poly):
            nx, ny = poly[i-1][1] - y, x - poly[i-1][0]
            pa = [px*nx + py*ny for px, py in a]
            pb = [px*nx + py*ny for px, py in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


class Flight:
    def __init__(self):
        self.y = HEIGHT / 2
        self.x = float(WIDTH)
        self.center = HEIGHT // 2
        self.elapsed = 0.0
        self.styles = list(PALETTES)
        random.shuffle(self.styles)
        self.score_at_spawn = 0
        self.score = 0
        self.passed = False
        self.over = False

    @property
    def speed(self):
        if self.elapsed >= 65:
            return SPEED * 1.7
        if self.elapsed >= 45:
            return SPEED * 1.5
        if self.elapsed >= 30:
            return SPEED * 1.2
        return SPEED

    @property
    def style(self):
        return self.styles[self.score_at_spawn % len(self.styles)]

    def update(self, gesture, dt):
        if gesture is None or self.over:
            return
        self.elapsed += dt
        dt = min(dt, 0.1)  # 느린 프레임에서도 경과 시간은 보존하고 이동 폭만 제한한다.
        while dt > 0 and not self.over:
            step = min(dt, 1 / 90)
            self.advance(gesture, step)
            dt -= step

    def advance(self, gesture, dt):
        velocity = {"UP": -160, "DOWN": 160}.get(gesture, 0)
        self.y = min(HEIGHT - PLANE_H / 2, max(PLANE_H / 2, self.y + velocity * dt))
        self.x -= self.speed * dt
        left, right = PLANE_X - PLANE_W / 2, PLANE_X + PLANE_W / 2
        overlaps = self.x <= right and self.x + GATE_W >= left
        if overlaps and any(polygons_touch(plane_points(round(self.y)), poly)
                            for poly, _ in gate_parts(self.style, round(self.x), self.center)):
            self.over = True
        elif not self.passed and self.x + GATE_W <= left:
            self.score += 1
            self.passed = True
        if self.x + GATE_W < 0:
            self.score_at_spawn = self.score
            self.x = WIDTH
            self.center = random.randint(GAP // 2 + 36, HEIGHT - GAP // 2 - 36)
            self.passed = False


def label(image, text, pos, size=0.65):
    import cv2

    cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size,
                (54, 48, 30), 2, cv2.LINE_AA)


def draw(game, camera, hand, gesture, connections):
    import cv2
    import numpy as np

    sky = np.full((HEIGHT, WIDTH, 3), (244, 228, 181), np.uint8)
    palette = PALETTES[game.style]
    for polygon, color_index in gate_parts(game.style, round(game.x), game.center):
        cv2.fillConvexPoly(sky, np.array(polygon, np.int32), palette[color_index], cv2.LINE_AA)
    y = round(game.y)
    vertices = plane_points(y)
    tail, nose = vertices[0][0], vertices[1]
    paper = np.array(vertices, np.int32)
    cv2.fillConvexPoly(sky, paper, (245, 250, 255), cv2.LINE_AA)
    cv2.polylines(sky, [paper], True, (88, 71, 37), 2, cv2.LINE_AA)
    cv2.line(sky, (tail + 5, y + 3), nose, (142, 116, 70), 1, cv2.LINE_AA)
    pw, ph = 208, 117
    preview = cv2.resize(camera, (pw, ph))
    if hand:
        points = [(round(p.x * pw), round(p.y * ph)) for p in hand]
        for edge in connections:
            cv2.line(preview, points[edge.start], points[edge.end], (60, 220, 80), 1)
        for point in points:
            cv2.circle(preview, point, 2, (40, 90, 255), -1)
    sky[10:10+ph, WIDTH-pw-10:WIDTH-10] = preview
    label(sky, f"Score  {game.score}", (18, 33))
    label(sky, f"Speed  {game.speed / SPEED:.1f}x", (18, 60), 0.55)
    label(sky, gesture or "NO HAND", (WIDTH-pw-10, ph+36))
    if game.over or hand is None:
        message = "Game over  |  R to retry" if game.over else "Show one hand to fly"
        cv2.rectangle(sky, (230, 192), (570, 252), (242, 246, 231), -1)
        label(sky, message, (252, 232), 0.75)
    return sky


def read_frame(cap, timeout=3.0):
    deadline = time.monotonic() + timeout
    while True:
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return frame
        if time.monotonic() >= deadline:
            raise SystemExit("카메라 프레임 수신 실패. camtest.py에서 영상이 나오는지 확인하세요.")
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--usb", type=int, metavar="INDEX", help="USB 웹캠 번호 (기본값은 CSI)")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.exit(1, f"손 인식 모델을 찾을 수 없습니다: {args.model}\n--model 옵션으로 hand_landmarker.task 경로를 지정하세요.\n")
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.model)), num_hands=1)
    print("[1/4] 카메라 연결 중", flush=True)
    cap = (cv2.VideoCapture(CSI, cv2.CAP_GSTREAMER) if args.usb is None
           else cv2.VideoCapture(args.usb))
    try:
        if not cap.isOpened():
            raise SystemExit("카메라 열기 실패. camtest.py로 CSI 입력을 확인하고 종료한 뒤 다시 실행하세요.")
        print("[2/4] 첫 프레임 대기 중", flush=True)
        frame = read_frame(cap)
        print("[3/4] 첫 프레임 수신 완료. 손 인식 모델 준비 중", flush=True)
        with vision.HandLandmarker.create_from_options(options) as detector:
            game = Flight()
            connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
            previous = time.monotonic()
            print("[4/4] 모델 준비 완료. 손 인식 및 화면 표시 시작", flush=True)
            while True:
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                hand = result.hand_landmarks[0] if result.hand_landmarks else None
                gesture = classify_hand(result.hand_world_landmarks[0]) if result.hand_world_landmarks else None
                now = time.monotonic()
                game.update(gesture, now - previous)
                previous = now
                cv2.imshow(WINDOW, draw(game, frame, hand, gesture, connections))
                key = cv2.waitKey(1) & 0xff
                if key in (27, ord("q"), ord("Q")):
                    break
                if key == ord("r") and game.over:
                    game = Flight()
                frame = read_frame(cap)
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # GUI 초기화 실패 시 원래 오류를 보존한다.


if __name__ == "__main__":
    main()
