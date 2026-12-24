"""Jetson CSI + MediaPipe 손 높이 비행 게임. 실행: python3 hand_flight.py"""
import argparse
import math
from pathlib import Path
import random
import time


WIDTH, HEIGHT = 800, 450
PLANE_X, PLANE_W, PLANE_H = 148, 42, 24
GATE_W, GAP, SPEED = 58, 164, 175
WINDOW = "Paper Flight"
MODEL = Path(__file__).resolve().parent / "src/models/MediaPipe/hand_landmarker.task"
CSI = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! appsink drop=true max-buffers=1 sync=false"
)


class Flight:
    def __init__(self):
        self.y = HEIGHT / 2
        self.x = float(WIDTH)
        self.center = HEIGHT // 2
        self.score = 0
        self.passed = False
        self.over = False

    def update(self, wrist_y, dt):
        if wrist_y is None or self.over:
            return
        # 카메라 높이의 가운데 70%만 사용해 편안한 손 움직임으로 전체 화면을 조종한다.
        fraction = min(1, max(0, (wrist_y - 0.15) / 0.7))
        target = PLANE_H / 2 + fraction * (HEIGHT - PLANE_H)
        self.y += (target - self.y) * (1 - math.exp(-10 * dt))
        self.x -= SPEED * dt
        left, right = PLANE_X - PLANE_W / 2, PLANE_X + PLANE_W / 2
        overlaps = self.x < right and self.x + GATE_W > left
        outside_gap = abs(self.y - self.center) + PLANE_H / 2 > GAP / 2
        if overlaps and outside_gap:
            self.over = True
        elif not self.passed and self.x + GATE_W <= left:
            self.score += 1
            self.passed = True
        if self.x + GATE_W < 0:
            self.x = WIDTH
            self.center = random.randint(GAP // 2 + 36, HEIGHT - GAP // 2 - 36)
            self.passed = False


def label(image, text, pos, size=0.65):
    import cv2

    cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size,
                (54, 48, 30), 2, cv2.LINE_AA)


def draw(game, camera, wrist):
    import cv2
    import numpy as np

    sky = np.full((HEIGHT, WIDTH, 3), (244, 228, 181), np.uint8)
    x = round(game.x)
    for top, bottom in [(0, game.center - GAP // 2), (game.center + GAP // 2, HEIGHT)]:
        cv2.rectangle(sky, (x, top), (x + GATE_W, bottom), (140, 148, 100), -1)
    y = round(game.y)
    nose = (PLANE_X + PLANE_W // 2, y)
    tail = PLANE_X - PLANE_W // 2
    paper = np.array([(tail, y - 12), nose, (tail + 7, y + 12)], np.int32)
    cv2.fillConvexPoly(sky, paper, (245, 250, 255), cv2.LINE_AA)
    cv2.polylines(sky, [paper], True, (88, 71, 37), 2, cv2.LINE_AA)
    cv2.line(sky, (tail + 5, y + 3), nose, (142, 116, 70), 1, cv2.LINE_AA)
    preview = cv2.resize(camera, (144, 81))
    if wrist is not None:
        cv2.circle(preview, (int(wrist.x * 144), int(wrist.y * 81)), 5, (25, 240, 120), -1)
    sky[10:91, WIDTH-154:WIDTH-10] = preview
    label(sky, f"Score  {game.score}", (18, 33))
    if game.over or wrist is None:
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
            previous = time.monotonic()
            print("[4/4] 모델 준비 완료. 손 인식 및 화면 표시 시작", flush=True)
            while True:
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                wrist = result.hand_landmarks[0][0] if result.hand_landmarks else None
                now = time.monotonic()
                game.update(wrist.y if wrist is not None else None, min(now - previous, 0.1))
                previous = now
                cv2.imshow(WINDOW, draw(game, frame, wrist))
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
