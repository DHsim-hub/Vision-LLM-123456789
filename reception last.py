"""온디바이스 무인 방문 접수 시스템 (간단 버전)

python reception_simple.py --sound-test         # 스피커, 마이크만 점검
python reception_simple.py                      # 음성으로 대답
python reception_simple.py --text               # 키보드로 대답 (소리 안 남)
python reception_simple.py --camera 0           # USB 웹캠 (영상 파일 경로도 가능)
영상 창에서  l = 방문 기록 질문,  q = 종료
"""
import argparse
import base64
import json
import subprocess
import time
import wave
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from llama_cpp import Llama
from ultralytics import YOLO

GEMMA = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
MMPROJ = "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"
WHISPER = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
START_SEC = 10     # 말을 시작할 때까지 기다리는 시간
MAX_SEC = 20       # 한 번에 들을 수 있는 최대 시간
PAUSE_SEC = 2.0    # 말이 끝나고 이만큼 조용하면 녹음 종료
MIN_VOLUME = 200   # 이보다 큰 소리만 말소리로 판단
CSI = ("nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, "
       "height=720, framerate=30/1 ! nvvidconv ! video/x-raw, format=BGRx ! "
       "videoconvert ! video/x-raw, format=BGR ! "
       "appsink drop=true max-buffers=1 sync=false")

ap = argparse.ArgumentParser()
ap.add_argument("--text", action="store_true", help="음성 대신 키보드 사용")
ap.add_argument("--image", action="store_true", help="방문객 사진도 Gemma에 전달")
ap.add_argument("--camera", default="csi", help="csi, 웹캠 번호, 영상 파일")
ap.add_argument("--mic", default="plughw:3,0", help="arecord -l 로 확인")
ap.add_argument("--speaker", default="plughw:2,0", help="aplay -l 로 확인")
ap.add_argument("--sound-test", action="store_true", help="스피커와 마이크만 점검")
args = ap.parse_args()


# ---------- 음성 입출력: Whisper, Piper (섹션 6) ----------
def record(wav):
    """말이 끝날 때까지 녹음한다. 말소리가 없었으면 False."""
    mic = subprocess.Popen(["pasuspender", "--", "arecord", "-q", "-D", args.mic,
                            "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1",
                            "-d", str(MAX_SEC)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    chunks, noise, loudest, spoke_at = [], float("inf"), 0, None
    while data := mic.stdout.read(3200):              # 0.1초씩 읽기
        chunks.append(data)
        pcm = np.frombuffer(data[:len(data) // 2 * 2], np.int16).astype(float)
        volume = np.sqrt(np.mean(pcm ** 2))
        noise, loudest = min(noise, volume), max(loudest, volume)
        t = len(chunks) / 10
        if volume > max(MIN_VOLUME, noise * 3):
            spoke_at = t
        if t > START_SEC if spoke_at is None else t - spoke_at > PAUSE_SEC:
            break
    mic.stdout.close()                                # arecord가 스스로 끝나게 한다
    error = mic.stderr.read().decode()
    mic.wait()
    if not chunks:
        raise RuntimeError(f"마이크({args.mic})를 열 수 없습니다. {error.strip()}")
    print(f"[녹음] {len(chunks) / 10:.1f}초, 가장 큰 소리 {loudest:.0f}")
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"".join(chunks))
    return spoke_at is not None


def listen():
    if args.text:
        return input("대답: ").strip()
    wav = "src/audio/input.wav"
    print("[듣는 중] 지금 말씀하세요")
    if not record(wav):
        return ""
    out = subprocess.run([WHISPER, "-m", WHISPER_MODEL, "-f", wav, "-l", "ko", "-nt"],
                         text=True, capture_output=True, check=True).stdout.strip()
    print("[인식]", out)
    return out


def speak(text):
    print("[시스템]", text)
    if args.text:
        return
    wav = "src/audio/response.wav"
    subprocess.run([".piper_venv/bin/python", "-m", "piper", "-m", PIPER_MODEL,
                    "-f", wav, "--", text], check=True)
    if subprocess.run(["aplay", "-q", "-D", args.speaker, wav]).returncode:
        print(f"[경고] 스피커({args.speaker})로 재생하지 못해 기본 스피커를 씁니다.")
        subprocess.run(["aplay", "-q", wav])


if args.sound_test:
    speak("소리가 들리시나요? 아무 말이나 해 주세요.")
    heard = listen()
    speak(f"{heard}, 라고 들었습니다." if heard else "말소리를 듣지 못했습니다.")
    raise SystemExit


# ---------- Gemma: 프롬프트, 이미지 입력, 메모리 (섹션 5, 6) ----------
handler = None
if args.image:
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
    handler = Gemma4ChatHandler(clip_model_path=MMPROJ)
llm = Llama(model_path=GEMMA, chat_handler=handler, n_gpu_layers=-1, n_ctx=2048,
            n_batch=32, n_ubatch=32, verbose=False)


def ask_gemma(system, content, history=()):
    out = llm.create_chat_completion(
        messages=[{"role": "system", "content": system}, *history,
                  {"role": "user", "content": content}],
        max_tokens=150, temperature=0.0)
    return out["choices"][0]["message"]["content"].strip()


def extract(text):
    """방문객의 말을 JSON으로 바꾼다."""
    answer = ask_gemma("""Instruction: 방문객의 말에서 이름과 용건을 뽑아.
Constraint: 말하지 않은 내용은 빈 문자열로 두고 추측하지 마.
Output Format: {"name": "이름", "purpose": "용건"} 형식의 JSON만 출력""", text)
    try:
        info = json.loads(answer[answer.index("{"):answer.rindex("}") + 1])
        name, purpose = str(info.get("name") or ""), str(info.get("purpose") or "")
    except ValueError:
        name, purpose = "", ""
    if name.replace(" ", "") not in text.replace(" ", ""):
        name = ""                     # Gemma가 지어낸 이름은 버린다
    return name, purpose or text


def describe_image(crop):
    """YOLO가 찾은 방문객 영역만 잘라 Gemma에게 보여준다."""
    _, buf = cv2.imencode(".jpg", crop)
    url = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    return ask_gemma("손에 든 물건만 한국어 한 문장으로 말해. 없으면 '없음'이라고 답해.",
                     [{"type": "text", "text": "방문객이 무엇을 들고 있어?"},
                      {"type": "image_url", "image_url": {"url": url}}])


# ---------- 방문 접수와 기록 조회 ----------
visits = []
memory = deque(maxlen=4)              # Sliding Window: 최근 대화 2번만 기억


def receive(crop, confidence):
    speak("안녕하세요. 성함과 용건을 말씀해 주세요.")
    text = listen()
    if not text:
        speak("잘 듣지 못했습니다. 다시 한 번 말씀해 주세요.")
        text = listen()
    if not text:
        speak("말씀을 듣지 못했습니다. 담당자에게 연락해 주세요.")
        return
    name, purpose = extract(text)
    visit = {"time": datetime.now().strftime("%H시 %M분"), "name": name or "이름 미확인",
             "purpose": purpose, "confidence": round(confidence, 2)}
    if args.image:
        visit["carrying"] = describe_image(crop)
    visits.append(visit)
    with open("visits.json", "w", encoding="utf-8") as f:
        json.dump(visits, f, ensure_ascii=False, indent=4)
    print("[저장]", visit)
    who = f"{name} 님, " if name else ""
    speak(f"{who}{purpose} 용건으로 접수했습니다.")


def ask_visits():
    question = listen()
    context = "\n".join(f"{v['time']}, {v['name']}, {v['purpose']}" for v in visits[-10:])
    answer = ask_gemma(f"""Instruction: 방문 기록을 바탕으로 질문에 답해.
Context: 오늘 방문은 총 {len(visits)}건
{context or '기록 없음'}
Constraint: 기록에 없는 내용은 없다고 답해.
Output Format: 한국어 두 문장 이내""", question, memory)
    memory.extend([{"role": "user", "content": question},
                   {"role": "assistant", "content": answer}])
    speak(answer)


def safely(job, *job_args):
    """음성이나 Gemma에서 오류가 나도 프로그램이 꺼지지 않게 한다."""
    try:
        job(*job_args)
    except Exception as e:
        print(f"[오류] {type(e).__name__}: {e}", getattr(e, "stderr", None) or "")


# ---------- 카메라와 YOLO 실시간 탐지 (섹션 2, 4) ----------
def enhance(frame):
    """역광인 입구에서도 잘 보이도록 LAB + CLAHE로 대비를 높인다."""
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
yolo = YOLO("src/models/YOLO/yolo11n_int8.engine", task="detect")   # TensorRT INT8
if args.camera == "csi":
    cap = cv2.VideoCapture(CSI, cv2.CAP_GSTREAMER)
else:
    cap = cv2.VideoCapture(int(args.camera) if args.camera.isdigit() else args.camera)

arrived = None                        # 방문객이 서 있기 시작한 시각
last_seen = 0
served = False                        # 이미 접수한 방문객인지
fps, prev = 0, time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("영상이 끝났거나 카메라 프레임을 읽지 못했습니다.")
        break
    frame = enhance(frame)
    boxes = yolo.predict(frame, conf=0.5, iou=0.5, classes=[0], verbose=False)[0].boxes
    now = time.time()

    # 화면 높이의 40% 이상인 사람 중 가장 큰 사람만 방문객으로 본다
    people = [(*map(int, b.xyxy[0].tolist()), float(b.conf[0])) for b in boxes]
    people = [p for p in people if p[3] - p[1] > frame.shape[0] * 0.4]
    if people:
        x1, y1, x2, y2, conf = max(people, key=lambda p: p[3] - p[1])
        crop = frame[max(0, y1):y2, max(0, x1):x2].copy()
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        arrived, last_seen = arrived or now, now
    elif now - last_seen > 1:
        arrived = None
        if now - last_seen > 5:       # 5초 이상 안 보이면 다음 방문객을 받는다
            served = False

    fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)     # EMA로 부드럽게 만든 FPS
    prev = now
    cv2.putText(frame, f"FPS {fps:.1f}  {'DONE' if served else 'READY'}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Reception", frame)
    key = cv2.waitKey(1) & 0xFF

    if people and not served and now - arrived >= 2:  # 이벤트: 2초 이상 서 있음
        print("[이벤트] 방문객 도착")
        safely(receive, crop, conf)
        served, last_seen, prev = True, time.time(), time.time()
    elif key == ord("l"):
        safely(ask_visits)
        last_seen = prev = time.time()
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
