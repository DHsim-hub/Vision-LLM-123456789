"""온디바이스 무인 방문 접수 시스템 (Jetson Orin Nano)

vision-llm 폴더에서 단계별로 실행:
    python reception.py --text --no-llm   # 1단계: 카메라 + 방문 감지 (키보드로 대답)
    python reception.py --eval            # 2단계: Gemma 정보 추출 정확도 측정 (카메라 불필요)
    python reception.py --text            # 3단계: 카메라 + Gemma
    python reception.py                   # 4단계: 음성까지 전부

키 (영상 창을 클릭한 뒤):
    m = 담당자 모드 켜기/끄기 (켜면 방문객 응대를 멈춤)
    l = 방문 기록 질문하기 (담당자 모드에서만)
    q = 종료
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- 설정
YOLO_MODEL = "src/models/YOLO/yolo11n_int8.engine"
GEMMA_MODEL = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
WHISPER_BIN = "whisper.cpp/build-cpu/bin/whisper-cli"
WHISPER_MODEL = "whisper.cpp/models/ggml-base.bin"
PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"
MIC = "plughw:3,0"         # arecord -l 로 확인
SPEAKER = "plughw:2,0"     # aplay -l 로 확인
AUDIO_DIR = Path("src/audio")
VISIT_LOG = Path("visits.jsonl")      # 개인정보: GitHub에 올리지 말 것
LATENCY_LOG = Path("latency.csv")

CONF = 0.5
MIN_HEIGHT = 0.4     # 사람 박스가 화면 높이의 40% 이상일 때만 "카메라 앞"으로 판단
ARRIVE_SEC = 2.0     # 이만큼 계속 서 있으면 방문으로 판정 (지나가는 사람 제외)
LEAVE_SEC = 5.0      # 이만큼 안 보이면 다음 방문객을 받음
GAP_SEC = 0.5        # 탐지가 잠깐 끊겨도 봐주는 시간
SILENCE_RMS = 150    # 녹음이 이보다 조용하면 대답이 없는 것으로 처리

GREETING = "안녕하세요. 성함과 용건을 말씀해 주세요."
RETRY = "죄송합니다. 성함과 용건을 다시 한 번 말씀해 주세요."
DONE = "접수되었습니다. 잠시만 기다려 주세요."
UNSURE = "접수 내용을 담당자에게 확인하도록 전달하겠습니다."
GIVE_UP = "접수하지 못했습니다. 담당자에게 직접 연락해 주세요."
FIXED_LINES = [GREETING, RETRY, DONE, UNSURE, GIVE_UP]


# ---------------------------------------------------------------- 방문 감지 (이벤트)
class VisitorGate:
    """IDLE -> (2초 이상 서 있음) -> TALK -> (응대 끝) -> LEAVING -> (5초 안 보임) -> IDLE"""

    def __init__(self):
        self.state, self.since, self.seen = "IDLE", None, None

    def update(self, person, now):
        """방문이 새로 시작되는 순간에만 True를 돌려준다."""
        if person:
            if self.since is None or now - self.seen > GAP_SEC:
                self.since = now
            self.seen = now
            if self.state == "IDLE" and now - self.since >= ARRIVE_SEC:
                self.state = "TALK"
                return True
        elif self.state == "LEAVING" and (self.seen is None
                                          or now - self.seen > LEAVE_SEC):
            self.state, self.since = "IDLE", None
        return False

    def finish(self):
        self.state = "LEAVING"


# ---------------------------------------------------------------- 말 -> 접수 정보
SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "string"} for k in ("name", "host", "purpose", "time")},
    "required": ["name", "host", "purpose", "time"],
}
EXTRACT_PROMPT = """방문객의 말에서 접수 정보를 뽑아 JSON으로만 답해.
name: 방문객 본인의 이름만 ("입니다", "인데요" 같은 말은 빼기)
host: 만나려는 사람이나 부서
purpose: 방문 용건을 짧은 명사구로
time: 약속 시각을 말한 그대로
말하지 않은 항목은 빈 문자열로 둬. 추측하지 마.

예시
말: 저는 이영희라고 하는데요 두 시에 최 과장님 면접 보러 왔습니다
답: {"name": "이영희", "host": "최 과장님", "purpose": "면접", "time": "두 시"}
말: 택배 왔습니다
답: {"name": "", "host": "", "purpose": "택배 배달", "time": ""}"""


def squeeze(s):
    return re.sub(r"[\s.,!?~]", "", s)


def extract(text, llm):
    """Gemma가 정보를 뽑고, 코드가 원문에 실제로 있는 말인지 검사한다."""
    empty = {"name": "", "host": "", "purpose": "", "time": ""}
    if not text:
        return empty, []
    if llm is None:     # 1단계 점검용: 말한 내용을 그대로 용건으로 저장
        return {**empty, "purpose": text}, []

    out = llm.create_chat_completion(
        messages=[{"role": "system", "content": EXTRACT_PROMPT},
                  {"role": "user", "content": f"말: {text}\n답:"}],
        response_format={"type": "json_object", "schema": SCHEMA},
        max_tokens=120, temperature=0.0)
    try:
        data = json.loads(out["choices"][0]["message"]["content"])
        info = {k: str(data.get(k) or "").strip() for k in empty}
    except (json.JSONDecodeError, TypeError, AttributeError):
        return {**empty, "purpose": text}, ["json"]

    # 근거 검사: 방문객이 하지 않은 말(지어낸 이름, 시각 등)은 지운다
    rejected = [k for k in ("name", "host", "time")
                if info[k] and squeeze(info[k]) not in squeeze(text)]
    for k in rejected:
        info[k] = ""
    return info, rejected


def describe(info):
    parts = [f"{info['name']} 님"] if info["name"] else ["성함은 확인하지 못했고"]
    if info["host"] and squeeze(info["host"]) not in squeeze(info["purpose"]):
        parts.append(f"만나실 분은 {info['host']}")
    if info["time"]:
        parts.append(f"시간은 {info['time']}")
    if info["purpose"]:
        parts.append(f"용건은 {info['purpose']}")
    return ", ".join(parts)


def yes_or_no(text):
    t = squeeze(text)
    if any(w in t for w in ("아니", "아뇨", "틀렸", "틀려", "달라", "다시")):
        return False
    if any(w in t for w in ("네", "예", "맞", "응", "그래", "좋")):
        return True
    return None


# ---------------------------------------------------------------- 음성 입출력
class VoiceIO:
    def __init__(self):
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        self.stt_s = 0.0
        print("안내 음성 준비 중...")
        for line in FIXED_LINES:        # 자주 쓰는 문장은 미리 만들어 바로 재생
            self._synth(line, self._cached(line))

    @staticmethod
    def _cached(text):
        return AUDIO_DIR / f"line_{hashlib.md5(text.encode()).hexdigest()[:8]}.wav"

    @staticmethod
    def _synth(text, path):
        if not path.exists():
            subprocess.run([PIPER_PYTHON, "-m", "piper", "-m", PIPER_MODEL,
                            "-f", str(path), "--", text], check=True)

    def say(self, text):
        print(f"[시스템] {text}")
        fixed = text in FIXED_LINES
        path = self._cached(text) if fixed else AUDIO_DIR / "reply.wav"
        if not fixed:
            path.unlink(missing_ok=True)
        self._synth(text, path)
        subprocess.run(["aplay", "-q", "-D", SPEAKER, str(path)], check=True)
        if not fixed:
            path.unlink(missing_ok=True)

    def hear(self, seconds):
        path = AUDIO_DIR / "visitor.wav"
        print(f"[듣는 중] {seconds}초")
        try:
            subprocess.run(["pasuspender", "--", "arecord", "-q", "-D", MIC,
                            "-f", "S16_LE", "-r", "16000", "-c", "1",
                            "-d", str(seconds), str(path)], check=True)
            start = time.time()
            with wave.open(str(path)) as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2))) if len(pcm) else 0.0
            text = ""
            if rms >= SILENCE_RMS:
                r = subprocess.run([WHISPER_BIN, "-m", WHISPER_MODEL, "-f", str(path),
                                    "-l", "ko", "-nt"],
                                   text=True, capture_output=True, check=True)
                # [음악], (박수) 같은 소리 표시는 지운다
                text = re.sub(r"\[.*?\]|\(.*?\)", "", r.stdout)
                text = " ".join(text.split())
            self.stt_s = time.time() - start
        finally:
            path.unlink(missing_ok=True)    # 녹음 원본은 남기지 않는다
        print(f"[인식] {text or '(대답 없음)'}  (소리 크기 {rms:.0f})")
        return text


class TextIO:
    stt_s = 0.0

    def say(self, text):
        print(f"[시스템] {text}")

    def hear(self, seconds):
        return input("대답: ").strip()


# ---------------------------------------------------------------- 응대와 조회
def receive_visitor(io, llm):
    """인사 -> 듣기 -> 정리 -> 확인 -> 저장. 최대 두 번 시도한다."""
    arrived, info = datetime.now(), None
    for attempt in range(2):
        io.say(GREETING if attempt == 0 else RETRY)
        text = io.hear(6)
        start = time.time()
        info_new, rejected = extract(text, llm)
        log_latency("접수", io.stt_s, time.time() - start, rejected)
        if not (info_new["name"] or info_new["purpose"]):
            continue
        info = info_new
        io.say(describe(info) + ", 맞으신가요? 네, 아니요로 말씀해 주세요.")
        reply = yes_or_no(io.hear(3))
        if reply:
            save_visit(arrived, info, True)
            io.say(DONE)
            return
        if reply is None:       # 대답이 불분명하면 다시 묻지 않고 미확인으로 저장
            break
    if info:
        save_visit(arrived, info, False)
        io.say(UNSURE)
    else:
        io.say(GIVE_UP)


def save_visit(arrived, info, confirmed):
    record = {"arrived": arrived.isoformat(timespec="seconds"), **info,
              "confirmed": confirmed}
    with open(VISIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[저장] {record}")


def today_visits():
    if not VISIT_LOG.exists():
        return []
    today = datetime.now().date().isoformat()
    lines = VISIT_LOG.read_text(encoding="utf-8").splitlines()
    return [v for v in map(json.loads, filter(None, lines))
            if v["arrived"].startswith(today)]


def summarize(visits):
    if not visits:
        return "오늘은 방문 기록이 없습니다."
    rows = []
    for v in visits[-5:]:
        t = datetime.fromisoformat(v["arrived"])
        note = "" if v["confirmed"] else ", 내용 확인 필요"
        rows.append(f"{t.hour}시 {t.minute}분, {describe(v)}{note}.")
    head = f"오늘 방문은 총 {len(visits)}건입니다. "
    if len(visits) > 5:
        head += "최근 5건을 말씀드리겠습니다. "
    return head + " ".join(rows)


def answer_manager(question, llm):
    """건수와 기록은 코드가 정리하고, 구체적인 질문만 Gemma가 답한다."""
    visits = today_visits()
    fact = summarize(visits)
    asks_all = any(w in squeeze(question) for w in ("누가", "몇", "전부", "모두", "요약"))
    if llm is None or not visits or not question or asks_all:
        return fact, "rule"
    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content":
                "너는 방문 기록을 알려 주는 비서야. 아래 기록에 있는 사실만 써서 "
                "한국어 두 문장 이내로 답해. 기록에 없으면 없다고 말해. "
                "기호나 이모지는 쓰지 마."},
            {"role": "user", "content": f"기록: {fact}\n질문: {question}"}],
        max_tokens=100, temperature=0.0)
    answer = (out["choices"][0]["message"]["content"] or "").strip()
    # 기록에 없는 숫자가 나오면 기록을 그대로 읽는다
    if answer and set(re.findall(r"\d+", answer)) <= set(re.findall(r"\d+", fact + question)):
        return answer, "gemma"
    return fact, "fallback"


def ask_manager(io, llm):
    question = io.hear(4)
    start = time.time()
    answer, source = answer_manager(question, llm)
    log_latency("조회", io.stt_s, time.time() - start, [source])
    io.say(answer)


def log_latency(kind, stt, llm, note):
    new = not LATENCY_LOG.exists()
    with open(LATENCY_LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["kind", "stt_s", "llm_s", "note"])
        w.writerow([kind, f"{stt:.2f}", f"{llm:.2f}", " ".join(note)])


# ---------------------------------------------------------------- 정확도 평가
# (방문객의 말, 정답 이름, 정답 만날 사람)  직접 문장을 더해 30개 이상으로 늘리면 좋다
EVAL = [
    ("김민수인데요 세 시에 박 교수님 상담하러 왔어요", "김민수", "박 교수님"),
    ("안녕하세요 저 이서연이라고 합니다 서류 제출하러 왔습니다", "이서연", ""),
    ("택배 왔습니다", "", ""),
    ("정 대리님 뵈러 왔는데요 저는 최준호입니다", "최준호", "정 대리님"),
    ("오늘 두 시 면접 보러 온 한지민입니다", "한지민", ""),
    ("프린터 수리하러 왔어요", "", ""),
    ("박지훈입니다 김 조교님 만나러 왔습니다", "박지훈", "김 조교님"),
    ("행정실에 서류 받으러 왔어요 이름은 오세훈이에요", "오세훈", "행정실"),
    ("저 어제 전화드린 윤아름인데 이 과장님 계신가요", "윤아름", "이 과장님"),
    ("그냥 구경하러 왔어요", "", ""),
]


def evaluate(llm):
    name_ok = host_ok = 0
    with open("eval.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["text", "name", "gold_name", "host", "gold_host",
                    "purpose", "time", "rejected"])
        for text, name, host in EVAL:
            info, rejected = extract(text, llm)
            n = squeeze(info["name"]) == squeeze(name)
            h = squeeze(info["host"]) == squeeze(host)
            name_ok, host_ok = name_ok + n, host_ok + h
            w.writerow([text, info["name"], name, info["host"], host,
                        info["purpose"], info["time"], " ".join(rejected)])
            print("O" if n and h else "X", text, "->", info, rejected or "")
    print(f"\n이름 정확도 {name_ok}/{len(EVAL)}, 만날 사람 정확도 {host_ok}/{len(EVAL)}"
          " (자세한 결과: eval.csv)")


# ---------------------------------------------------------------- 실행
def load_llm():
    from llama_cpp import Llama
    print("Gemma 불러오는 중...")
    return Llama(model_path=GEMMA_MODEL, n_gpu_layers=-1, n_ctx=2048,
                 n_batch=32, n_ubatch=32, verbose=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="음성 대신 키보드로 대답")
    ap.add_argument("--no-llm", action="store_true", help="Gemma 없이 실행")
    ap.add_argument("--eval", action="store_true", help="정보 추출 정확도만 측정")
    ap.add_argument("--model", default=YOLO_MODEL, help="YOLO 모델 경로")
    args = ap.parse_args()

    if args.eval:
        evaluate(load_llm())
        return

    import cv2
    from ultralytics import YOLO

    io = TextIO() if args.text else VoiceIO()
    llm = None if args.no_llm else load_llm()
    yolo = YOLO(args.model, task="detect")
    cap = cv2.VideoCapture(
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
        "video/x-raw, format=BGR ! queue leaky=downstream max-size-buffers=1 ! "
        "appsink drop=true max-buffers=1 sync=false", cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise SystemExit("카메라를 열 수 없습니다. 다른 프로그램이 쓰고 있는지 확인하세요.")

    gate, busy, manager = VisitorGate(), threading.Event(), False

    def run(job, after=None):
        """대화하는 동안 영상이 멈추지 않도록 별도 스레드에서 실행한다."""
        def work():
            try:
                job(io, llm)
            except Exception as e:
                print(f"[오류] {type(e).__name__}: {e}")
                if getattr(e, "stderr", None):
                    print(e.stderr)
            finally:
                if after:
                    after()
                busy.clear()
        busy.set()
        threading.Thread(target=work, daemon=True).start()

    fps, prev = 0.0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임을 읽지 못했습니다.")
                break
            h = frame.shape[0]
            result = yolo.predict(frame, conf=CONF, iou=0.5, classes=[0],
                                  verbose=False)[0]
            person = False
            for box in result.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                near = (y2 - y1) / h >= MIN_HEIGHT
                person = person or near
                color = (0, 200, 0) if near else (150, 150, 150)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            now = time.time()
            if not manager and gate.update(person, now):
                print("[이벤트] 방문객 도착")
                run(receive_visitor, gate.finish)

            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            state = "MANAGER" if manager else gate.state
            cv2.putText(frame, f"FPS {fps:.1f}  {state}  m:manager l:ask q:quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("Reception", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m") and not busy.is_set():
                manager = not manager
                if not manager:
                    # 담당자가 자리를 비켜야 다음 방문객을 받는다
                    gate.finish()
                    gate.seen = now
                print("[담당자 모드]", "켜짐" if manager else "꺼짐")
            if key == ord("l") and manager and not busy.is_set():
                run(ask_manager)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
