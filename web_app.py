# -*- coding: utf-8 -*-
"""
판서 해설 프로그램 - 웹 화면 (브라우저로 쓰기)

동영상을 올리면 board_pipeline.py 를 따로 실행해 판서 해설을 넣은 mp3 를 만든다.
사용자마다 작업 폴더를 따로 만들어 여러 사람이 써도 결과가 섞이지 않는다.

  내 컴퓨터에서:   python web_app.py   (또는 run_web.bat 더블클릭) → 브라우저가 열린다
  같은 와이파이의 다른 기기: 실행 창에 나오는 주소로 접속 (WEB_LAN=1 일 때)
  인터넷 공개:      Hugging Face Spaces 에 올린다 (make_space.py 참고)

API 키
  - 화면에 입력한 키는 이번 실행에만 환경변수로 넘기고 서버 파일에는 저장하지 않는다.
  - '이 브라우저에 기억'을 켜면 그 사람의 브라우저(localStorage)에만 저장된다.
  - 키 칸이 비어 있으면 내 컴퓨터에서는 board_config.json / 환경변수의 키를 쓴다.
    인터넷에 공개된 경우(Spaces)에는 SHARED_KEY_OK=1 일 때만 서버 키를 쓴다.
"""
import html
import json
import urllib.parse
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, 'board_config.json')
JOBS = os.path.join(HERE, 'web_jobs')
TITLE = "판서 강의 음성 해설"
ON_SPACES = bool(os.environ.get('SPACE_ID'))
MAX_MINUTES = float(os.environ.get('MAX_MINUTES', '30'))   # 올릴 수 있는 영상 길이 상한
KEEP_HOURS = 24                                            # 작업 폴더 보관 시간
IS_WIN = os.name == 'nt'
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

MP3_DETAILED = 'lecture_with_commentary.mp3'
SCRIPT_FILE = 'narration_script.txt'

# 화면에 보여 줄 단계 (실제 실행 순서: 0 → 1 → 2-4 → 2-3 → 4-2)
STEPS = ["영상 검사", "판서 추출", "강사 말 받아쓰기", "판서 해설 쓰기", "해설 음성 넣기"]
# 진행 메시지 → (단계 번호, 진행률)
MARKERS = [
    (r'\[0단계\]', 0, 2),
    (r'\[1단계\]', 1, 4),
    (r'1단계 완료', 1, 45),
    (r'\[2-4단계\]', 2, 46),
    (r'\[2-3단계\]', 3, 58),
    (r'\[4-2단계\]', 4, 80),
    (r'✅ \[자세히\]', 4, 98),
]
STAGE1 = (4, 45)
SCENES = (58, 78)


# ---------------------------------------------------------------- 도우미
def load_cfg():
    try:
        with open(CONFIG, encoding='utf-8-sig') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def server_key():
    """키 칸이 비었을 때 쓸 서버 쪽 키. 공개 서버에서는 명시적으로 허락했을 때만"""
    if ON_SPACES and os.environ.get('SHARED_KEY_OK') != '1':
        return ''
    return load_cfg().get('GEMINI_API_KEY', '') or os.environ.get('GEMINI_API_KEY', '')


def video_info(path):
    """(프레임 수, 길이 초). 못 읽으면 (0, 0)"""
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        cap.release()
        return max(n, 0), (n / fps if fps else 0)
    except Exception:   # noqa: BLE001
        return 0, 0


def fmt_sec(sec):
    sec = int(sec)
    return f"{sec // 60}분 {sec % 60:02d}초" if sec >= 60 else f"{sec}초"


def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    stem = re.sub(r'[^\w가-힣\-]+', '_', stem).strip('_')
    return stem[:40] or 'lecture'


def video_key(path):
    """영상 내용으로 만든 짧은 식별값. 같은 영상을 다시 올리면 같은 작업 폴더를 쓴다"""
    import hashlib
    h = hashlib.sha1()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, 'rb') as f:
        h.update(f.read(1 << 20))
        if size > (2 << 20):
            f.seek(-(1 << 20), os.SEEK_END)
            h.update(f.read(1 << 20))
    return h.hexdigest()[:12]


def clean_old_jobs():
    """오래된 작업 폴더 정리 (서버 디스크가 차지 않게)"""
    if not os.path.isdir(JOBS):
        return
    limit = time.time() - KEEP_HOURS * 3600
    for name in os.listdir(JOBS):
        p = os.path.join(JOBS, name)
        try:
            if os.path.isdir(p) and os.path.getmtime(p) < limit:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def kill_tree(proc):
    """파이프라인과 그 자식 프로세스(일괄 처리)를 함께 끈다"""
    if not proc or proc.poll() is not None:
        return
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, creationflags=NO_WINDOW)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:   # noqa: BLE001
        proc.kill()


# ---------------------------------------------------------------- 진행 화면
def progress_html(step, pct, detail, state="run", say_text=""):
    """단계 목록 + 진행 막대. 화면 낭독기가 읽을 수 있게 aria 속성을 넣는다"""
    pct = max(0, min(int(pct), 100))
    items = []
    for i, name in enumerate(STEPS):
        if state == "done" or i < step:
            cls, mark, sr = "done", "✓", "완료"
        elif i == step and state in ("run", "warn"):
            cls, mark, sr = "now", str(i + 1), "진행 중"
        else:
            cls, mark, sr = "todo", str(i + 1), "대기"
        items.append(f'<li class="st {cls}"><span class="dot" aria-hidden="true">{mark}</span>'
                     f'<span class="nm">{name}</span><span class="sr-only">{sr}</span></li>')
    bar_cls = {"done": "ok", "warn": "warn", "error": "err"}.get(state, "")
    # 음성 안내용: 단계가 바뀌거나 끝났을 때만 읽도록 열쇠(data-key)와 읽을 말(data-say)을 붙인다
    if state == "run":
        say = f"{min(step, len(STEPS) - 1) + 1}단계, {STEPS[min(step, len(STEPS) - 1)]} 중입니다."
    else:
        say = say_text or detail
    say = html.escape(say, quote=True)
    return (f'<div class="prog" data-key="{state}-{step}" data-say="{say}">'
            f'<ol class="steps" aria-label="진행 단계">{"".join(items)}</ol>'
            f'<div class="bar {bar_cls}" role="progressbar" aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{pct}" aria-label="전체 진행률"><div style="width:{pct}%"></div></div>'
            f'<p class="detail" aria-live="polite">{detail} <b>{pct}%</b></p></div>')


IDLE_HTML = None


class Tracker:
    """파이프라인의 진행 메시지를 읽어 단계·진행률을 계산한다"""

    def __init__(self, total_frames):
        self.total_frames = total_frames
        self.step, self.pct = 0, 1
        self.detail = "시작하는 중"
        self.scene_total = self.scene_done = 0
        self.missing = False

    def feed(self, line):
        for pat, step, pct in MARKERS:
            if re.search(pat, line):
                self.step, self.pct = step, max(self.pct, pct)
                self.detail = STEPS[step]
        m = re.search(r'\[프레임 (\d+)\]', line)
        if m and self.total_frames:
            done = min(int(m.group(1)) / self.total_frames, 1.0)
            self.step = 1
            self.pct = max(self.pct, STAGE1[0] + (STAGE1[1] - STAGE1[0]) * done)
            self.detail = f"판서 추출 (영상의 {done * 100:.0f}% 분석)"
        m = re.search(r'장면 (\d+)개, 강조', line)
        if m:
            self.scene_total = int(m.group(1))
        if '재사용합니다' in line:
            self.detail = "판서 해설 쓰기 (이전 해설 재사용)"
        if '➕ 장면' in line:
            self.detail = "판서 해설 쓰기 (빠진 내용 보충)"
        m = re.search(r'── 장면 .+ 해설 요청 \((\d+)장', line)
        if m and self.scene_total:
            self.scene_done += int(m.group(1))
            done = min(self.scene_done / self.scene_total, 1.0)
            self.pct = max(self.pct, SCENES[0] + (SCENES[1] - SCENES[0]) * done)
            self.detail = (f"판서 해설 쓰기 (Gemini, "
                           f"{min(self.scene_done, self.scene_total)}/{self.scene_total} 장면)")
        if '해설이 빠진 장면이' in line:
            self.missing = True


# ---------------------------------------------------------------- 결과 모으기
def scene_gallery(out_dir):
    """장면 그림과 제목 (scene_commentary.json 이 있으면 제목을 붙인다)"""
    try:
        with open(os.path.join(out_dir, 'scene_commentary.json'), encoding='utf-8') as f:
            scenes = json.load(f).get('scenes', [])
    except Exception:   # noqa: BLE001
        return []
    items = []
    for i, sc in enumerate(scenes, 1):
        img = os.path.join(out_dir, sc.get('image') or '')
        if sc.get('image') and os.path.exists(img):
            cap = f"장면 {i} ({sc.get('time', '')}) · {sc.get('title', '')}".strip(' ·')
            items.append((img, cap))
    return items


def commentary_md(out_dir):
    p = os.path.join(out_dir, 'scene_commentary.md')
    if not os.path.exists(p):
        return "*장면별 해설 파일이 없습니다.*"
    with open(p, encoding='utf-8') as f:
        text = f.read()
    return re.sub(r'!\[[^\]]*\]\([^)]*\)\n?', '', text)   # 그림은 위 갤러리에서 보여 준다


def player_html(out_dir, mp3):
    """결과 mp3 재생기. 브라우저 기본 재생기라 화면 낭독기와 키보드로 다룰 수 있다.
    해설이 들어간 자리를 버튼 목록으로 붙여, 눌러서 그 해설로 바로 갈 수 있게 한다"""
    if not mp3:
        return ""
    url = "/gradio_api/file=" + urllib.parse.quote(mp3.replace("\\", "/"), safe="/:")
    cues = []
    try:
        with open(os.path.join(out_dir, 'lecture_with_commentary_cues.json'), encoding='utf-8') as f:
            cues = json.load(f)
    except (OSError, ValueError):
        pass
    items = "".join(
        f'<li><button type="button" class="cue" data-t="{c["at_s"]:.2f}">'
        f'{html.escape(fmt_sec(c["at_s"]))} {html.escape(c.get("label", ""))}</button></li>'
        for c in cues)
    return (f'<div class="player"><p class="ptl">판서 해설이 들어간 강의</p>'
            f'<audio id="lecture-audio" controls preload="metadata" src="{url}" '
            f'aria-label="판서 해설이 들어간 강의"></audio>'
            + (f'<p class="ptl">해설 위치 {len(cues)}곳 · 누르면 그 해설부터 재생</p>'
               f'<ol class="cues" aria-label="해설 위치">{items}</ol>' if cues else "")
            + '</div>')


def read_text(path):
    try:
        with open(path, encoding='utf-8') as f:
            return f.read()
    except OSError:
        return ""


def collect_results(out_dir, stem):
    """화면에 내보낼 결과. 내려받기용 파일은 알아보기 쉬운 이름으로 복사한다"""
    dl_dir = os.path.join(os.path.dirname(out_dir), '_download')
    os.makedirs(dl_dir, exist_ok=True)
    files = {}
    for src, tag in [(MP3_DETAILED, '판서해설.mp3'), (SCRIPT_FILE, '낭독대본.txt')]:
        p = os.path.join(out_dir, src)
        if os.path.exists(p):
            dst = os.path.join(dl_dir, f"{stem}_{tag}")
            shutil.copy2(p, dst)
            files[src] = dst
    board = next((os.path.join(out_dir, n) for n in ('restored_clean.png',
                                                      'restored_background_final.png')
                  if os.path.exists(os.path.join(out_dir, n))), None)
    return files, board


# ---------------------------------------------------------------- 실행
def run(video, key_input, remember, _saved_key):
    """동영상 하나를 처리한다. 진행하는 동안 화면을 계속 갱신한다 (generator)"""
    def ui(prog=None, log=None, **res):
        out = {o_prog: prog if prog is not None else gr.skip(),
               o_log: log if log is not None else gr.skip()}
        for comp, val in res.items():
            out[R[comp]] = val
        return out

    if not video:
        gr.Warning("먼저 강의 동영상을 올려 주세요.")
        yield ui(IDLE_HTML)
        return
    key = (key_input or '').strip() or server_key()
    if not key:
        gr.Warning("Gemini API 키를 입력해 주세요. (Google AI Studio에서 무료로 발급)")
        yield ui(IDLE_HTML)
        return

    frames, dur = video_info(video)
    if dur and dur > MAX_MINUTES * 60:
        gr.Warning(f"영상이 너무 깁니다 ({fmt_sec(dur)}). {MAX_MINUTES:g}분 이하 영상만 올릴 수 있습니다.")
        yield ui(IDLE_HTML)
        return

    clean_old_jobs()
    stem = safe_stem(video)
    # 같은 영상이면 같은 작업 폴더를 쓴다. 다시 실행하면 판서 추출과 이미 받은 장면 해설을
    # 재사용하고, 못 받은 장면만 Gemini 에 다시 요청한다
    job = os.path.join(JOBS, f"{stem}_{video_key(video)}")
    resumed = os.path.isdir(job)
    os.makedirs(os.path.join(job, 'input'), exist_ok=True)
    os.utime(job)                                   # 보관 기간을 다시 센다
    src = os.path.join(job, 'input', stem + os.path.splitext(video)[1].lower())
    if not os.path.exists(src):
        shutil.copy2(video, src)
    out_root = os.path.join(job, 'output')
    out_dir = os.path.join(out_root, stem)
    # 지난 실행의 mp3 가 남아 있으면 이번 실행이 실패해도 결과로 보이므로 먼저 지운다
    for name in (MP3_DETAILED, SCRIPT_FILE):
        try:
            os.remove(os.path.join(out_dir, name))
        except OSError:
            pass
    log_f = open(os.path.join(job, 'run_log.txt'), 'a', encoding='utf-8')

    # 이번 실행 전용 설정 (키는 파일에 쓰지 않고 환경변수로만 넘긴다)
    cfg = {k: v for k, v in load_cfg().items() if not k.startswith('_') and k != 'GEMINI_API_KEY'}
    cfg['SHOW_PREVIEW'] = False
    cfg_path = os.path.join(job, 'run_config.json')
    with open(cfg_path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1',
               BOARD_CONFIG=cfg_path, GEMINI_API_KEY=key)

    tr = Tracker(frames)
    lines = [f"▶ 변환 시작: {os.path.basename(video)} ({fmt_sec(dur)})"
             + (" · 이전 작업을 이어서 합니다 (받은 해설 재사용)" if resumed else "")]
    log_f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {lines[0]}\n")
    started = time.time()
    yield ui(progress_html(0, 1, "시작하는 중"), "\n".join(lines),
             results=gr.update(visible=False), saved=key if remember else "",
             go=gr.update(value="변환하는 중…", interactive=False), stop=gr.update(visible=True))

    kw = dict(creationflags=NO_WINDOW) if IS_WIN else dict(start_new_session=True)
    proc = subprocess.Popen([sys.executable, 'board_pipeline.py', src, '--force',
                             '--output', out_root],
                            cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace', **kw)
    q = queue.Queue()

    def reader():
        for ln in proc.stdout:
            q.put(ln.rstrip())
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()

    try:
        finished, last = False, 0
        while not finished:
            try:
                while True:
                    ln = q.get(timeout=0.4)
                    if ln is None:
                        finished = True
                        break
                    if key in ln:                 # 혹시라도 키가 찍히면 가린다
                        ln = ln.replace(key, '****')
                    lines.append(ln)
                    log_f.write(ln + "\n")
                    tr.feed(ln)
                    if time.time() - last > 0.7:
                        break
            except queue.Empty:
                pass
            last = time.time()
            yield ui(progress_html(tr.step, tr.pct,
                                   f"{tr.detail} · 경과 {fmt_sec(time.time() - started)}"),
                     "\n".join(lines[-400:]))
        code = proc.wait()
    finally:
        kill_tree(proc)          # 중지 버튼·창 닫기로 끝난 경우에도 프로세스를 남기지 않는다
        log_f.close()

    took = fmt_sec(time.time() - started)
    files, board = collect_results(out_dir, stem)
    log_all = "\n".join(lines[-400:])
    has_mp3 = MP3_DETAILED in files

    if tr.missing or code == 3:
        prog = progress_html(tr.step, tr.pct, f"일부 장면의 해설을 받지 못했습니다 · {took}", "warn",
                             say_text="일부 장면의 해설을 받지 못해 엠피스리를 만들지 못했습니다. "
                                      "잠시 뒤 알트 에스를 눌러 다시 실행하면 빠진 장면만 다시 요청합니다.")
        gr.Warning("일부 장면의 해설을 받지 못해 mp3를 만들지 않았습니다. Gemini 사용량 한도나 "
                   "서버 혼잡 때문일 수 있습니다. 같은 영상으로 다시 실행하면 판서 추출과 받은 해설은 "
                   "재사용하고 빠진 장면만 다시 요청합니다.", duration=20)
    elif code != 0 or not has_mp3:
        prog = progress_html(tr.step, tr.pct, f"처리 중 오류가 났습니다 · {took}", "error",
                             say_text="처리 중 오류가 났습니다. 알트 5를 누르면 진행 기록으로 이동합니다.")
        gr.Warning("처리 중 오류가 났습니다. 왼쪽 메뉴의 '진행 기록'에서 ❌ 표시를 확인하세요.",
                   duration=15)
    else:
        prog = progress_html(len(STEPS), 100, f"완료 · 걸린 시간 {took}", "done",
                             say_text=f"변환이 끝났습니다. 걸린 시간 {took}. "
                                      "알트 피를 누르면 판서 해설이 들어간 강의를 재생합니다. "
                                      "알트 엔은 다음 해설로 이동합니다.")
        gr.Info("변환이 끝났습니다. 오른쪽에서 바로 듣거나 내려받을 수 있습니다.")

    yield ui(prog, log_all,
             results=gr.update(visible=has_mp3),
             a_det=player_html(out_dir, files.get(MP3_DETAILED)),
             downloads=list(files.values()) or None,
             script=read_text(os.path.join(out_dir, SCRIPT_FILE)),
             board=board,
             gallery=scene_gallery(out_dir),
             commentary=commentary_md(out_dir),
             go=gr.update(value=GO_LABEL, interactive=True), stop=gr.update(visible=False))


# ---------------------------------------------------------------- 화면
# 꾸밈은 최소한으로: 흰 바탕, 얇은 테두리, 강조색 하나(남색)만 쓴다
CSS = """
.gradio-container { padding-top: 0 !important; }
.gradio-container main, .gradio-container .main { max-width: 1320px !important; margin: 0 auto !important; width:100% !important; }
#topbar { display:flex; align-items:flex-end; justify-content:space-between; gap:16px;
  padding: 22px 0 14px; margin: 0 -12px 20px; border-bottom: 2px solid var(--body-text-color); }
#topbar h1 { margin:0; font-size:1.45rem; font-weight:700; letter-spacing:-0.3px; }
#topbar p { margin:4px 0 0; font-size:.95rem; color: var(--body-text-color-subdued); }
#topbar .team { font-size:.85rem; color: var(--body-text-color-subdued); text-align:right; }
.gradio-container .panel { border:1px solid var(--border-color-primary) !important; border-radius:6px !important;
  padding: 18px 20px !important; background: var(--background-fill-primary) !important; box-shadow:none !important; }
.ptitle h3 { margin: 0 0 6px !important; font-size: 1.05rem; font-weight:700; }
.ptitle h3 .num { display:inline-block; min-width:1.4em; color: var(--color-accent); }
#go { font-size: 1.05rem !important; min-height: 48px; }
#stop { min-height: 48px; }
.hint, .note { font-size:.85rem; color: var(--body-text-color-subdued); }
.prog { padding: 2px 0; }
.prog.idle { padding: 34px 6px; color: var(--body-text-color-subdued); line-height:1.7; }
.prog.idle p { margin:0; }
.steps { display:flex; list-style:none; padding:0; margin:0 0 14px;
  border:1px solid var(--border-color-primary); border-radius:4px; overflow:hidden; }
.st { flex:1; display:flex; align-items:center; gap:6px; padding:8px 8px; font-size:.82rem; word-break:keep-all; line-height:1.3;
  color: var(--body-text-color-subdued); }
.st + .st { border-left:1px solid var(--border-color-primary); }
.st .dot { flex:none; width:20px; height:20px; border-radius:50%; display:inline-flex; align-items:center;
  justify-content:center; font-size:.75rem; font-weight:700; border:1px solid var(--border-color-primary); }
.st.done { color: var(--body-text-color); }
.st.done .dot { background:#2f6b3a; border-color:#2f6b3a; color:#fff; }
.st.now { color: var(--body-text-color); font-weight:700; background: var(--background-fill-secondary); }
.st.now .dot { border-color: var(--color-accent); background: var(--color-accent); color:#fff; }
.bar { height: 6px; border-radius: 2px; background: var(--background-fill-secondary); overflow:hidden; }
.bar > div { height:100%; background: var(--color-accent); transition: width .4s linear; }
.bar.ok > div { background:#2f6b3a; } .bar.warn > div { background:#b7791f; } .bar.err > div { background:#b42318; }
@media (prefers-reduced-motion: reduce) { .bar > div { transition:none; } }
.detail { margin: 10px 0 0; font-size: .95rem; }
.sr-only { position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); }
.navhead { margin:0 0 6px; padding:0 12px; font-size:.8rem; color: var(--body-text-color-subdued); }
/* 왼쪽 메뉴 */
#sidenav { gap:2px !important; border-right:1px solid var(--border-color-primary); padding:4px 14px 0 0 !important;
  align-self:stretch; }
#sidenav button { justify-content:flex-start !important; text-align:left !important; font-weight:500;
  background: transparent !important; border:none !important; border-left:3px solid transparent !important;
  border-radius:0 !important; box-shadow:none !important; color: var(--body-text-color) !important;
  padding: 10px 12px !important; min-height: 0 !important; }
#sidenav button:hover { background: var(--background-fill-secondary) !important; }
#sidenav button.primary { border-left-color: var(--color-accent) !important; font-weight:700;
  background: var(--background-fill-secondary) !important; }
#viewer { min-height: 520px; }
.foot { font-size:.8rem; color: var(--body-text-color-subdued); margin: 28px -12px 14px;
  padding-top: 12px; border-top:1px solid var(--border-color-primary); }
/* 접근성 안내 막대와 재생기 */
#a11y-bar { margin: -8px -12px 16px; padding: 8px 12px; border:1px solid var(--border-color-primary);
  border-radius:6px; background: var(--background-fill-primary); font-size:.92rem; }
#a11y-bar summary { cursor:pointer; font-weight:700; }
#a11y-bar .a11y-row { display:flex; gap:8px; margin:10px 0; }
#a11y-bar button, .cue { border:1px solid var(--border-color-primary); border-radius:4px; padding:6px 12px;
  background: var(--background-fill-secondary); color: var(--body-text-color); cursor:pointer; font: inherit; }
#a11y-bar button[aria-pressed="true"] { border-color: var(--color-accent); font-weight:700; }
.keys { border-collapse:collapse; } .keys th { text-align:left; padding:3px 16px 3px 0; white-space:nowrap; }
.keys td { padding:3px 0; }
.player audio { width:100%; margin: 4px 0 10px; }
.player .ptl { margin: 6px 0 2px; font-size:.88rem; color: var(--body-text-color-subdued); }
.cues { list-style:none; padding:0; margin:0; display:flex; flex-direction:column; gap:4px; }
.cue { width:100%; text-align:left; }
:focus-visible { outline: 3px solid #f0a500 !important; outline-offset: 2px; }
footer { display:none !important; }
@media (max-width: 820px) {
  #topbar { flex-direction:column; align-items:flex-start; } #topbar .team { text-align:left; }
  .steps { flex-direction:column; } .st + .st { border-left:none; border-top:1px solid var(--border-color-primary); }
  #sidenav { border-right:none; padding-right:0 !important; min-width:0 !important; }
}
"""

ACCENT = "#24477a"
THEME = gr.themes.Base(
    primary_hue="blue", neutral_hue="gray", radius_size="sm", text_size="md",
    font=["Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", "sans-serif"],
).set(
    body_background_fill="#f7f7f5", body_background_fill_dark="#161616",
    color_accent=ACCENT, color_accent_soft="#e6ecf4",
    button_primary_background_fill=ACCENT, button_primary_background_fill_hover="#1b3760",
    button_primary_background_fill_dark="#3b6aa8", button_primary_background_fill_hover_dark="#2f5a92",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    button_primary_border_color=ACCENT, button_primary_border_color_dark="#3b6aa8",
    block_shadow="none", block_shadow_dark="none",
    button_primary_shadow="none", button_secondary_shadow="none",
)
# ---------------------------------------------------------------- 접근성 (화면을 보지 않고 쓰기)
# 이 프로그램을 쓰는 사람은 시각장애 학생일 수 있다. 화면을 보지 않아도
#   1) 단계가 바뀌거나 끝나면 소리로 알려 주고 (음성 안내, 화면 낭독기용 알림 영역)
#   2) 키보드 단축키로 모든 주요 동작을 하고
#   3) 말로도 조작할 수 있게 한다 (음성 명령, 크롬·엣지)
SHORTCUTS = [
    ("Alt + O", "강의 영상 파일 열기"),
    ("Alt + S", "해설 만들기 시작"),
    ("Alt + X", "변환 중지"),
    ("Alt + R", "지금 상태 듣기"),
    ("Alt + P", "결과 강의 재생, 일시 정지"),
    ("Alt + N / Alt + B", "다음 해설, 이전 해설로 이동"),
    ("Alt + J / Alt + L", "10초 뒤로, 10초 앞으로"),
    ("Alt + 1~5", "메뉴 이동 (변환하기, 장면별 해설, 낭독 대본, 추출한 판서, 진행 기록)"),
    ("Alt + V", "음성 명령 (예 시작, 재생, 멈춰, 다음 해설, 상태)"),
    ("Alt + M", "음성 안내 켜기, 끄기"),
    ("Alt + H", "단축키 안내 듣기"),
]
A11Y_BAR = (
    '<div id="a11y-live" class="sr-only" aria-live="assertive" role="status"></div>'
    '<details id="a11y-bar"><summary>키보드와 음성으로 쓰기 '
    '<span class="hint">(Alt + H 를 누르면 안내를 읽어 줍니다)</span></summary>'
    '<div class="a11y-row"><button type="button" id="a11y-voice" aria-pressed="true">음성 안내 켜짐</button>'
    '<button type="button" id="a11y-listen">음성 명령 (Alt + V)</button></div>'
    '<table class="keys"><tbody>'
    + "".join(f"<tr><th scope='row'>{k}</th><td>{d}</td></tr>" for k, d in SHORTCUTS)
    + '</tbody></table></details>')

A11Y_JS = r"""
<script>
(() => {
  const $ = (q) => document.querySelector(q);
  let voiceOn = localStorage.getItem('bss49_voice') !== 'off';
  let greeted = false, lastKey = '', lastToast = '';
  const HELP = '단축키 안내입니다. 알트 오, 영상 열기. 알트 에스, 해설 만들기. 알트 엑스, 중지. '
    + '알트 알, 지금 상태. 알트 피, 재생과 일시 정지. 알트 엔과 알트 비, 다음 해설과 이전 해설. '
    + '알트 제이와 알트 엘, 10초 뒤로와 앞으로. 알트 1부터 5, 메뉴 이동. '
    + '알트 브이, 음성 명령. 알트 엠, 음성 안내 켜고 끄기.';

  function speak(text, force) {
    if (!text) return;
    const live = $('#a11y-live');
    if (live) { live.textContent = ''; setTimeout(() => { live.textContent = text; }, 50); }
    if ((!voiceOn && !force) || !('speechSynthesis' in window)) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'ko-KR'; u.rate = 1.1;
    const v = speechSynthesis.getVoices().find(v => v.lang && v.lang.startsWith('ko'));
    if (v) u.voice = v;
    speechSynthesis.speak(u);
  }
  function greet() {
    if (greeted) return; greeted = true;
    speak('판서 강의 음성 해설 프로그램입니다. 알트 오로 영상을 열고, 알트 에스로 해설을 만듭니다. '
      + '단축키 안내는 알트 에이치입니다. 화면 낭독기를 쓰시면 알트 엠으로 음성 안내를 끌 수 있습니다.');
  }
  function setVoice(on) {
    voiceOn = on; localStorage.setItem('bss49_voice', on ? 'on' : 'off');
    const b = $('#a11y-voice');
    if (b) { b.textContent = on ? '음성 안내 켜짐' : '음성 안내 꺼짐'; b.setAttribute('aria-pressed', on); }
    speak(on ? '음성 안내를 켰습니다.' : '음성 안내를 껐습니다.', true);
  }
  const click = (sel) => { const el = $(sel); if (el && el.offsetParent !== null) { el.click(); return true; } return false; };
  const audio = () => $('#lecture-audio');
  const cues = () => [...document.querySelectorAll('.cues .cue')].map(b => ({ t: +b.dataset.t, label: b.textContent }));
  const mmss = (s) => `${Math.floor(s / 60)}분 ${Math.floor(s % 60)}초`;

  function status() {
    const a = audio();
    if (a && !a.paused) { speak(`재생 중, ${mmss(a.currentTime)}`); return; }
    const p = $('.prog');
    if (!p) { speak('준비되었습니다.'); return; }
    const d = p.querySelector('.detail');
    speak(d ? d.innerText.replace('·', ',') : p.innerText);
  }
  function openVideo() {
    const inp = $('#video input[type=file]');
    if (inp) { inp.click(); speak('영상 파일을 고르세요.'); }
    else speak('이미 영상이 올라가 있습니다. 바꾸려면 영상 칸의 지우기 버튼을 누르세요.');
  }
  function start() {
    if (!click('#go')) { speak('지금은 시작할 수 없습니다.'); return; }
    const b = $('#go'); if (b && b.disabled) speak('이미 변환하는 중입니다.');
  }
  function stopRun() { if (!click('#stop')) speak('진행 중인 변환이 없습니다.'); }
  function playPause() {
    const a = audio(); if (!a) { speak('아직 결과가 없습니다.'); return; }
    if (a.paused) { a.play(); } else { a.pause(); speak(`일시 정지, ${mmss(a.currentTime)}`); }
  }
  function seek(d) { const a = audio(); if (a) a.currentTime = Math.max(0, a.currentTime + d); }
  function jump(dir) {
    const a = audio(), cs = cues(); if (!a || !cs.length) { speak('아직 결과가 없습니다.'); return; }
    const now = a.currentTime;
    const c = dir > 0 ? cs.find(c => c.t > now + 0.5) : [...cs].reverse().find(c => c.t < now - 2);
    if (!c) { speak(dir > 0 ? '마지막 해설입니다.' : '첫 해설입니다.'); return; }
    a.currentTime = c.t; speak(c.label); setTimeout(() => a.play(), 1200);
  }
  function menu(i) {
    if (click('#nav' + i)) speak(['변환하기', '장면별 해설', '낭독 대본', '추출한 판서', '진행 기록'][i] + ' 화면입니다.');
  }

  // 음성 명령 (크롬, 엣지의 음성 인식)
  const COMMANDS = [
    [/열|파일|올려/, openVideo], [/시작|만들|변환/, start], [/중지|그만|취소/, stopRun],
    [/다음/, () => jump(1)], [/이전|앞 해설/, () => jump(-1)],
    [/재생|들려|멈춰|정지|일시/, playPause], [/상태|어디|얼마/, status],
    [/도움|단축키|안내/, () => speak(HELP, true)],
  ];
  function listen() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { speak('이 브라우저는 음성 명령을 지원하지 않습니다. 크롬이나 엣지를 쓰세요.', true); return; }
    speechSynthesis.cancel();
    const r = new SR(); r.lang = 'ko-KR'; r.interimResults = false; r.maxAlternatives = 3;
    r.onresult = (e) => {
      const said = [...e.results[0]].map(x => x.transcript).join(' ');
      const hit = COMMANDS.find(([re]) => re.test(said));
      if (hit) hit[1](); else speak(`'${said}'는 모르는 명령입니다. 시작, 재생, 다음 해설, 상태처럼 말해 주세요.`, true);
    };
    r.onerror = () => speak('말소리를 듣지 못했습니다.', true);
    r.start(); speak('말씀하세요.', true);
  }

  document.addEventListener('keydown', (e) => {
    greet();
    if (!e.altKey || e.ctrlKey || e.metaKey) return;
    const k = e.code;
    const map = {
      KeyO: openVideo, KeyS: start, KeyX: stopRun, KeyR: status, KeyP: playPause,
      KeyN: () => jump(1), KeyB: () => jump(-1), KeyJ: () => seek(-10), KeyL: () => seek(10),
      KeyV: listen, KeyM: () => setVoice(!voiceOn), KeyH: () => speak(HELP, true),
    };
    let fn = map[k];
    const m = /^Digit([1-5])$/.exec(k);
    if (m) fn = () => menu(+m[1] - 1);
    if (fn) { e.preventDefault(); fn(); }
  }, true);
  document.addEventListener('click', (e) => {
    greet();
    const c = e.target.closest && e.target.closest('.cue');
    if (c) { const a = audio(); if (a) { a.currentTime = +c.dataset.t; a.play(); } }
    if (e.target.id === 'a11y-voice') setVoice(!voiceOn);
    if (e.target.id === 'a11y-listen') listen();
  }, true);
  document.addEventListener('change', (e) => {
    if (e.target.matches && e.target.matches('#video input[type=file]') && e.target.files.length)
      speak(`${e.target.files[0].name} 영상을 올렸습니다. 알트 에스를 누르면 해설을 만듭니다.`);
  }, true);

  // 진행 상황이 바뀌면 읽는다 (단계가 바뀔 때, 끝났을 때만)
  new MutationObserver(() => {
    const p = $('.prog[data-key]');
    if (p && p.dataset.key !== lastKey) { lastKey = p.dataset.key; speak(p.dataset.say); }
    document.querySelectorAll('.toast-body, [data-testid="toast-body"]').forEach(t => {
      const txt = t.innerText.trim();
      if (txt && txt !== lastToast && !txt.startsWith('변환이 끝났습니다')) { lastToast = txt; speak(txt); }
    });
    const b = $('#a11y-voice');
    if (b && b.textContent !== (voiceOn ? '음성 안내 켜짐' : '음성 안내 꺼짐')) {
      b.textContent = voiceOn ? '음성 안내 켜짐' : '음성 안내 꺼짐'; b.setAttribute('aria-pressed', voiceOn);
    }
  }).observe(document.documentElement, { childList: true, subtree: true, attributes: true,
                                         attributeFilter: ['data-key'] });
})();
</script>
"""

HEAD = ('<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard/'
        'dist/web/static/pretendard.css">') + A11Y_JS

HAS_SERVER_KEY = bool(server_key())
KEY_HELP = ("[Google AI Studio](https://aistudio.google.com/apikey)에서 무료로 발급 · "
            "서버에 저장하지 않음" + (" · 비워 두면 이 컴퓨터의 키 사용" if HAS_SERVER_KEY else ""))
IDLE_CARD = ('<div class="prog idle"><p>아직 변환한 영상이 없습니다.</p>'
             '<p>강의 영상을 올린 뒤 <b>해설 만들기</b>를 누르면 '
             '진행 상황과 결과 mp3가 여기에 나옵니다.</p></div>')
GO_LABEL = "해설 만들기"
VIEWS = ["변환하기", "장면별 해설", "낭독 대본", "추출한 판서", "진행 기록"]

with gr.Blocks(title=TITLE, fill_width=True) as demo:
    saved_key = gr.BrowserState("", storage_key="bss49_gemini_key")

    gr.HTML(f"""<header id="topbar"><div><h1>{TITLE}</h1>
      <p>판서 강의 영상을 올리면 판서 해설이 들어간 mp3로 바꿔 드립니다.</p></div>
      <div class="team">부산과학고등학교<br>판서 해설 연구팀</div></header>""", padding=False)
    gr.HTML(A11Y_BAR, padding=False)

    with gr.Row(equal_height=False, elem_id="layout"):
        # 화면 왼쪽: 메뉴
        with gr.Column(scale=0, min_width=190, elem_id="sidenav"):
            gr.HTML('<p class="navhead">메뉴</p>', padding=False)
            nav = [gr.Button(name, variant="primary" if i == 0 else "secondary", size="md",
                             elem_id=f"nav{i}")
                   for i, name in enumerate(VIEWS)]

        # 화면 오른쪽: 고른 메뉴의 내용
        with gr.Column(scale=1, elem_id="viewer"):
            with gr.Column(visible=True) as v_main:
                with gr.Row(equal_height=False):
                    # 입력
                    with gr.Column(scale=5, variant="panel"):
                        gr.Markdown('### <span class="num">1</span>강의 영상', elem_classes="ptitle")
                        video = gr.Video(show_label=False, sources=["upload"], height=250,
                                         elem_id="video")
                        ex = os.path.join(HERE, 'input', 'graph.mp4')
                        if os.path.exists(ex):
                            gr.Examples([[ex]], inputs=[video], label="예시 영상")
                        with gr.Accordion("Gemini API 키" + (" (선택)" if HAS_SERVER_KEY else " (필수)"),
                                          open=not HAS_SERVER_KEY) as key_acc:
                            with gr.Row(equal_height=True):
                                key_box = gr.Textbox(show_label=False, type="password", scale=3,
                                                     placeholder="API 키를 붙여 넣으세요")
                                remember = gr.Checkbox(label="이 브라우저에 기억", value=False, scale=2)
                            gr.Markdown(KEY_HELP, elem_classes="note")
                        with gr.Row():
                            go = gr.Button(GO_LABEL, variant="primary", elem_id="go", scale=4)
                            stop = gr.Button("중지", variant="stop", elem_id="stop", scale=1,
                                             visible=False)

                    # 진행과 결과
                    with gr.Column(scale=6, variant="panel"):
                        gr.Markdown('### <span class="num">2</span>진행 상황과 결과', elem_classes="ptitle")
                        o_prog = gr.HTML(IDLE_CARD)
                        with gr.Column(visible=False) as results:
                            a_det = gr.HTML("", padding=False)
                            downloads = gr.File(label="파일 내려받기 (mp3, 낭독 대본)",
                                                file_count="multiple", interactive=False, height=140)

            with gr.Column(visible=False, variant="panel") as v_scene:
                gr.Markdown("### 장면별 해설", elem_classes="ptitle")
                gallery = gr.Gallery(show_label=False, columns=4, height="auto", object_fit="contain")
                commentary = gr.Markdown("변환이 끝나면 장면마다 판서 사진과 해설이 나옵니다.")
            with gr.Column(visible=False, variant="panel") as v_script:
                gr.Markdown("### 낭독 대본", elem_classes="ptitle")
                script = gr.Textbox(show_label=False, lines=18, max_lines=40, interactive=False,
                                    buttons=["copy"], placeholder="변환이 끝나면 낭독 대본이 나옵니다.")
            with gr.Column(visible=False, variant="panel") as v_board:
                gr.Markdown("### 추출한 판서", elem_classes="ptitle")
                board = gr.Image(show_label=False, interactive=False, type="filepath", height=520)
            with gr.Column(visible=False, variant="panel") as v_log:
                gr.Markdown("### 진행 기록", elem_classes="ptitle")
                o_log = gr.Textbox(show_label=False, lines=22, max_lines=22, autoscroll=True,
                                   interactive=False, placeholder="변환을 시작하면 처리 기록이 나옵니다.")
    panes = [v_main, v_scene, v_script, v_board, v_log]

    def show_view(i):
        return ([gr.update(visible=j == i) for j in range(len(panes))]
                + [gr.update(variant="primary" if j == i else "secondary") for j in range(len(nav))])
    for i, btn in enumerate(nav):
        btn.click(lambda i=i: show_view(i), outputs=panes + nav, show_progress="hidden",
                  queue=False)

    gr.HTML('<p class="foot">부산과학고등학교 판서 해설 연구팀 · Gemini, Whisper, YOLOv8, Edge TTS 사용</p>', padding=False)

    R = dict(results=results, a_det=a_det, downloads=downloads, script=script,
             board=board, gallery=gallery, commentary=commentary, saved=saved_key, go=go, stop=stop)

    # 저장해 둔 키를 불러온다 (그 사람의 브라우저에만 있는 값). 키가 있으면 키 칸은 접는다
    demo.load(lambda k: (k or "", bool(k), gr.update(open=not (k or HAS_SERVER_KEY))),
              inputs=[saved_key], outputs=[key_box, remember, key_acc])
    remember.change(lambda on, k: k.strip() if on else "", inputs=[remember, key_box],
                    outputs=[saved_key])

    job = go.click(run, inputs=[video, key_box, remember, saved_key],
                   outputs=[o_prog, o_log, *R.values()], show_progress="hidden",
                   concurrency_limit=1, concurrency_id="pipeline")

    def on_stop():
        gr.Info("중지했습니다.")
        return (progress_html(0, 0, "중지했습니다", "error"),
                gr.update(value=GO_LABEL, interactive=True), gr.update(visible=False))
    stop.click(on_stop, outputs=[o_prog, go, stop], cancels=[job])


if __name__ == "__main__":
    lan = os.environ.get('WEB_LAN') == '1'
    demo.queue(max_size=20, default_concurrency_limit=1).launch(
        theme=THEME, css=CSS, head=HEAD,
        server_name="0.0.0.0" if (lan or ON_SPACES) else "127.0.0.1",
        inbrowser=not ON_SPACES, allowed_paths=[JOBS],
        max_file_size="1gb", footer_links=[])
