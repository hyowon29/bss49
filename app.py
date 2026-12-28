# -*- coding: utf-8 -*-
"""
판서 해설 프로그램 - 화면(버튼으로 쓰기)

board_pipeline.py 를 따로 실행하고 그 진행 메시지를 창에 보여 준다.
동영상 첨부 → 진행 막대·기록 → 결과 mp3 바로 듣기·저장, 중지, API 키 설정

  실행: python app.py   (또는 run_app.bat 더블클릭)
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, 'board_config.json')
TITLE = "판서 강의 음성 해설 프로그램"
VIDEO_TYPES = [("동영상 파일", "*.mp4 *.mkv *.avi *.mov *.wmv *.webm *.m4v"), ("모든 파일", "*.*")]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 결과 파일 (output/<영상 이름>/ 안)
MP3_DETAILED = 'lecture_with_commentary.mp3'
SCRIPT_FILE = 'narration_script.txt'

# 진행 메시지 → (진행률, 상태 문구). 실제 실행 순서: 0 → 1 → 2-4 → 2-3 → 4-2
STAGES = [
    (r'\[0단계\]', 2, '① 입력 영상 검사'),
    (r'\[1단계\]', 4, '② 판서 추출과 장면 나누기'),
    (r'1단계 완료', 45, '② 판서 추출 완료'),
    (r'\[2-4단계\]', 46, '③ 강사 음성 받아쓰기 (Whisper)'),
    (r'\[2-3단계\]', 58, '④ 장면별 판서 해설 (Gemini)'),
    (r'➕ 장면', 0, '④ 빠진 내용 보충'),
    (r'\[4-2단계\]', 80, '⑤ 해설 음성 만들기·강의에 끼워 넣기'),
    (r'✅ \[자세히\]', 98, '⑥ 해설본 저장'),
]
STAGE1 = (4, 45)      # 판서 추출 구간의 진행률 범위 (프레임 수로 채운다)
SCENES = (58, 78)     # 장면 해설 구간의 진행률 범위 (해설한 장면 수로 채운다)


def load_cfg():
    try:
        with open(CONFIG, encoding='utf-8-sig') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def save_cfg(cfg):
    with open(CONFIG, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def frame_count(path):
    """영상의 전체 프레임 수 (판서 추출 진행률 계산용). 모르면 0"""
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return max(n, 0)
    except Exception:   # noqa: BLE001
        return 0


def fmt_elapsed(sec):
    sec = int(sec)
    return f"{sec // 60}분 {sec % 60:02d}초" if sec >= 60 else f"{sec}초"


class App:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()
        self.proc = None
        self.video = None
        self.run_cfg = None
        self.started = None
        self._stopped = False
        root.title(TITLE)
        root.geometry("780x680")
        root.minsize(580, 540)
        font = "맑은 고딕"
        style = ttk.Style()
        style.configure("Big.TButton", font=(font, 14, "bold"), padding=12)
        style.configure("Mid.TButton", font=(font, 11), padding=6)

        wrap = ttk.Frame(root, padding=20)
        wrap.pack(fill="both", expand=True)
        tk.Label(wrap, text=TITLE, font=(font, 20, "bold")).pack(pady=(4, 2))
        tk.Label(wrap, text="강의 영상의 판서를 음성 해설로 바꿔 강의 오디오에 넣어 줍니다",
                 font=(font, 10), fg="#555").pack(pady=(0, 14))

        self.btn_pick = ttk.Button(wrap, text="🎬  동영상 파일 첨부하기  (Ctrl+O)",
                                   style="Big.TButton", command=self.pick)
        self.btn_pick.pack(fill="x")
        self.btn_pick.focus_set()

        opt = ttk.Frame(wrap)
        opt.pack(fill="x", pady=(8, 0))
        self.lbl_file = tk.Label(opt, text="선택된 파일 없음", font=(font, 10), anchor="w")
        self.lbl_file.pack(side="left", fill="x", expand=True)
        self.var_preview = tk.BooleanVar(value=bool(load_cfg().get("_APP_SHOW_PREVIEW", False)))
        ttk.Checkbutton(opt, text="판서 추출 화면 보기", variable=self.var_preview,
                        command=self.save_preview_opt).pack(side="right")

        self.pbar = ttk.Progressbar(wrap, maximum=100)
        self.pbar.pack(fill="x", pady=(8, 4))
        stat = ttk.Frame(wrap)
        stat.pack(fill="x")
        self.lbl_status = tk.Label(stat, text="대기 중", font=(font, 10), anchor="w")
        self.lbl_status.pack(side="left", fill="x", expand=True)
        self.lbl_time = tk.Label(stat, text="", font=(font, 10), fg="#555", anchor="e")
        self.lbl_time.pack(side="right")

        self.logbox = ScrolledText(wrap, height=12, font=("Consolas", 9), state="disabled",
                                   wrap="word")
        self.logbox.pack(fill="both", expand=True, pady=8)

        # 결과 (변환이 끝나면 켜진다)
        res = ttk.LabelFrame(wrap, text=" 결과 ", padding=8)
        res.pack(fill="x", pady=(0, 8))
        self.result_btns = []
        for col, (label, cmd) in enumerate([
                ("▶  해설본 듣기", lambda: self.play(MP3_DETAILED)),
                ("💾  mp3 저장하기", self.save_mp3),
                ("📄  낭독 대본", lambda: self.play(SCRIPT_FILE))]):
            b = ttk.Button(res, text=label, style="Mid.TButton", command=cmd, state="disabled")
            b.grid(row=0, column=col, sticky="ew", padx=3)
            res.columnconfigure(col, weight=1)
            self.result_btns.append(b)

        row = ttk.Frame(wrap)
        row.pack(fill="x")
        ttk.Button(row, text="📁  결과 폴더 열기", style="Mid.TButton",
                   command=self.open_folder).pack(side="left", expand=True, fill="x", padx=(0, 4))
        self.btn_stop = ttk.Button(row, text="중지", style="Mid.TButton", command=self.stop,
                                   state="disabled")
        self.btn_stop.pack(side="left", padx=4)
        ttk.Button(row, text="API 키 설정", style="Mid.TButton",
                   command=self.ask_key).pack(side="left", padx=(4, 0))

        root.bind("<Control-o>", lambda e: self.pick())
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self.poll)
        root.after(1000, self.tick)
        self.log(f"결과 저장 위치: {os.path.join(HERE, 'output')}")

    # ---------- 화면 도우미
    def log(self, msg):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", msg + "\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def set_progress(self, p, text=None):
        if p:
            self.pbar["value"] = max(self.pbar["value"], min(p, 100))
        if text:
            self.lbl_status.config(text=text)

    def tick(self):
        if self.started and self.proc and self.proc.poll() is None:
            self.lbl_time.config(text="경과 " + fmt_elapsed(time.time() - self.started))
        self.root.after(1000, self.tick)

    def track(self, line):
        """진행 메시지 한 줄을 보고 진행률을 올린다"""
        for pat, p, text in STAGES:
            if re.search(pat, line):
                self.set_progress(p, text)
        m = re.search(r'\[프레임 (\d+)\]', line)
        if m and self.total_frames:
            done = min(int(m.group(1)) / self.total_frames, 1.0)
            self.set_progress(STAGE1[0] + (STAGE1[1] - STAGE1[0]) * done,
                              f"② 판서 추출과 장면 나누기 ({done * 100:.0f}%)")
        m = re.search(r'장면 (\d+)개, 강조', line)
        if m:
            self.scene_total = int(m.group(1))
        m = re.search(r'재사용합니다', line)
        if m:
            self.lbl_status.config(text="④ 장면별 판서 해설 (이전 해설 재사용)")
        m = re.search(r'── 장면 .+ 해설 요청 \((\d+)장', line)
        if m and self.scene_total:
            self.scene_done += int(m.group(1))
            done = min(self.scene_done / self.scene_total, 1.0)
            self.set_progress(SCENES[0] + (SCENES[1] - SCENES[0]) * done,
                              f"④ 장면별 판서 해설 (Gemini, {min(self.scene_done, self.scene_total)}"
                              f"/{self.scene_total}장면)")
        if '해설이 빠진 장면이' in line:
            self.missing_scenes = True

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log(val)
                    self.track(val)
                elif kind == "done":
                    self.finish(val)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def save_preview_opt(self):
        cfg = load_cfg()
        cfg["_APP_SHOW_PREVIEW"] = bool(self.var_preview.get())
        save_cfg(cfg)

    def ask_key(self):
        cfg = load_cfg()
        k = simpledialog.askstring("Gemini API 키", "Google AI Studio에서 발급받은 Gemini API 키:",
                                   initialvalue=cfg.get("GEMINI_API_KEY", ""), parent=self.root,
                                   show="*")
        if k is not None:
            cfg["GEMINI_API_KEY"] = k.strip()
            save_cfg(cfg)
            self.log("API 키를 board_config.json 에 저장했습니다. (이 파일은 다른 사람에게 주지 마세요)")

    def result_dir(self):
        if self.video:
            d = os.path.join(HERE, 'output', os.path.splitext(os.path.basename(self.video))[0])
            if os.path.isdir(d):
                return d
        d = os.path.join(HERE, 'output')
        os.makedirs(d, exist_ok=True)
        return d

    def open_folder(self):
        os.startfile(self.result_dir())

    def result_file(self, name):
        p = os.path.join(self.result_dir(), name)
        return p if os.path.exists(p) else None

    def play(self, name):
        p = self.result_file(name)
        if p:
            os.startfile(p)     # 기본 음악 재생기·메모장으로 연다
        else:
            messagebox.showinfo(TITLE, f"{name} 파일이 없습니다.")

    def save_mp3(self):
        stem = os.path.splitext(os.path.basename(self.video or 'lecture'))[0]
        src = self.result_file(MP3_DETAILED)
        if not src:
            return
        dst = filedialog.asksaveasfilename(
            title="해설본 저장 위치", initialfile=f"{stem}_판서해설.mp3",
            defaultextension=".mp3", filetypes=[("MP3 음성", "*.mp3")])
        if dst:
            shutil.copy2(src, dst)
            self.log(f"💾 해설본을 저장했습니다: {dst}")

    def update_result_buttons(self):
        det = self.result_file(MP3_DETAILED)
        for b, ok in zip(self.result_btns, [det, det, self.result_file(SCRIPT_FILE)]):
            b.config(state="normal" if ok else "disabled")

    # ---------- 실행
    def make_run_config(self):
        """
        이번 실행에만 쓰는 설정 파일을 임시로 만든다.
        board_config.json 의 내용에 '판서 추출 화면 보기' 선택만 덮어쓴다.
        API 키는 파일에 쓰지 않고 환경변수로 넘긴다.
        """
        cfg = {k: v for k, v in load_cfg().items() if not k.startswith('_')}
        key = cfg.pop("GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")
        cfg["SHOW_PREVIEW"] = bool(self.var_preview.get())
        fd, path = tempfile.mkstemp(prefix="board_run_", suffix=".json")
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return path, key

    def pick(self):
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo(TITLE, "이미 변환 중입니다. 끝난 뒤에 다시 시도해 주세요.")
            return
        if not (load_cfg().get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")):
            self.ask_key()
            if not load_cfg().get("GEMINI_API_KEY"):
                return
        path = filedialog.askopenfilename(title="강의 동영상 선택", filetypes=VIDEO_TYPES)
        if not path:
            return
        self.video = path
        self.total_frames = frame_count(path)
        self.scene_total = 0
        self.scene_done = 0
        self.missing_scenes = False
        self.lbl_file.config(text="선택된 파일: " + os.path.basename(path))
        self.pbar["value"] = 0
        self.lbl_status.config(text="시작하는 중...")
        self.lbl_time.config(text="")
        for b in self.result_btns:
            b.config(state="disabled")
        self.btn_pick.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.log("")
        self.log(f"▶ 변환 시작: {path}")
        self.run_cfg, key = self.make_run_config()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                   BOARD_CONFIG=self.run_cfg)
        if key:
            env["GEMINI_API_KEY"] = key
        self.started = time.time()
        # --force: 이미 끝낸 영상도 다시 처리. 이미 받은 장면 해설은 재사용하므로 Gemini 를 다시 쓰지 않는다
        self.proc = subprocess.Popen([sys.executable, "board_pipeline.py", path, "--force"],
                                     cwd=HERE, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", creationflags=NO_WINDOW)
        threading.Thread(target=self.read_output, daemon=True).start()

    def read_output(self):
        for line in self.proc.stdout:
            self.q.put(("log", line.rstrip()))
        self.q.put(("done", self.proc.wait()))

    def finish(self, code):
        self.btn_pick.config(state="normal")
        self.btn_stop.config(state="disabled")
        if self.run_cfg:
            try:
                os.remove(self.run_cfg)
            except OSError:
                pass
            self.run_cfg = None
        if self.started:
            self.lbl_time.config(text="걸린 시간 " + fmt_elapsed(time.time() - self.started))
        self.update_result_buttons()
        text = self.logbox.get("1.0", "end").split("▶ 변환 시작")[-1]
        failed = code != 0 or "실패 1건" in text or "❌" in text
        if (code is not None and code < 0) or self._stopped:
            self._stopped = False
            self.lbl_status.config(text="중지됨")
            self.log("■ 중지했습니다.")
        elif self.missing_scenes:
            self.lbl_status.config(text="해설이 빠진 장면이 있어 mp3를 만들지 않았습니다")
            messagebox.showwarning(
                TITLE, "일부 장면의 해설을 받지 못해 mp3를 만들지 않았습니다.\n\n"
                "Gemini 무료 사용량을 다 썼을 수 있습니다. 사용량은 한국 시간 오후 5시쯤 "
                "초기화됩니다.\n같은 영상을 다시 첨부하면 이미 받은 장면 해설은 재사용하고 "
                "빠진 장면만 새로 요청합니다.")
        elif failed:
            self.lbl_status.config(text="완료 (오류·경고 있음: 기록을 확인하세요)")
            messagebox.showwarning(TITLE, "처리 중 오류가 있었습니다. 창의 기록에서 ❌ 표시를 확인하세요.")
        else:
            self.pbar["value"] = 100
            self.lbl_status.config(text="변환 완료")
            try:
                import winsound
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:   # noqa: BLE001
                pass
            messagebox.showinfo("변환 완료",
                                "변환이 끝났습니다.\n\n"
                                "아래 '결과' 칸의 버튼으로 바로 들어 보거나 저장할 수 있습니다.")
            self.result_btns[0].focus_set()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self._stopped = True
            # 일괄 처리 자식 프로세스까지 함께 끈다
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                           capture_output=True, creationflags=NO_WINDOW)
            self.log("중지 요청을 보냈습니다.")

    def on_close(self):
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno(TITLE, "변환 중입니다. 정말 종료할까요?"):
                return
            self.stop()
        self.root.destroy()


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # 고해상도 화면에서 글자 선명하게
    except Exception:   # noqa: BLE001
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
