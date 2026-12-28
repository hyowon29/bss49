"""
ffmpeg 로 하는 소리·영상 처리: 입력 검사, 길이 읽기, 음성 공백(쉼) 찾기.

ffmpeg 는 시스템에 설치하지 않고 파이썬 패키지(imageio-ffmpeg)에 든 것을 쓴다.
  pip install imageio-ffmpeg
"""
import re
import subprocess

import numpy as np


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("ffmpeg가 없습니다. 'pip install imageio-ffmpeg' 로 설치하세요.")


def run_ffmpeg(args):
    """ffmpeg 실행. 진행 메시지(stderr)를 돌려준다. 실패하면 마지막 줄을 보여준다."""
    proc = subprocess.run([ffmpeg_exe(), '-hide_banner', '-y'] + args,
                          capture_output=True, text=True,
                          encoding='utf-8', errors='replace')
    if proc.returncode != 0:
        tail = '\n'.join(proc.stderr.strip().splitlines()[-5:])
        raise RuntimeError(f"ffmpeg 실패:\n{tail}")
    return proc.stderr


def probe_media(path):
    """
    0단계 입력 검사용. ffmpeg 로 길이·영상 트랙·소리 트랙을 읽는다.
    반환: {'duration': 초 또는 None, 'video': 설명 또는 None, 'audio': 설명 또는 None}
    """
    proc = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', path],
                          capture_output=True, text=True, encoding='utf-8', errors='replace')
    info = {'duration': None, 'video': None, 'audio': None}
    m = re.search(r'Duration:\s*(\d+):(\d+):([\d.]+)', proc.stderr)
    if m:
        h, mi, s = m.groups()
        info['duration'] = int(h) * 3600 + int(mi) * 60 + float(s)
    for kind in ('Video', 'Audio'):
        m = re.search(rf'Stream #\S+.*?{kind}:\s*(.+)', proc.stderr)
        if m:
            info[kind.lower()] = m.group(1).strip()[:80]
    return info


def media_duration(path):
    """오디오·영상 길이(초). ffmpeg가 출력하는 'Duration: 00:00:12.34' 를 읽는다."""
    proc = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', path],
                          capture_output=True, text=True,
                          encoding='utf-8', errors='replace')
    m = re.search(r'Duration:\s*(\d+):(\d+):([\d.]+)', proc.stderr)
    if not m:
        raise RuntimeError(f"길이를 읽을 수 없습니다: {path}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def frame_db(path, sr=16000, hop=320):
    """소리를 20ms 조각으로 나눠 조각마다 크기(dB)를 잰다."""
    proc = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', path, '-vn',
                           '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'],
                          capture_output=True)
    pcm = np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768
    n = len(pcm) // hop
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(pcm[:n * hop].reshape(n, hop) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-6)


def speech_level_db(path):
    """말소리 크기 = 20ms 조각 크기의 상위 10% 값. 해설 음량을 강의에 맞추는 데 쓴다."""
    db = frame_db(path)
    return float(np.percentile(db, 90)) if len(db) else None


def make_chime(path, level_db=-20.0, sr=48000):
    """
    해설 앞에 넣을 짧은 알림음(두 음, 약 0.5초)을 wav 로 만든다.
    크기는 강의 말소리(level_db)보다 4dB 작게 맞춘다.
    """
    import wave

    def tone(f, d):
        t = np.arange(int(d * sr)) / sr
        return np.sin(2 * np.pi * f * t) * np.minimum(1, t / 0.01) * np.exp(-t * 9)

    x = np.concatenate([tone(988, 0.16), tone(1319, 0.22), np.zeros(int(0.12 * sr))])
    amp = min(0.5, 10 ** ((level_db - 4) / 20) * 1.41)
    pcm = (x / np.abs(x).max() * amp * 32767).astype(np.int16)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def find_pauses(video_path, mode='adaptive', min_sec=0.3, noise_db=-35,
                speech_drop_db=28, floor_margin_db=3):
    """
    강사 말이 끊기는 구간 [(시작, 끝), ...]

    mode = 'adaptive' (기본): 영상마다 쉼 기준을 따로 정한다.
      고정 기준(-35dB)은 녹음이 작은 강의에선 말소리까지 쉼으로, 잡음이 큰
      강의에선 진짜 쉼도 못 잡는다. 그래서 소리를 20ms 조각으로 나눠 크기(dB)를 재고
        말소리 크기 = 상위 10% 값, 바닥 소음 = 하위 5% 값
        쉼 기준   = 말소리 크기 - speech_drop_db
                    (단, 바닥 소음 + floor_margin_db 보다 낮아지지 않게)
      이 기준보다 작은 조각이 min_sec 이상 이어지면 쉼으로 본다.
      (검증: 물리 강의 3분에서 쉼 가운데가 말소리 안에 떨어진 비율 17% → 7%)
    mode = 'fixed': 예전 방식 (noise_db 고정)
    """
    if mode == 'fixed':
        log = run_ffmpeg(['-i', video_path, '-vn', '-af',
                          f'silencedetect=n={noise_db}dB:d={min_sec}',
                          '-f', 'null', '-'])
        starts = [float(x) for x in re.findall(r'silence_start:\s*([\d.]+)', log)]
        ends = [float(x) for x in re.findall(r'silence_end:\s*([\d.]+)', log)]
        return list(zip(starts, ends))

    sr, hop = 16000, 320                                   # 20ms 조각
    db = frame_db(video_path, sr, hop)
    n = len(db)
    if n == 0:
        return []
    speech, floor = np.percentile(db, 90), np.percentile(db, 5)
    thr = max(speech - speech_drop_db, floor + floor_margin_db)
    print(f"  🔈 쉼 기준: 말소리 {speech:.0f}dB, 바닥 소음 {floor:.0f}dB → {thr:.0f}dB 아래를 쉼으로 봄")
    quiet = db < thr
    pauses, i, min_len = [], 0, int(round(min_sec * sr / hop))
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if j - i >= min_len:
                pauses.append((round(i * hop / sr, 2), round(j * hop / sr, 2)))
            i = j
        else:
            i += 1
    return pauses


def find_cut(target, deadline, pauses, sentence_ends, total, window=2.0):
    """
    해설을 넣을 자리: target(넣고 싶은 시각) 이후 deadline(다음 판서 설명이 시작되기 전)
    안에서 가장 이른 곳을 다음 순서로 찾는다.
      1) 강사 문장이 끝나는 곳의 쉼     2) 0.35초 이상의 쉼
      3) 쉼은 없지만 문장이 끝나는 곳    4) target ±window 안의 가장 가까운 쉼
    반환: (자를 시각, 어떤 자리인지)
    """
    lo = max(0.0, target - 0.6)
    hi = min(total, max(deadline, target + 0.5) + 0.3)
    sil = [(a, b) for a, b in pauses if lo <= (a + b) / 2 <= hi]
    at_end = [(a, b) for a, b in sil if any(abs(e - a) < 0.8 for e in sentence_ends)]
    if at_end:
        a, b = min(at_end)
        return (a + b) / 2, '문장 끝 쉼'
    longer = [(a, b) for a, b in sil if b - a >= 0.35]
    if longer:
        a, b = min(longer)
        return (a + b) / 2, '쉼'
    e_in = [e for e in sentence_ends if lo <= e <= hi]
    if e_in:
        return min(e_in), '문장 끝(쉼 없음)'
    t, ok = snap_to_pause(target, pauses, window)
    return t, ('가까운 쉼' if ok else '쉼 없음')


def snap_to_pause(t, pauses, window):
    """장면 시각 t 근처(±window 초)에 쉼이 있으면 그 가운데로 옮긴다."""
    best = None
    for a, b in pauses:
        mid = (a + b) / 2
        if abs(mid - t) <= window and (best is None or abs(mid - t) < abs(best - t)):
            best = mid
    return (best, True) if best is not None else (t, False)
