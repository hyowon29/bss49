"""
해설 결과 평가 보고서 (Gemini 를 쓰지 않는다).

    python eval_report.py                     ← output/ 아래 결과 폴더 전부
    python eval_report.py output/physics_3840 output/integral

결과 폴더(scene_commentary.json, timeline.json, mp3, *_cues.json)만으로 계산한다.
보고서는 output/eval_report.md 에 저장한다.

지표 (연구 '평가' 장의 해설 정확성·삽입 적절성 항목)
  해설 기준 위반
    - 그림을 봐야 아는 말 수 : '첫 번째 줄', '여기', '그림과 같은' 등 (기준 0)
    - 강사 행동 표현 수      : '강사', '~를 가리키며', '~라고 적었습니다' 등
    - 글자 색 단어 수        : '빨간 글씨', '흰색 분필' 등 (기준 5)
    - 문장부호 이름 수       : '쉼표', '물음표'를 읽은 것 (기준 5-1)
  해설 내용
    - 추론 문장 비율 : 이미지에 없고 AI 가 배경지식으로 덧붙인 문장 (교사 검토 대상)
    - 겹치는 문장 수 : 앞 장면 해설과 거의 같은 문장 (중복 해설)
  삽입 적절성
    - mp3 길이 비율        : 해설을 넣은 mp3 / 원본 강의
    - 쉼에 맞춘 비율        : 해설 위치를 강사 말의 쉼에 맞춘 비율
    - 말 도중 끼어듦 비율   : 해설이 들어간 원본 시각에 강사가 말하고 있던 비율
                              (faster-whisper 의 음성 구간 검출기로 따로 측정)
"""
import difflib
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # 같은 폴더의 모듈
from media_tools import ffmpeg_exe, media_duration  # noqa: E402
from speech_text import actor_refs, positional_refs  # noqa: E402

COLOR_WORDS = re.compile(r'(빨간|빨강|파란|파랑|노란|노랑|초록|녹색|연두|흰|흰색|하얀|분홍|주황|보라)\s*(색\s*)?'
                         r'(글씨|글자|분필|펜)')
PUNCT_NAMES = re.compile(r'(?<=[가-힣A-Za-z0-9])\s+(쉼표|물음표|느낌표|마침표)(?=[\s,.]|$)')


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.?!])\s+', text or '') if s.strip()]


def norm(s):
    return re.sub(r'[^가-힣A-Za-z0-9]', '', s)


def speech_mask(video, sr=16000):
    """10ms 칸마다 강사가 말하고 있는지 (faster-whisper 의 Silero VAD)"""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    pcm = subprocess.run([ffmpeg_exe(), '-hide_banner', '-i', video, '-vn', '-ac', '1',
                          '-ar', str(sr), '-f', 's16le', '-'], capture_output=True).stdout
    audio = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    mask = np.zeros(len(audio) // (sr // 100) + 1, bool)
    for s in get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0)):
        mask[s['start'] // (sr // 100):s['end'] // (sr // 100)] = True
    return mask


def evaluate(folder):
    sc_path = os.path.join(folder, 'scene_commentary.json')
    if not os.path.exists(sc_path):
        return None
    sc = json.load(open(sc_path, encoding='utf-8'))
    tl_path = os.path.join(folder, 'timeline.json')
    tl = json.load(open(tl_path, encoding='utf-8')) if os.path.exists(tl_path) else {}
    blocks = sorted(sc.get('scenes', []), key=lambda b: b['time_s'])
    r = {'name': os.path.basename(os.path.normpath(folder)), 'scenes': len(blocks),
         'mode': tl.get('mode', 'board'), 'duration': tl.get('duration_s') or sc.get('duration_s')}

    pos, actors, colors, puncts, repeats, n_sent, n_inf = [], [], [], [], [], 0, 0
    seen = []
    for b in blocks:
        text = (b.get('speech') or '') + ' ' + (b.get('brief') or '')
        pos += [(b['index'], p) for p in positional_refs(b)]
        actors += [(b['index'], p) for p in actor_refs(b)]
        colors += [(b['index'], m.group(0)) for m in COLOR_WORDS.finditer(text)]
        puncts += [(b['index'], m.group(1)) for m in PUNCT_NAMES.finditer(text)]
        items = b.get('speech_items') or [{'text': s, 'source': 'observed'} for s in sentences(b.get('speech'))]
        n_sent += len(items)
        n_inf += sum(1 for s in items if s.get('source') == 'inferred')
        for s in sentences(b.get('speech')):
            n = norm(s)
            if len(n) < 12:
                continue
            if any(difflib.SequenceMatcher(None, n, o).ratio() >= 0.85 for o in seen):
                repeats.append((b['index'], s))
            seen.append(n)
    r.update(positional=pos, actors=actors, colors=colors, puncts=puncts, repeats=repeats,
             sentences=n_sent, inferred=n_inf)

    # 삽입 적절성 (mp3 와 삽입 위치 기록이 있을 때)
    mp3 = os.path.join(folder, 'lecture_with_commentary.mp3')
    cues = os.path.join(folder, 'lecture_with_commentary_cues.json')
    if os.path.exists(mp3) and r['duration']:
        r['mp3_ratio'] = media_duration(mp3) / r['duration']
    brief = os.path.join(folder, 'lecture_with_commentary_brief.mp3')
    if os.path.exists(brief) and r['duration']:
        r['brief_ratio'] = media_duration(brief) / r['duration']
    if os.path.exists(cues) and tl.get('video') and os.path.exists(tl['video']):
        items = json.load(open(cues, encoding='utf-8'))
        mask = speech_mask(tl['video'])
        cut_in_speech = [it for it in items
                         if mask[max(0, int(it['cut_s'] * 100) - 5):int(it['cut_s'] * 100) + 5].any()]   # 삽입 지점 ±0.05초
        r.update(inserts=len(items), snapped=sum(1 for it in items if it['snapped']),
                 interrupt=len(cut_in_speech))
    return r


def pct(a, b):
    return f"{a / b:.0%}" if b else '-'


def report(results):
    lines = ["# 해설 평가 보고서", "",
             "eval_report.py 가 결과 폴더만으로 계산한 지표입니다 (Gemini 를 쓰지 않음).", "",
             "| 영상 | 방식 | 장면 | 그림을 봐야 아는 말 | 강사 행동 표현 | 글자 색 | 문장부호 이름 | 추론 문장 | 겹치는 문장 "
             "| mp3 길이 (자세히 / 짧게) | 쉼에 맞춤 | 말 도중 끼어듦 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        ratio = (f"{r['mp3_ratio']:.1f}배" if 'mp3_ratio' in r else '-') + ' / ' + \
                (f"{r['brief_ratio']:.1f}배" if 'brief_ratio' in r else '-')
        lines.append(
            f"| {r['name']} | {'화면 교체형' if r['mode'] == 'screen' else '판서형'} | {r['scenes']} "
            f"| {len(r['positional'])} | {len(r['actors'])} | {len(r['colors'])} | {len(r['puncts'])} "
            f"| {r['inferred']}/{r['sentences']} ({pct(r['inferred'], r['sentences'])}) "
            f"| {len(r['repeats'])} | {ratio} "
            f"| {pct(r.get('snapped', 0), r.get('inserts', 0)) if 'inserts' in r else '-'} "
            f"| {pct(r.get('interrupt', 0), r.get('inserts', 0)) if 'inserts' in r else '-'} |")
    lines.append("")
    for r in results:
        found = [('그림을 봐야 아는 말', r['positional']), ('강사 행동 표현', r['actors']),
                 ('글자 색', r['colors']),
                 ('문장부호 이름', r['puncts']), ('겹치는 문장', r['repeats'])]
        if any(v for _, v in found):
            lines.append(f"## {r['name']} — 고칠 곳\n")
            for title, v in found:
                for idx, what in v:
                    lines.append(f"- 장면 {idx} · {title}: {what}")
            lines.append("")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    folders = sys.argv[1:] or sorted(os.path.dirname(p) for p in glob.glob('output/*/scene_commentary.json'))
    results = [r for r in (evaluate(f) for f in folders) if r]
    text = report(results)
    os.makedirs('output', exist_ok=True)
    with open(os.path.join('output', 'eval_report.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    print("저장: output/eval_report.md")
