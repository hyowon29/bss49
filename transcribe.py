"""
2-4단계: 강사 음성 받아쓰기 (faster-whisper, 내 컴퓨터에서 실행).

이 모듈은 board_pipeline.py 가 설정을 ctx 에 넘긴 뒤에 불러온다.
"""
# ==========================================
# 2-4단계: 강사 음성 받아쓰기 (① 강사 말 활용)
# (장면 해설 요청에 강사 말을 함께 보내므로 2-3단계보다 먼저 한다)
# ==========================================
# 판서와 강사 말을 시간축으로 맞춰 보기 위해 강의 소리를 받아쓴다.
# faster-whisper 를 내 컴퓨터에서 돌리므로 Gemini 를 쓰지 않는다.
#   pip install faster-whisper   (처음 실행 시 음성 인식 모델을 내려받는다)

from ctx import (RUN_TRANSCRIBE, SCENE_REUSE, VIDEO_PATH, WHISPER_MODEL, fmt_time, json, os, out,
                 same_video)  # noqa: F401


# 판서와 강사 말을 시간축으로 맞춰 보기 위해 강의 소리를 받아쓴다.
# faster-whisper 를 내 컴퓨터에서 돌리므로 Gemini 를 쓰지 않는다.
#   pip install faster-whisper   (처음 실행 시 음성 인식 모델을 내려받는다)
TRANSCRIPT_FILE = out('transcript.json')
def load_transcript():
    if not os.path.exists(TRANSCRIPT_FILE):
        return None
    with open(TRANSCRIPT_FILE, encoding='utf-8') as f:
        return json.load(f)


def run():
    """이 단계를 실행한다 (board_pipeline.py 가 부른다)"""
    if RUN_TRANSCRIBE:
        print("\n🎙️ [2-4단계] 강사 음성을 받아씁니다...")
        old = load_transcript()
        if old and same_video(old.get('video'), VIDEO_PATH) and old.get('model') == WHISPER_MODEL \
                and SCENE_REUSE:
            print(f"  ♻️ 이전 받아쓰기를 재사용합니다 ({len(old['segments'])}문장)")
        elif not os.path.exists(VIDEO_PATH):
            print(f"❌ 강의 영상을 찾을 수 없습니다: {VIDEO_PATH}")
        else:
            try:
                os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
                from faster_whisper import WhisperModel
                stt = WhisperModel(WHISPER_MODEL, device='cpu', compute_type='int8')
                segs, info = stt.transcribe(VIDEO_PATH, language='ko', vad_filter=True,
                                            word_timestamps=True)
                segments = [{'start': round(s.start, 2), 'end': round(s.end, 2),
                             'text': s.text.strip(),
                             'words': [{'start': round(w.start, 2), 'end': round(w.end, 2),
                                        'word': w.word.strip()} for w in (s.words or [])]}
                            for s in segs]
                with open(TRANSCRIPT_FILE, 'w', encoding='utf-8') as f:
                    json.dump({'video': str(VIDEO_PATH), 'model': WHISPER_MODEL,
                               'segments': segments}, f, ensure_ascii=False, indent=2)
                if segments:
                    print(f"  📝 {len(segments)}문장 받아씀 → {TRANSCRIPT_FILE}")
                    for s in segments[:5]:
                        print(f"     [{fmt_time(s['start'])}] {s['text']}")
                else:
                    print("  ℹ️ 말소리가 없습니다. 강사 말 활용 기능은 건너뜁니다.")
            except ImportError:
                print("❌ 음성 인식 패키지가 없습니다: pip install faster-whisper")
            except Exception as e:
                print(f"❌ 받아쓰기 실패: {e}")
