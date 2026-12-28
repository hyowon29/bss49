"""
2-3단계: 판서 장면별 해설 (Gemini). 검증·재요청, 강조 표시, 판서 읽기 자료.

이 모듈은 board_pipeline.py 가 설정을 ctx 에 넘긴 뒤에 불러온다.
"""
# ==========================================
# 2-3단계: 판서 장면별 해설 (영상 해설용)
# ==========================================
# 1단계가 만든 timeline.json 의 장면마다, 그때 완성된 판서 블록을 해설한다.
# 해설 규칙은 2-2단계와 같은 describe_figure 를 쓴다(유형 판별 → 유형별 규칙 →
# 관찰/추론 구분). 차이는 두 가지다.
#   - 글자만 있는 블록도 해설한다 (판서는 영상 말고 글자를 얻을 곳이 없다)
#   - 앞 장면에서 해설한 내용을 맥락으로 넘겨 같은 말을 반복하지 않게 한다
# 결과는 4·5단계가 장면 시각에 맞춰 음성을 만들고 영상에 끼워 넣는 데 쓴다.

from ctx import (SAVE_TACTILE_IMAGES, CLASSIFY_PROMPT, CLAUDE_MODEL, DETECT_EMPHASIS, DIAGRAM_PROMPT,
                 EMPHASIS_DELAY_SEC, EMPHASIS_MERGE_SEC, EMPHASIS_MIN_CHANGE, EMPHASIS_MIN_MARK,
                 EMPHASIS_MIN_UNDERLINE, FIGURE_BACKEND, FIGURE_COMMON_RULES, FIGURE_PROMPTS,
                 GEMINI_MODELS, GeminiQuotaExhausted, OUT_DIR, RECHECK_POSITIONAL,
                 REVEAL_TOL_SEC, RUN_FIGURE, RUN_SCENES, RUN_STAGE2, SAVE_AI_IMAGES,
                 SCENE_BATCH_PROMPT, SCENE_BATCH_SIZE, SCENE_PROMPT, SCENE_REUSE,
                 SEND_LECTURE_SPEECH, SPEECH_CONTEXT_AFTER_SEC, SPEECH_CONTEXT_MAX_CHARS,
                 SPEECH_CONTEXT_RULES, SPEECH_DROP_INFERRED, SPEECH_INFERRED_PREFIX,
                 SPEECH_MARK_INFERRED, TIMELINE_PATH, VERIFY_LINES, VERIFY_RETRY, VIDEO_PATH,
                 cv2, emphasis_verb, fmt_time, gemini_call, gemini_client, gemini_preflight,
                 image_to_part, json, np, os, out, plain_text, positional_refs, re, same_video,
                 spoken_ref, strip_unreadable, time, with_subject)  # noqa: F401
from nonvisual import normalize_structure, structure_speech, tactile_image  # noqa: E402
from transcribe import (load_transcript)  # noqa: F401
from speech_text import actor_refs
from prompts import SUPPLEMENT_PROMPT
import ctx as _ctx


def normalize_speech(raw):
    """
    AI가 돌려준 낭독문을 (낭독용 문자열, 문장별 근거 목록) 두 가지로 만든다.

    새 프롬프트는 [{"text": ..., "source": "observed|inferred"}, ...] 형태로
    문장을 쪼개 돌려준다. 하지만 예전 응답이나 파싱 실패 시에는 그냥
    문자열이 올 수도 있으므로 두 경우를 모두 받는다.

    API를 한 번 더 부르지 않는 것이 요점이다. 어차피 해설을 만들 때
    모델은 "이 문장이 그림에 있었는지"를 이미 알고 있으므로,
    그 판단을 같은 응답 안에 함께 적게 해서 공짜로 가져온다.
    """
    items = []
    if isinstance(raw, list):
        for s in raw:
            if isinstance(s, dict):
                text = strip_unreadable(str(s.get('text', '')))
                src = str(s.get('source', 'observed')).strip().lower()
            else:
                text, src = strip_unreadable(str(s)), 'observed'
            if not text:
                continue
            items.append({'text': text,
                          'source': 'inferred' if src.startswith('inf') else 'observed'})
    elif isinstance(raw, str) and raw.strip():
        # 옛 형식(문자열 하나). 근거를 알 수 없으므로 관찰로 간주해 둔다.
        items.append({'text': strip_unreadable(raw), 'source': 'observed'})

    spoken = []
    for it in items:
        if it['source'] == 'inferred':
            if SPEECH_DROP_INFERRED:
                continue
            if SPEECH_MARK_INFERRED:
                spoken.append(SPEECH_INFERRED_PREFIX + it['text'])
                continue
        spoken.append(it['text'])
    return ' '.join(spoken), items
def classify_figure(crop_bgr):
    """그림 영역의 종류를 먼저 판별한다. 유형마다 설명 규칙이 다르기 때문."""
    raw = gemini_call([image_to_part(crop_bgr), {'text': CLASSIFY_PROMPT}],
                      purpose='그림 종류 판별', json_mode=True, max_tokens=2000)
    try:
        data = json.loads(raw.replace('```json', '').replace('```', '').strip())
        return data.get('kind', 'diagram'), data.get('reason', '')
    except json.JSONDecodeError:
        return 'diagram', '판별 실패 — 기본값 사용'
def describe_figure(crop_bgr, kind=None, context='', allow_text=False):
    """
    잘라낸 그림 영역을 멀티모달 AI에 보내 구조 텍스트와 낭독문을 받는다.
    kind 를 주지 않으면 먼저 종류를 판별한 뒤 그 유형의 규칙을 적용한다.

    context   : 프롬프트 끝에 덧붙일 맥락 (앞 장면에서 해설한 내용 등)
    allow_text: True면 글자만 있는 영역('none')도 글자 판서 규칙으로 해설한다.
                판서 장면 해설에서 쓴다. False면 기존처럼 건너뛴다.
    """
    if kind is None:
        kind, reason = classify_figure(crop_bgr)
        print(f"     유형 판별: {kind} ({reason})")

    if kind == 'none':
        if not allow_text:
            return {'is_figure': False}
        kind = 'text'

    prompt = with_subject(
        FIGURE_PROMPTS.get(kind, DIAGRAM_PROMPT).format(common=FIGURE_COMMON_RULES))
    if context:
        prompt += '\n\n' + context

    if FIGURE_BACKEND == 'gemini':
        raw = gemini_call([image_to_part(crop_bgr), {'text': prompt}],
                          purpose=f'{kind} 해설 생성', json_mode=True)
    else:
        import base64
        import anthropic
        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise RuntimeError("환경변수 ANTHROPIC_API_KEY 가 없습니다.")
        ok, buf = cv2.imencode('.png', crop_bgr)
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=4000,
            messages=[{'role': 'user', 'content': [
                {'type': 'image', 'source': {'type': 'base64',
                                             'media_type': 'image/png', 'data': b64}},
                {'type': 'text', 'text': prompt}]}])
        raw = ''.join(b.text for b in resp.content if b.type == 'text')

    raw = raw.replace('```json', '').replace('```', '').strip()
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        print("    ⚠️ 해설 JSON 파싱 실패 — 응답 원문을 그대로 사용합니다.")
        result = {'is_figure': True, 'kind': kind, 'title': '(제목 없음)',
                  'structured': raw, 'speech': raw}

    result.setdefault('kind', kind)
    # 낭독문을 '읽을 글'과 '문장별 근거'로 분리한다
    spoken, items = normalize_speech(result.get('speech'))
    result['speech'] = spoken
    result['speech_items'] = items
    return result
def mark_focus(img, e):
    """
    '추가된 내용' 장면이면 새 판서가 몰린 영역에 주황색 상자를 그린 사본을 돌려준다.
    AI에게 '상자 안만 해설'하게 하려는 표시다 (검토용 이미지에는 그리지 않는다).
    반환: (AI에 보낼 이미지, 상자를 그렸는지)
    """
    fb, bb = e.get('focus_bbox'), e.get('bbox')
    if img is None or not fb or not bb:
        return img, False
    x1, y1 = fb[0] - bb[0], fb[1] - bb[1]
    x2, y2 = fb[2] - bb[0], fb[3] - bb[1]
    h, w = img.shape[:2]
    # 상자가 이미지 거의 전체면 표시할 의미가 없다
    if (x2 - x1) * (y2 - y1) >= 0.85 * w * h:
        return img, False
    out_img = img.copy()
    cv2.rectangle(out_img, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)),
                  (0, 140, 255), 3)                     # BGR 주황
    return out_img, True
def describe_scene(crop_bgr, context='', boxed=False):
    """
    판서 장면 블록 하나를 한 번의 호출로 해설한다 (SCENE_PROMPT 참고).
    Gemini가 아닌 백엔드면 기존 두 단계 방식(describe_figure)으로 처리한다.
    """
    if FIGURE_BACKEND != 'gemini':
        return describe_figure(crop_bgr, context=context, allow_text=True)

    prompt = with_subject(SCENE_PROMPT.format(common=FIGURE_COMMON_RULES))
    if boxed:
        prompt += "\n\n이 이미지에는 주황색 상자가 있습니다. 상자 안만 해설하세요."
    if context:
        prompt += '\n\n' + context
    raw = gemini_call([image_to_part(crop_bgr), {'text': prompt}],
                      purpose='장면 해설 생성', json_mode=True)
    raw = raw.replace('```json', '').replace('```', '').strip()
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        print("    ⚠️ 해설 JSON 파싱 실패 — 응답 원문을 그대로 사용합니다.")
        result = {'kind': 'text', 'title': '(제목 없음)',
                  'structured': raw, 'speech': raw}
    r = _finish_scene_result(result)
    r['model'] = gemini_client.LAST_GEMINI_MODEL
    return r
def _finish_scene_result(result):
    """AI 응답 하나를 다듬는다 (종류 확인, 낭독문·근거 분리, 짧은 해설 정리)"""
    if not isinstance(result, dict):
        result = {'kind': 'text', 'title': '(제목 없음)', 'structured': str(result),
                  'speech': str(result)}
    if result.get('kind') not in FIGURE_PROMPTS:
        result['kind'] = 'text'
    spoken, items = normalize_speech(result.get('speech'))
    # 노드·간선 연결 목록을 넣을 자리: 그 앞 문장 번호 (1부터). 문장에 표시해 두면
    # 보충 단계가 문장을 끼워 넣어도 자리가 밀리지 않는다
    try:
        at = int(result.get('structure_after') or 1)
    except (TypeError, ValueError):
        at = 1
    if items:
        items[max(1, min(at, len(items))) - 1]['structure_anchor'] = True
    result['speech'] = spoken
    result['speech_items'] = items
    result['brief'] = strip_unreadable(str(result.get('brief') or ''))
    return result
def supplement_batch(crops, results, boxed=None):
    """
    해설 보충 (SUPPLEMENT_PROMPT): 이미 받은 해설은 그대로 두고, 이미지에 있는데 해설에서
    빠진 그림·표시만 찾아 문장을 더한다. results 는 장면 결과 목록이며 제자리에서 고친다.
    반환: 장면마다 보충한 것의 이름 목록 (응답이 이상하면 None)
    """
    boxed = boxed or [False] * len(crops)
    parts = []
    for i, (c, b, r) in enumerate(zip(crops, boxed, results), 1):
        label = f'이미지 {i}' + (' (주황 상자 안이 해설할 영역)' if b else '')
        lines = '\n'.join(f"#{k} {it['text']}" for k, it in enumerate(r.get('speech_items') or [], 1))
        parts += [{'text': label}, image_to_part(c),
                  {'text': f'이미지 {i}의 지금 해설:\n{lines or "(없음)"}'}]
    parts.append({'text': with_subject(SUPPLEMENT_PROMPT.format(n=len(crops), common=FIGURE_COMMON_RULES))})
    raw = gemini_call(parts, purpose=f'장면 {len(crops)}개 해설 보충', json_mode=True)
    raw = raw.replace('```json', '').replace('```', '').strip()
    try:
        data = json.loads(raw)
        got = data.get('scenes') if isinstance(data, dict) else data
    except json.JSONDecodeError:
        print("    ⚠️ 보충 응답 JSON 파싱 실패 — 보충 없이 진행")
        return None
    if not isinstance(got, list) or len(got) != len(crops):
        print("    ⚠️ 보충 응답 개수 불일치 — 보충 없이 진행")
        return None
    found = []
    for r, g in zip(results, got):
        items = list(r.get('speech_items') or [])
        adds = []
        for a in (g.get('add') or []) if isinstance(g, dict) else []:
            if not isinstance(a, dict):
                continue
            text = strip_unreadable(str(a.get('text', ''))).strip()
            src = 'inferred' if str(a.get('source', '')).lower().startswith('inf') else 'observed'
            # 보충 문장도 같은 기준으로 거른다 (강사 행동·그림을 봐야 아는 말이 있으면 버림)
            if not text or actor_refs({'speech': text}) or positional_refs({'speech': text}):
                continue
            try:
                after = max(0, min(int(a.get('after', len(items))), len(items)))
            except (TypeError, ValueError):
                after = len(items)
            adds.append((after, {'text': text, 'source': src, 'supplement': True}))
        # 뒤쪽 자리부터 넣어야 앞 번호가 밀리지 않는다 (같은 자리면 받은 순서대로)
        for after, it in sorted(adds, key=lambda x: -x[0]):
            items.insert(after, it)
        if adds:
            r['speech_items'] = items
            r['speech'] = normalize_speech(items)[0]
        names = [str(m) for m in (g.get('missing') or [])] if isinstance(g, dict) else []
        r['supplemented'] = names if adds else []
        found.append(r['supplemented'])
    return found


def describe_scenes_batch(crops, context='', boxed=None):
    """
    판서 블록 여러 장을 한 번의 호출로 해설한다 (SCENE_BATCH_PROMPT 참고).
    boxed: 이미지마다 주황 상자를 그렸는지 (True면 '상자 안만 해설')
    반환: 블록 순서대로 결과 목록. 응답 개수가 맞지 않으면 None
    (그때는 부른 쪽이 한 장씩 다시 처리한다).
    """
    boxed = boxed or [False] * len(crops)
    if FIGURE_BACKEND != 'gemini' or len(crops) == 1:
        return [describe_scene(c, context=context, boxed=b) for c, b in zip(crops, boxed)]

    parts = []
    for i, (c, b) in enumerate(zip(crops, boxed), 1):
        label = f'이미지 {i}' + (' (주황 상자 안이 새로 추가된 부분)' if b else '')
        parts += [{'text': label}, image_to_part(c)]
    prompt = with_subject(SCENE_BATCH_PROMPT.format(n=len(crops), common=FIGURE_COMMON_RULES))
    if context:
        prompt += '\n\n' + context
    parts.append({'text': prompt})
    raw = gemini_call(parts, purpose=f'장면 {len(crops)}개 해설 생성', json_mode=True)
    raw = raw.replace('```json', '').replace('```', '').strip()
    try:
        data = json.loads(raw)
        scenes = data.get('scenes') if isinstance(data, dict) else data
    except json.JSONDecodeError:
        print("    ⚠️ 묶음 응답 JSON 파싱 실패")
        return None
    if not isinstance(scenes, list) or len(scenes) != len(crops):
        got = len(scenes) if isinstance(scenes, list) else '?'
        print(f"    ⚠️ 묶음 응답 개수 불일치 (보낸 {len(crops)}장 / 받은 {got}개)")
        return None
    out_list = [_finish_scene_result(s) for s in scenes]
    for r in out_list:
        r['model'] = gemini_client.LAST_GEMINI_MODEL     # 어느 모델이 해설했는지 장면마다 남긴다
    return out_list
# 1단계가 만든 timeline.json 의 장면마다, 그때 완성된 판서 블록을 해설한다.
# 해설 규칙은 2-2단계와 같은 describe_figure 를 쓴다(유형 판별 → 유형별 규칙 →
# 관찰/추론 구분). 차이는 두 가지다.
#   - 글자만 있는 블록도 해설한다 (판서는 영상 말고 글자를 얻을 곳이 없다)
#   - 앞 장면에서 해설한 내용을 맥락으로 넘겨 같은 말을 반복하지 않게 한다
# 결과는 4·5단계가 장면 시각에 맞춰 음성을 만들고 영상에 끼워 넣는 데 쓴다.
SCENE_COMMENTARY_FILE = out('scene_commentary.json')
def imread_any(path):
    """한글이 들어간 경로도 읽는다 (cv2.imread 는 윈도우에서 한글 경로를 못 읽는다)"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
def write_board_text(blocks, timeline):
    """
    세 층 결과 중 '판서 원문'과 '시각 자료 텍스트화'를 모은 읽기 자료를 만든다.
      board_text.md  : 교사·학생용 (장면 시각, 제목, 원문, 시각 자료 설명)
      board_text.txt : 점자 변환·화면낭독용 일반 글 (마크다운 기호 없음)
    mp3 는 '들으며 따라가는' 자료이고, 이 파일은 '나중에 다시 찾아 읽는' 자료다.
    판서 원문(ocr)이 없는 옛 해설은 구조 텍스트(structured)로 대신한다.
    """
    md_path, txt_path = out('board_text.md'), out('board_text.txt')
    dur = fmt_time(timeline.get('duration_s', 0))
    md = [f"# 판서 읽기 자료\n\n영상: {timeline.get('video')} ({dur})\n\n"
          "판서에 적힌 내용을 장면 순서대로 모았습니다. 수식은 적힌 기호 그대로 두었습니다.\n"]
    txt = [f"판서 읽기 자료. 영상 길이 {dur}."]
    for b in sorted(blocks, key=lambda b: b['time_s']):
        mm, ss = divmod(int(round(b['time_s'])), 60)
        title = b.get('title') or '판서'
        original = (b.get('ocr') or '').strip()
        md.append(f"\n## 장면 {b['index']} · {b['time']} — {title}\n")
        txt.append(f"\n장면 {b['index']}, {mm}분 {ss}초, {plain_text(title)}")
        if original:
            md.append("\n**판서 원문**\n\n```\n" + original + "\n```\n")
            txt.append(plain_text(original))
        elif b.get('structured'):
            md.append("\n**판서 내용** (원문 없음 — 구조 텍스트로 대신)\n\n" + b['structured'] + "\n")
            txt.append(plain_text(b['structured']))
        if original and b.get('kind') != 'text' and b.get('structured'):
            md.append("\n**시각 자료 설명**\n\n" + b['structured'] + "\n")
            txt.append("시각 자료 설명. " + plain_text(b['structured']))
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(''.join(md))
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt) + '\n')
    return md_path, txt_path
def file_hash(path):
    """파일 내용의 지문. 이름이 같아도 내용이 바뀐 장면 이미지를 가려내는 데 쓴다."""
    import hashlib
    try:
        with open(path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except OSError:
        return None
def scene_context(done):
    """앞 장면 해설 요약 → 프롬프트 맥락 문단"""
    if not done:
        return ("--- 강의 흐름 ---\n이 블록은 이 강의에서 처음 해설하는 판서입니다.")
    lines = ["--- 강의 흐름 ---",
             "이 블록은 칠판에 이어서 쓴 판서입니다. 앞에서 이미 해설한 블록은 다음과 같습니다.",
             "앞 블록의 내용을 다시 읽지 말고, 이 블록에 새로 적힌 것만 해설하세요."]
    for b in done:
        lines.append(f"- [{b['time']}] {b.get('title', '')}")
    return '\n'.join(lines)
def scene_speech(e, scenes, transcript, numbered=False):
    """
    장면 e 의 강사 말: 직전 장면의 완성 시각부터 이 장면 완성 뒤
    SPEECH_CONTEXT_AFTER_SEC 까지 걸치는 받아쓰기 문장들.
    반환: (시작, 끝, 글) — 말이 없으면 글이 ''.
    numbered=True 면 문장마다 '#번호 [시각]' 을 붙인다. 번호는 받아쓰기 전체에서의
    문장 순번이라, AI 가 돌려준 '설명한 문장 범위'를 그대로 시각으로 바꿀 수 있다.
    """
    before = [o['time_s'] for o in scenes if o['time_s'] < e['time_s']]
    t0 = max(before) if before else 0.0
    t1 = e['time_s'] + SPEECH_CONTEXT_AFTER_SEC
    segs = [(i, s) for i, s in enumerate((transcript or {}).get('segments', []))
            if s['end'] > t0 and s['start'] < t1 and s.get('text')]
    if numbered:
        parts = [f"#{i} [{fmt_time(s['start'])}] {s['text']}" for i, s in segs]
        # 장면 완성 무렵의 말이 가장 중요하므로 넘치면 앞 문장부터 뺀다
        while len(parts) > 1 and sum(len(x) for x in parts) > SPEECH_CONTEXT_MAX_CHARS:
            parts.pop(0)
        return t0, t1, '\n'.join(parts)
    text = ' '.join(s['text'] for _, s in segs).strip()
    if len(text) > SPEECH_CONTEXT_MAX_CHARS:
        text = '… ' + text[-SPEECH_CONTEXT_MAX_CHARS:].split(' ', 1)[-1]
    return t0, t1, text
def speech_context(chunk, scenes, transcript):
    """
    해설 요청에 붙일 '강사 말' 문단 (SPEECH_CONTEXT_RULES + 이미지별 강사 말).
    받아쓰기가 없거나 SEND_LECTURE_SPEECH 가 꺼져 있으면 ''.
    """
    if not SEND_LECTURE_SPEECH or not transcript:
        return ''
    lines = []
    for i, e in enumerate(chunk, 1):
        t0, t1, text = scene_speech(e, scenes, transcript, numbered=True)
        name = f"이미지 {i}" if len(chunk) > 1 else "이 이미지"
        span = f"[{fmt_time(t0)}~{fmt_time(min(t1, transcript.get('duration_s') or t1))}]"
        lines.append(f"{name} {span} 강사 말:\n" + (text if text else "(말 없음)"))
    return '\n\n' + SPEECH_CONTEXT_RULES + '\n' + '\n\n'.join(lines)
def explained_span(r, transcript):
    """
    AI 가 표시한 '이 블록을 설명한 강사 문장 범위'(#번호) → (시작 초, 끝 초) 또는 None.
    번호가 받아쓰기 범위를 벗어나면 맞는 쪽 하나만 쓴다.
    """
    segs = (transcript or {}).get('segments', [])
    try:
        a, b = int(r.get('speech_from', -1)), int(r.get('speech_to', -1))
    except (TypeError, ValueError):
        return None
    ok = [x for x in (a, b) if 0 <= x < len(segs)]
    if not ok:
        return None
    a, b = min(ok), max(ok)
    return round(segs[a]['start'], 2), round(segs[b]['end'], 2)
def block_ink(img):
    """블록 이미지 → 획 마스크 (조명 평탄화 후 적응 이진화, 작은 점 제거)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (31, 31), 0).astype(np.float32)
    bg[bg == 0] = 1
    flat = np.clip(gray / bg * 255, 0, 255).astype(np.uint8)
    m = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV, 35, 12)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= 12
    keep[0] = False
    return np.where(keep[lab], 255, 0).astype(np.uint8)
def text_lines(img, min_gap=4):
    """
    블록 이미지에서 판서 줄의 세로 범위 [(y1, y2), ...] 를 찾는다.
    가로 방향 획 분포(행 투영)에서 빈 띠로 줄을 나눈다. 글자를 읽지 않고
    획 덩어리만 보므로 손글씨에도 잘 맞는다.
    """
    m = block_ink(img)
    on = (m > 0).sum(axis=1) >= max(2, 0.01 * m.shape[1])
    runs, s, gap = [], None, 0
    for y, v in enumerate(on):
        if v:
            if s is None:
                s = y
            gap = 0
        elif s is not None:
            gap += 1
            if gap >= min_gap:
                runs.append((s, y - gap + 1))
                s, gap = None, 0
    if s is not None:
        runs.append((s, len(on)))
    if not runs:
        return []
    med = float(np.median([b - a for a, b in runs]))
    return [(a, b) for a, b in runs if b - a >= max(6, 0.4 * med)]  # 얼룩 줄 제거
def ai_text_lines(structured):
    """AI가 옮겨 적은 판서(마크다운)를 줄 목록으로. 표 구분선·빈 줄은 뺀다."""
    out_lines = []
    for ln in (structured or '').splitlines():
        t = re.sub(r'^[\s\-\*#>]+', '', ln).strip()
        if t and not re.fullmatch(r'[|:\-\s]+', t):
            out_lines.append(t)
    return out_lines
def line_times(e, lines):
    """
    판서 줄마다 '쓰인 시각'(그 줄 획들이 처음 나타난 시각의 중앙값)을 구한다.
    1단계가 남긴 획별 시각 지도(times_map)를 쓴다. 없으면 None.
    """
    path = e.get('times_map')
    if not path or not os.path.exists(os.path.join(OUT_DIR, path)):
        return [None] * len(lines)
    d = np.load(os.path.join(OUT_DIR, path))
    fs, strokes, scale = d['first_seen'].astype(np.float32), d['strokes'], float(d['scale'])
    x1, y1, x2, y2 = e['bbox']
    out_t = []
    for a, b in lines:
        ya, yb = int((y1 + a) / scale), int((y1 + b) / scale) + 1
        xa, xb = int(x1 / scale), int(x2 / scale) + 1
        sel = strokes[ya:yb, xa:xb] > 0
        ts = fs[ya:yb, xa:xb][sel]
        ts = ts[np.isfinite(ts)]
        out_t.append(round(float(np.median(ts)), 2) if len(ts) else None)
    return out_t
def check_block(img, r):
    """
    ③ 검증: 영상 처리로 센 줄 수와 AI가 옮겨 적은 줄 수를 대조한다.

    글자 판서에만 쓴다. 표·그래프·도형이나, 선이 글줄을 이어 붙인 슬라이드는
    영상 처리로 줄을 나눌 수 없어 대조가 무의미하다. 그런 경우는
    ok=None(검증 생략)으로 둔다.
    반환: (줄 위치 목록, AI가 옮겨 적은 줄 목록, 검증 결과)
    """
    lines = text_lines(img)
    # 판서 원문(ocr)이 있으면 그것으로 센다. structured 는 시각 자료 설명이 섞여 줄 수가 다르다
    ai = ai_text_lines(r.get('ocr') or r.get('structured', ''))
    check = {'cv_lines': len(lines), 'ai_lines': len(ai), 'ok': len(lines) == len(ai)}
    h = img.shape[0] if img is not None else 1
    merged = any(b - a > 0.35 * h for a, b in lines)   # 한 '줄'이 이미지 높이의 35% 넘음
    if r.get('kind') != 'text':
        check.update(ok=None, skipped='그림·표·그래프라 줄 단위 대조를 하지 않음')
    elif merged or (len(lines) <= 2 and len(ai) >= 4):
        check.update(ok=None, skipped='선이나 그림이 글줄을 이어 붙여 줄을 나눌 수 없음')
    return lines, ai, check
def find_emphasis(scene_events, end_s=None):
    """
    ② 블록 안에서 '나중에 그은 표시'(밑줄·동그라미·별표 등)를 찾는다.
    1단계가 남긴 획별 시각 지도를 쓰므로 API 호출도, 영상 재분석도 없다.

    조건 (모두 만족해야 한다)
      1. 블록이 완성된 뒤 EMPHASIS_DELAY_SEC 이상 지나 나타난 획
      2. 같은 세로 띠의 다른 줄 글씨는 그보다 먼저 보였다
         → 강사에게 가려져 늦게 '드러난' 글씨를 '늦게 그은' 표시로 착각하지 않게.
           사람은 세로 띠째 가려지므로 같은 띠의 글씨가 보였다면 그때 가려져 있지 않았다
      3. 모양이 밑줄(가로로 긴 선)이나 동그라미(속이 빈 고리)이거나,
         그 밖의 표시라면 옆 글자와 떨어져 있다
         → 가는 획이 깜빡여 늦게 잡힌 단어 속 글자를 걸러 낸다
      4. 화면 가장자리에 붙어 있지 않다 (팔·소매 잡음)
      5. 그 자리가 먼저 '빈 채로' 보였다 (처음 보인 시각보다 REVEAL_TOL_SEC 넘게 늦게
         나타났다) → 들고 있던 종이·손에 가려졌다 드러난 슬라이드 그림을 거른다
      6. 밑줄이면 EMPHASIS_MIN_UNDERLINE 이상 길다 (그래프 보조선·획 조각을 거른다)
         다른 모양도 EMPHASIS_MIN_MARK 이상 크다 (점 잡음을 거른다)
      7. 주변 판서의 절반 넘게가 같은 순간(1.5초 안)에 함께 나타나지 않았다
         → 사람 영역 밖으로 나온 손·종이에 가려졌다 드러난 그림을 거른다
           (진짜 강조 표시라면 둘러싼 글씨는 그보다 먼저 있었다)
      8. 영상에서 그 자리가 처음 보였을 때와 표시 직후의 밝기가 실제로 달라졌다
         → 색 많은 그림에서 획 인식이 깜빡여 늦게 '확정'된 것을 거른다
      9. 동그라미는 안의 글씨가 이미 있었다 (속이 빈 한글 'ㅇ'·'ㅂ', 그래프 노드를 거른다)
      10. 그 밖의 표시는 오밀조밀하다 (가로세로 비율 2 이하. 긴 선은 화살표 줄기 등)
      11. 영상 끝 1초 안에 처음 잡힌 획이 아니다 (마지막 화면에서 드러난 받침대 등)
    """
    found, cache = [], {}
    cap = cv2.VideoCapture(VIDEO_PATH) if os.path.exists(VIDEO_PATH) else None
    for e in scene_events:
        # 같은 판의 뒤 장면 영역은 뺀다. 그 영역의 늦은 획은 뒤 장면(추가된 내용)이
        # 해설한다. 이걸 빼지 않으면 슬라이드 장면처럼 넓은 장면에서 뒤에 쓴
        # 손판서가 모두 '강조 표시'로 잡힌다
        later = [o['bbox'] for o in scene_events
                 if o['board'] == e['board'] and o['time_s'] > e['time_s'] and o.get('bbox')]
        path = e.get('times_map')
        if not path or not os.path.exists(os.path.join(OUT_DIR, path)):
            continue
        if path not in cache:
            d = np.load(os.path.join(OUT_DIR, path))
            fv0 = d['first_visible'].astype(np.float32) if 'first_visible' in d else None
            cache[path] = (d['first_seen'].astype(np.float32), d['strokes'], float(d['scale']),
                           fv0)
        fs, strokes, scale, fv = cache[path]
        H, W = strokes.shape
        bx1, by1, bx2, by2 = [int(v / scale) for v in e['bbox']]
        part = np.zeros_like(strokes)
        part[by1:by2, bx1:bx2] = strokes[by1:by2, bx1:bx2]
        total = np.count_nonzero(part)
        # 늦게 나타난 픽셀만 따로 덩어리로 나눈다. 글자에 붙여 그은 밑줄·동그라미는
        # 글자와 한 덩어리가 되어 대표 시각이 옛 글씨 시각으로 묻히기 때문이다
        # (시험 영상에서 '속력 감소'에 붙은 밑줄이 이렇게 빠졌었다)
        with np.errstate(invalid='ignore'):
            late = ((part > 0) & (fs >= e['time_s'] + EMPHASIS_DELAY_SEC)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(late, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = st[i]
            if area > 0.15 * total or area < 6:
                continue
            comp = lab == i
            ts = fs[comp]
            ts = ts[np.isfinite(ts)]
            if len(ts) < 3:
                continue
            t = float(np.median(ts))
            if t < e['time_s'] + EMPHASIS_DELAY_SEC:                       # 조건 1
                continue
            if end_s and t >= end_s - 1.0:                                 # 조건 11
                continue          # 영상 마지막 화면에서 드러난 것 (늦게 그은 표시가 아니다)
            if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:       # 조건 4
                continue          # 화면 가장자리에 붙은 획 = 팔·소매 등 잡음
            if fv is not None:                                               # 조건 5
                both = comp & np.isfinite(fs) & np.isfinite(fv)
                if both.any() and \
                        np.median(fs[both] - fv[both]) <= REVEAL_TOL_SEC:
                    continue      # 자리가 보이자마자 이미 있었다 = 가려졌다 드러난 것
            if w >= 4 * h and w * scale < EMPHASIS_MIN_UNDERLINE * W * scale:
                continue          # 글자 한 자보다 짧은 가로선 = 그래프 보조선·획 조각
            if max(w, h) < EMPHASIS_MIN_MARK * W:
                continue          # 글자보다 작은 점 = 잡음
            pad = max(w, h)                                                  # 조건 7
            ya, yb, xa2, xb2 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
            near = (part[ya:yb, xa2:xb2] > 0) & ~comp[ya:yb, xa2:xb2]
            nt = fs[ya:yb, xa2:xb2][near]
            nt = nt[np.isfinite(nt)]
            if len(nt) >= 20 and np.mean(nt >= t - 1.5) > 0.5:
                continue          # 주변 판서도 같은 순간 함께 나타났다 = 가려졌다 드러난 것
            if fv is not None and cap is not None:                           # 조건 8
                t_before = float(np.nanmedian(np.where(comp, fv, np.nan))) + 0.5
                if t_before < t - 1.0:
                    a, b = _frame_small(cap, t_before, W, H), _frame_small(cap, t + 2.0, W, H)
                    if a is not None and b is not None:
                        # 획 지도와 영상이 1픽셀쯤 어긋날 수 있어, 각 픽셀 주변 5×5의
                        # 가장 큰 변화로 본다 (가는 선은 1픽셀만 어긋나도 변화가 안 보인다)
                        dif = cv2.dilate(cv2.absdiff(a, b).max(axis=2), np.ones((5, 5), np.uint8))
                        if float(np.median(dif[comp])) < EMPHASIS_MIN_CHANGE:
                            continue  # 영상에선 그 전부터 있었다 = 획 인식이 깜빡인 것
            cxf, cyf = (x + w / 2) * scale, (y + h / 2) * scale
            if any(b[0] <= cxf <= b[2] and b[1] <= cyf <= b[3] for b in later):
                continue                                  # 뒤 장면이 해설할 획
            xa, xb = max(0, x - 3), x + w + 3
            band = part[:, xa:xb] > 0
            band[max(0, y - 3):min(H, y + h + 3), :] = False
            if np.count_nonzero(fs[:, xa:xb][band] < t - EMPHASIS_DELAY_SEC) < 15:  # 조건 2
                continue
            sub = (comp[y:y + h, x:x + w] * 255).astype(np.uint8)
            _, hier = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            has_hole = hier is not None and any(hh[3] >= 0 for hh in hier[0])
            if w >= 4 * h:
                shape = '밑줄'
            elif has_hole and max(w, h) >= 12:
                shape = '동그라미'
                # 조건 9: 동그라미 안(경계 상자)의 다른 획이 이미 있었어야 한다. 진짜 강조
                # 동그라미는 써 둔 글씨를 나중에 두르지만, 'ㅇ'·'ㅂ'이 든 한글이나 그래프 노드는
                # 안의 획과 거의 동시에 쓴다
                inner = (part[y:y + h, x:x + w] > 0) & ~comp[y:y + h, x:x + w]
                it = fs[y:y + h, x:x + w][inner]
                it = it[np.isfinite(it)]
                if len(it) < 5 or float(np.median(it)) > t - EMPHASIS_DELAY_SEC:
                    continue
            else:
                shape = '표시'
                if max(w, h) > 2 * min(w, h):                                # 조건 10
                    continue      # 별표·체크는 오밀조밀하다(비율 1~1.5). 긴 선은 화살표 줄기 등 새 판서다
                gap = max(4, int(0.6 * h))                                   # 조건 3
                others = (part > 0) & ~comp
                if others[y:y + h, max(0, x - gap):x].any() or \
                        others[y:y + h, x + w:min(W, x + w + gap)].any():
                    continue
            found.append({'type': 'emphasis', 'scene': e['index'], 'board': e['board'],
                          'time_s': round(t, 2), 'time': fmt_time(t), 'shape': shape,
                          'bbox': [int(x * scale), int(y * scale),
                                   int((x + w + 1) * scale), int((y + h + 1) * scale)]})
    if cap is not None:
        cap.release()
    return sorted(found, key=lambda m: m['time_s'])
def _frame_small(cap, t, W, H):
    """
    영상의 t초 화면을 획 지도 크기(W×H)의 컬러로.
    (흑백으로 비교하면 분홍·노랑 분필이 초록 칠판과 밝기가 비슷해 변화가 안 보인다)
    """
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, f = cap.read()
    if not ok:
        return None
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
def emphasis_target(emph, block):
    """강조 표시가 가리키는 판서 줄(가장 가까운 줄)의 글자를 찾는다."""
    lines = block.get('lines') or []
    if not lines:
        return None
    oy = block['bbox'][1]
    cy = (emph['bbox'][1] + emph['bbox'][3]) / 2 - oy
    # 밑줄은 글씨 '아래'에 그으므로 위쪽 줄을 우선한다
    best = min(lines, key=lambda L: abs((L['y1'] + L['y2']) / 2 - cy)
               + (0 if emph['shape'] != '밑줄' or L['y2'] <= cy + 4 else 1e6))
    # 그 줄의 글자를 모르면(줄 수 검증이 안 됐으면) None. '2번째 줄' 같은 말은
    # 듣는 사람에게 아무 뜻이 없어서, 부르는 쪽이 장면 제목으로 대신 말한다
    return best.get('text') or None
def merge_emphasis(emphases):
    """
    같은 장면에서 EMPHASIS_MERGE_SEC 안에 잡힌 강조 표시를 하나로 합친다.
    동그라미 하나가 획 두 개로 끊겨 두 번 잡히거나, 밑줄과 동그라미를 연달아
    그은 것을 '강조 표시'로 두 번 연달아 읽으면 듣는 사람에게 군더더기가 된다.
    """
    merged = []
    for em in sorted(emphases, key=lambda m: m['time_s']):
        prev = merged[-1] if merged else None
        if prev and prev['scene'] == em['scene'] and \
                em['time_s'] - prev['time_s'] <= EMPHASIS_MERGE_SEC:
            if em['shape'] not in prev['shapes']:
                prev['shapes'].append(em['shape'])
            b, p = em['bbox'], prev['bbox']
            prev['bbox'] = [min(p[0], b[0]), min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])]
            prev['merged'] += 1
            continue
        merged.append({**em, 'shapes': [em['shape']], 'merged': 1})
    for m in merged:
        m['shape'] = '+'.join(m['shapes'])
    return merged
_FRAME_SIZE = None
def frame_size():
    """영상 화면 크기 (가로, 세로). 위치 말(왼쪽 위 등)을 정할 때 쓴다."""
    global _FRAME_SIZE
    if _FRAME_SIZE is None:
        cap = cv2.VideoCapture(VIDEO_PATH)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        _FRAME_SIZE = (w, h) if w and h else (854, 480)
    return _FRAME_SIZE
def place_words(bbox):
    """
    화면 속 위치를 말로 바꾼다 → '화면 왼쪽 위', '화면 가운데' 등.
    판서 글자를 모를 때 장면 제목('좌표축과 수평선이 그려진 그래프 틀 부분')을
    읽으면 길고 어색해서, 짧은 위치 말로 대신한다.
    """
    W, H = frame_size()
    cx, cy = (bbox[0] + bbox[2]) / 2 / W, (bbox[1] + bbox[3]) / 2 / H
    hz = '왼쪽' if cx < 0.36 else ('오른쪽' if cx > 0.64 else '')
    vt = '위' if cy < 0.36 else ('아래' if cy > 0.64 else '')
    if hz and vt:
        where = f"{hz} {vt}"
    elif hz:
        where = hz
    elif vt:
        where = f"{vt}쪽 가운데"
    else:
        where = '가운데'
    return f"화면 {where}"
scene_blocks = []      # 4-2단계로 넘길 장면별 해설
SCENES_MISSING = []    # 한도 등으로 해설을 아직 못 받은 장면 번호
emphasis_blocks = []   # 4-2단계로 넘길 강조 표시 해설


def run():
    """이 단계를 실행한다 (board_pipeline.py 가 부른다)"""
    if RUN_SCENES:
        print("\n🎞️ [2-3단계] 판서 장면별 해설을 만듭니다...")

        if not os.path.exists(TIMELINE_PATH):
            print(f"❌ 타임라인이 없습니다: {TIMELINE_PATH}")
            print("   1단계(RUN_STAGE1)를 BUILD_TIMELINE = True 로 먼저 실행하세요.")
        else:
            with open(TIMELINE_PATH, encoding='utf-8') as f:
                timeline = json.load(f)
            scenes = [e for e in timeline['events'] if e['type'] == 'scene']
            emphases = find_emphasis(scenes, timeline.get('duration_s')) if DETECT_EMPHASIS else []
            # 해설 요청에 함께 보낼 강사 말 (2-4단계 받아쓰기). 다른 영상의 받아쓰기면 쓰지 않는다
            lecture = load_transcript() if SEND_LECTURE_SPEECH else None
            if lecture and not same_video(lecture.get('video'), VIDEO_PATH):
                lecture = None
            if SEND_LECTURE_SPEECH:
                print('  🗣️ 해설 요청에 장면별 강사 말을 함께 보냅니다' if lecture else
                      '  ℹ️ 이 영상의 받아쓰기가 없어 강사 말 없이 해설을 요청합니다')
            print(f"  🗓️ 장면 {len(scenes)}개, 강조 표시 {len(emphases)}개 "
                  f"(영상 {fmt_time(timeline['duration_s'])})")

            # 이미 해설한 장면은 다시 호출하지 않는다. 같은 장면인지는 번호·이미지·
            # 시각이 모두 같은지로 본다 (타임라인을 새로 만들면 자동으로 다시 해설된다)
            previous = {}
            if SCENE_REUSE and os.path.exists(SCENE_COMMENTARY_FILE):
                try:
                    with open(SCENE_COMMENTARY_FILE, encoding='utf-8') as f:
                        # 짧은 해설(brief)이 없는 옛 해설도 재사용한다. 그때는 4-2단계가
                        # 자세한 해설로 대신한다. 새로 만들려면 SCENE_REUSE = False
                        previous = {(b['index'], b['image'], b['time_s']): b
                                    for b in json.load(f).get('scenes', [])
                                    if b.get('speech')}
                except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
                    previous = {}
            # 이미지 파일 이름이 같아도 내용이 바뀌었으면(1단계를 다시 돌려 장면 이미지를
            # 새로 만든 경우) 예전 해설은 쓰지 않는다. 지문이 없는 옛 해설은 예전처럼 재사용한다
            cur_hash = {(e['index'], e['image'], e['time_s']): file_hash(os.path.join(OUT_DIR, e['image']))
                        for e in scenes}
            # 주황 상자(새로 추가된 부분)가 바뀌어도 해설 대상이 달라지므로 다시 해설한다
            cur_focus = {(e['index'], e['image'], e['time_s']): e.get('focus_bbox') for e in scenes}
            changed = [k for k, b in previous.items()
                       if (b.get('image_hash') and b['image_hash'] != cur_hash.get(k))
                       or ('focus_bbox' in b and b['focus_bbox'] != cur_focus.get(k))]
            for k in changed:
                del previous[k]
            if changed:
                print(f"  🖼️ 장면 이미지가 바뀐 {len(changed)}개는 다시 해설합니다: "
                      f"{', '.join(str(k[0]) for k in changed)}")
            stale = {}   # 다시 해설하려고 뺀 옛 해설. 다시 받기에 실패하면 이것을 그대로 쓴다
            if RECHECK_POSITIONAL and FIGURE_BACKEND == 'gemini':
                redo = {k: positional_refs(b) + actor_refs(b) for k, b in previous.items()
                        if positional_refs(b) or actor_refs(b)}
                for k, refs in redo.items():
                    print(f"  📍 장면 {k[0]} 이전 해설에 고칠 말({', '.join(refs)})이 있어 다시 해설합니다")
                    stale[k] = previous.pop(k)
            todo = [e for e in scenes
                    if (e['index'], e['image'], e['time_s']) not in previous]
            if previous:
                print(f"  ♻️ 이미 해설한 장면 {len(scenes) - len(todo)}개는 재사용합니다 "
                      f"(다시 만들려면 SCENE_REUSE = False)")

            ready = True
            if todo and FIGURE_BACKEND == 'gemini' and not RUN_STAGE2 and not RUN_FIGURE:
                ready = gemini_preflight()

            # --- 새로 해설할 장면을 SCENE_BATCH_SIZE 개씩 묶어 한 번에 받는다 ---
            imgs = {e['index']: imread_any(os.path.join(OUT_DIR, e['image']))
                    for e in (scenes if ready else [])}
            # AI에 보낼 이미지: '추가된 내용' 장면은 새로 쓴 영역에 주황 상자를 그린다
            marked = {e['index']: mark_focus(imgs.get(e['index']), e)
                      for e in (scenes if ready else [])}
            # AI 가 실제로 본 이미지(주황 상자 포함)를 장면 이미지 옆에 남긴다 (연구 기록·검토용)
            if SAVE_AI_IMAGES:
                for e in (scenes if ready else []):
                    img_ai = marked.get(e['index'], (None,))[0]
                    if img_ai is not None:
                        ai_path = os.path.join(OUT_DIR, os.path.splitext(e['image'])[0] + '_ai.png')
                        cv2.imencode('.png', img_ai)[1].tofile(ai_path)
            fresh = {}                                    # 장면 번호 → AI 결과
            todo = [e for e in todo if imgs.get(e['index']) is not None] if ready else []
            size = max(1, int(SCENE_BATCH_SIZE))
            if todo:
                need = -(-len(todo) // size)
                chain = GEMINI_MODELS or [gemini_client.GEMINI_MODEL]
                print(f"  📨 새로 해설할 장면 {len(todo)}개 → Gemini 요청 약 {need}번 "
                      f"(묶음 {size}개씩, 줄 수 재확인이 생기면 조금 더)")
                print(f"     모델 순서: {' → '.join(chain)}")
            quota_out = False
            for k in range(0, len(todo), size):
                if quota_out:
                    break
                chunk = todo[k:k + size]
                # 맥락: 이 묶음보다 앞선 장면들의 제목 (재사용한 것 + 앞 묶음 결과)
                ctx = sorted([b for b in previous.values() if b['time_s'] < chunk[0]['time_s']]
                             + [{'time': e2['time'], 'time_s': e2['time_s'],
                                 'title': fresh[e2['index']].get('title', '')}
                                for e2 in todo[:k] if e2['index'] in fresh],
                             key=lambda b: b['time_s'])
                names = ', '.join(str(e['index']) for e in chunk)
                print(f"\n  ── 장면 {names} 해설 요청 ({len(chunk)}장을 한 번에)")
                rs = None
                try:
                    rs = describe_scenes_batch([marked[e['index']][0] for e in chunk],
                                               context=scene_context(ctx)
                                               + speech_context(chunk, scenes, lecture),
                                               boxed=[marked[e['index']][1] for e in chunk])
                except GeminiQuotaExhausted as ex:
                    print(f"    ⛔ {ex}")
                    quota_out = True
                except Exception as ex:
                    print(f"    ❌ 해설 실패: {ex}")
                if rs is None and len(chunk) > 1 and not quota_out:
                    print("    ↪ 한 장씩 다시 요청합니다")
                    rs = []
                    for e in chunk:
                        try:
                            rs.append(describe_scene(marked[e['index']][0],
                                                     context=scene_context(ctx)
                                                     + speech_context([e], scenes, lecture),
                                                     boxed=marked[e['index']][1]))
                        except GeminiQuotaExhausted as ex:
                            print(f"    ⛔ {ex}")
                            quota_out = True
                            break
                        except Exception as ex:
                            print(f"    ❌ 장면 {e['index']} 해설 실패: {ex}")
                            rs.append(None)
                for e, r in zip(chunk, rs or []):
                    if r:
                        fresh[e['index']] = r

            # --- 해설 점검: '첫 번째 줄'·'여기' 같은 가리키는 말, '강사가 ~를 가리키며 ~라고
            #     적었습니다' 같은 강사 행동 표현이 남은 장면은 한 번 더 받는다 ---
            def issues(r):
                return positional_refs(r) + actor_refs(r)
            bad = [e for e in todo if e['index'] in fresh and issues(fresh[e['index']])]
            if bad and RECHECK_POSITIONAL and not quota_out:
                for e in bad:
                    print(f"  📍 장면 {e['index']} 해설에 고칠 말"
                          f"({', '.join(issues(fresh[e['index']]))}) → 다시 요청")
                note = ("\n\n--- 다시 요청하는 이유 ---\n"
                        "지난 해설에 아래 둘 중 하나가 있었습니다.\n"
                        "- '첫 번째 줄', '여기', '그림과 같은', '기존 판서 위쪽'처럼 그림을 봐야 "
                        "아는 말. 듣는 사람은 그림을 볼 수 없으니 '듣는 사람 기준 해설' 기준 0~3을 "
                        "다시 확인하세요. 줄·칸은 머리글이나 적힌 글자로 부르고, 모양은 구성이나 "
                        "아는 물건으로 풀고, 위치는 이름 있는 대상을 기준으로 말하세요.\n"
                        "- '강사', '선생님', '~를 가리키며', '~라고 적었습니다', '~라고 "
                        "설명했습니다'처럼 누가 무엇을 했는지 말하는 표현. 판서의 내용 자체를 "
                        "말하세요. (나쁜 예: '선을 가리키며 간선은 두 노드를 잇는 선이라고 "
                        "설명했습니다.' 좋은 예: '간선은 두 노드를 잇는 선입니다.')")
                for k in range(0, len(bad), size):
                    chunk = bad[k:k + size]
                    ctx = sorted([b for b in previous.values() if b['time_s'] < chunk[0]['time_s']],
                                 key=lambda b: b['time_s'])
                    try:
                        rs = describe_scenes_batch([marked[e['index']][0] for e in chunk],
                                                   context=scene_context(ctx)
                                                   + speech_context(chunk, scenes, lecture) + note,
                                                   boxed=[marked[e['index']][1] for e in chunk])
                    except GeminiQuotaExhausted as ex:
                        print(f"    ⛔ {ex} — 처음 해설을 그대로 씁니다")
                        break
                    except Exception as ex:
                        print(f"    ❌ 다시 요청 실패: {ex} — 처음 해설을 그대로 씁니다")
                        continue
                    for e, r in zip(chunk, rs or []):
                        # 다시 받은 해설이 더 나을 때만 바꾼다 (고칠 말이 줄었을 때)
                        if r and len(issues(r)) < len(issues(fresh[e['index']])):
                            fresh[e['index']] = r

            # --- 해설 보충: 처음 해설에서 빠진 그림·표시만 찾아 문장을 더한다 ---
            # 강사가 다 설명한 장면(spoken=full)은 mp3 에 짧은 해설만 들어가므로 건너뛴다
            if getattr(_ctx, 'SUPPLEMENT_MISSING', True) and FIGURE_BACKEND == 'gemini' and not quota_out:
                need = [e for e in todo if e['index'] in fresh
                        and (fresh[e['index']].get('spoken') or '').lower() != 'full']
                for k in range(0, len(need), size):
                    chunk = need[k:k + size]
                    try:
                        found = supplement_batch([marked[e['index']][0] for e in chunk],
                                                 [fresh[e['index']] for e in chunk],
                                                 boxed=[marked[e['index']][1] for e in chunk])
                    except GeminiQuotaExhausted as ex:
                        print(f"    ⛔ {ex} — 보충 없이 진행")
                        break
                    except Exception as ex:
                        print(f"    ❌ 해설 보충 실패: {ex} — 보충 없이 진행")
                        continue
                    for e, names in zip(chunk, found or []):
                        if names:
                            print(f"  ➕ 장면 {e['index']} 해설 보충: {', '.join(names)}")

            for e in (scenes if ready else []):
                img = imgs.get(e['index'])
                if img is None:
                    print(f"  ❌ 장면 {e['index']} 이미지를 읽을 수 없습니다: {e['image']}")
                    continue
                key = (e['index'], e['image'], e['time_s'])
                print(f"\n  ── 장면 {e['index']} [{e['time']}]")
                if key in previous:
                    r = previous[key]
                    print("     ♻️ 이전 해설 재사용")
                elif e['index'] in fresh:
                    r = fresh[e['index']]
                elif key in stale:
                    # 다시 받기에 실패(한도·서버 혼잡) → 옛 해설을 지우지 않고 그대로 쓴다
                    r = stale[key]
                    print("     ♻️ 다시 해설을 받지 못해 이전 해설을 그대로 씁니다 (가리키는 말 남음)")
                else:
                    print("     ❌ 해설이 아직 없습니다 (다시 실행하면 이 장면부터 이어서 합니다)")
                    SCENES_MISSING.append(e['index'])
                    continue

                # --- ③ 검증: 줄 수 대조, 다르면 줄 수를 알려 주고 한 번 다시 읽힌다 ---
                lines, ai, check = check_block(img, r)
                if (VERIFY_LINES and VERIFY_RETRY and check['ok'] is False and not quota_out
                        and r.get('kind') == 'text' and key not in previous):
                    print(f"     🔎 줄 수 불일치 (영상 처리 {check['cv_lines']}줄 / "
                          f"AI {check['ai_lines']}줄) — 다시 읽힙니다")
                    hint = (f"\n\n--- 검증 정보 ---\n영상 분석으로 센 이 블록의 판서 줄은 "
                            f"{check['cv_lines']}줄입니다. 옮겨 적은 줄 수가 다르면 빠뜨리거나 "
                            f"잘못 나눈 줄이 없는지 확인하고, 한 줄씩 structured 에 옮기세요.")
                    try:
                        r2 = describe_scene(img, context=scene_context(scene_blocks)
                                            + speech_context([e], scenes, lecture) + hint)
                        lines2, ai2, check2 = check_block(img, r2)
                        if abs(check2['cv_lines'] - check2['ai_lines']) < \
                                abs(check['cv_lines'] - check['ai_lines']):
                            r, ai, check = r2, ai2, check2
                            check['retried'] = True
                    except GeminiQuotaExhausted as ex:
                        print(f"     ⛔ 다시 읽기 생략 (한도 소진)")
                        quota_out = True
                    except Exception as ex:
                        print(f"     ⚠️ 다시 읽기 실패: {ex}")

                times = line_times(e, lines)
                block = {
                    'index': e['index'], 'board': e['board'],
                    'time': e['time'], 'time_s': e['time_s'],
                    'start_s': e.get('start_s'), 'bbox': e.get('bbox'),
                    'image': e['image'], 'view_image': e.get('view_image'),
                    'image_hash': cur_hash.get(key),   # 해설한 이미지의 지문 (재사용 판단용)
                    'focus_bbox': e.get('focus_bbox'),  # 해설할 때의 주황 상자 (재사용 판단용)
                    'kind': r.get('kind', 'text'),
                    'title': r.get('title', ''),
                    'label': r.get('label', ''),
                    'positional': positional_refs(r),   # 남은 가리키는 말 (교사 검토용)
                    'actor': actor_refs(r),             # 남은 강사 행동 표현 (교사 검토용)
                    'supplemented': r.get('supplemented', []),  # 보충 단계에서 더한 것 (교사 검토용)
                    # 해설 요청에 함께 보낸 강사 말 (교사 검토용. 재사용한 옛 해설은 보내지 않았을 수 있음)
                    'lecture_speech': scene_speech(e, scenes, lecture)[2] if lecture else '',
                    'ocr': r.get('ocr', ''),                # 판서 원문 (읽기 자료용)
                    'structured': r.get('structured', ''),  # 시각 자료 텍스트화
                    'speech': r.get('speech', ''),
                    'brief': r.get('brief', ''),
                    # 강사가 이 블록을 설명한 구간과 정도 (4-2단계가 해설 넣을 자리를 정하는 데 쓴다)
                    'explained': r.get('explained') or (explained_span(r, lecture) if lecture else None),
                    'spoken': (r.get('spoken') or '').strip().lower() or None,
                    'adds_to': strip_unreadable(str(r.get('adds_to') or '')).strip(),
                    'model': r.get('model'),        # 이 장면을 해설한 모델
                    'speech_items': list(r.get('speech_items', [])),
                    'structure': r.get('structure') or None,  # 노드·간선 구조 (트리, 그래프)
                    'structure_speech': r.get('structure_speech', ''),
                    'detail': {k: v for k, v in (r.get('detail') or r).items()
                               if k in ('x_axis', 'y_axis', 'trend', 'layout',
                                        'rows', 'cols', 'has_caption') and v not in (None, '', 0)},
                    'check': check,
                    # 줄마다: 위치(블록 이미지 기준), 쓰인 시각, AI가 읽은 글자(줄 수가 맞을 때만)
                    'lines': [{'y1': int(a), 'y2': int(b), 't': t,
                               'text': ai[i] if check['ok'] else None}
                              for i, ((a, b), t) in enumerate(zip(lines, times))],
                }
                # 노드·간선 구조는 프로그램이 정해진 틀로 읽어 해설 뒤에 붙인다
                # (이진 트리는 왼쪽·오른쪽 자식, 그래프는 노드별 연결 목록). 재사용한 해설에는
                # 이미 붙어 있으므로 다시 붙이지 않는다
                # 구조 데이터 정리: 형식을 맞추고, AI 가 지어낸 노드 이름이면 버린다
                block['structure'] = normalize_structure(block['structure'],
                                                         (block.get('ocr') or '') + ' ' + (block.get('structured') or ''))
                # 구조 읽기 방식이 바뀌었으면 재사용한 해설의 예전 문장도 새 문장으로 바꾼다
                # 연결 목록은 해설 맨 끝이 아니라 예시 그림을 소개한 문장 바로 뒤에 넣는다.
                # 끝에 붙이면 탐색 과정을 다 들은 뒤에야 그림의 연결을 알게 된다
                if block['structure']:
                    sents = structure_speech(block['structure'])
                    new, old = ' '.join(sents), block['structure_speech']
                    items = block['speech_items']
                    placed = any(x.get('structure') for x in items)
                    if new and (new != old or not placed):
                        items = [x for x in items
                                 if not x.get('structure') and not (old and x['text'] in old)]
                        at = next((i + 1 for i, x in enumerate(items) if x.get('structure_anchor')),
                                  min(1, len(items)))
                        items[at:at] = [{'text': x, 'source': 'observed', 'structure': True} for x in sents]
                        block['speech_items'] = items
                        block['speech'] = normalize_speech(items)[0]
                        block['structure_speech'] = new
                # 촉각 그래픽용 단순 그림 (트리·노드 그림)
                if SAVE_TACTILE_IMAGES and block['structure']:
                    tac = os.path.join(OUT_DIR, os.path.splitext(e['image'])[0] + '_tactile.png')
                    if tactile_image({**block, **block.get('detail', {})}, tac):
                        block['tactile_image'] = os.path.relpath(tac, OUT_DIR).replace(os.sep, '/')
                scene_blocks.append(block)

                n_inf = sum(1 for s in block['speech_items'] if s['source'] == 'inferred')
                if check['ok'] is None:
                    verdict = '➖ 줄 수 검증 생략'
                else:
                    verdict = (f"{'✅' if check['ok'] else '⚠️'} 줄 수 영상 "
                               f"{check['cv_lines']} / AI {check['ai_lines']}")
                print(f"     [{block['kind']}] {block['title']}  {verdict}")
                print(f"     🔊 {block['speech'][:120]}{'...' if len(block['speech']) > 120 else ''}")
                print(f"     🔉 짧게: {block['brief']}")
                if n_inf:
                    print(f"     ⚠️ 추론으로 덧붙인 문장 {n_inf}개 — 원본과 대조하세요")
                if block['positional']:
                    print(f"     📍 가리키는 말이 남음: {', '.join(block['positional'])}")
                if block['actor']:
                    print(f"     🧑‍🏫 강사 행동 표현이 남음: {', '.join(block['actor'])}")

            # --- ② 강조 표시: 가리키는 줄의 글자를 찾아 짧은 해설을 만든다 (API 호출 없음) ---
            by_index = {b['index']: b for b in scene_blocks}
            n_raw = len(emphases)
            emphases = merge_emphasis(emphases)
            if n_raw != len(emphases):
                print(f"  🔗 강조 표시 {n_raw}개 → 겹치는 것을 합쳐 {len(emphases)}개")
            for em in emphases:
                blk = by_index.get(em['scene'])
                if not blk:
                    continue
                target = emphasis_target(em, blk)
                where = place_words(em['bbox'])     # 검토용 기록만. 말로는 쓰지 않는다
                if target:
                    what = f"{strip_unreadable(target)}에"
                else:
                    what = f"{spoken_ref(blk)}에"
                emphasis_blocks.append({
                    'time_s': em['time_s'], 'time': em['time'], 'scene': em['scene'],
                    'shape': em['shape'], 'target': target, 'where': where,
                    'bbox': em['bbox'], 'merged': em['merged'],
                    'speech': f"강조 표시. {what} {emphasis_verb(em['shapes'])}.",
                })
                print(f"  ✏️ [{em['time']}] {emphasis_blocks[-1]['speech']}")

            if scene_blocks:
                with open(SCENE_COMMENTARY_FILE, 'w', encoding='utf-8') as f:
                    json.dump({'video': timeline.get('video'),
                               'duration_s': timeline.get('duration_s'),
                               'model': gemini_client.GEMINI_MODEL if FIGURE_BACKEND == 'gemini' else CLAUDE_MODEL,
                               'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                               'scenes': scene_blocks,
                               'emphasis': emphasis_blocks}, f, ensure_ascii=False, indent=2)

                # 사람이 검토하기 쉬운 형태로도 남긴다 (교사 검토용)
                md_path = out('scene_commentary.md')
                with open(md_path, 'w', encoding='utf-8') as f:
                    f.write("# 판서 장면별 해설\n\n")
                    f.write(f"영상: {timeline.get('video')} "
                            f"({fmt_time(timeline.get('duration_s', 0))})\n\n")
                    for b in scene_blocks:
                        c = b['check']
                        f.write(f"## 장면 {b['index']} · {b['time']} — {b['title']} ({b['kind']})\n\n")
                        f.write(f"![]({b['image']})\n\n")
                        if b.get('ocr'):
                            f.write("**판서 원문**\n\n```\n" + b['ocr'] + "\n```\n\n")
                        f.write("**시각 자료 텍스트화**\n\n" + b['structured'] + "\n\n")
                        if b.get('model'):
                            lite = ' ⚠️ 가벼운(lite) 모델 — 품질 확인 필요' if 'lite' in b['model'] else ''
                            f.write(f"**해설 모델**: {b['model']}{lite}\n\n")
                        if c['ok'] is None:
                            f.write(f"**검증**: 생략 ({c.get('skipped', '')})\n\n")
                        else:
                            f.write(f"**검증**: 줄 수 영상 처리 {c['cv_lines']} / AI {c['ai_lines']} "
                                    f"{'✅ 일치' if c['ok'] else '⚠️ 불일치 — 원본과 대조 필요'}"
                                    f"{' (다시 읽음)' if c.get('retried') else ''}\n\n")
                        f.write("**낭독문 (자세히)**\n\n" + b['speech'] + "\n\n")
                        f.write("**낭독문 (짧게)**\n\n" + (b['brief'] or '(없음)') + "\n\n")
                        inferred = [s['text'] for s in b['speech_items']
                                    if s['source'] == 'inferred']
                        if inferred:
                            f.write("> ⚠️ **추론으로 덧붙인 문장 (검증 필요)**\n>\n")
                            for t in inferred:
                                f.write(f"> - {t}\n")
                            f.write("\n")
                    if emphasis_blocks:
                        f.write("## 강조 표시\n\n")
                        for em in emphasis_blocks:
                            f.write(f"- {em['time']} (장면 {em['scene']}) {em['speech']}\n")
                board_md, board_txt = write_board_text(scene_blocks, timeline)
                n_bad = sum(1 for b in scene_blocks if b['check'].get('ok') is False)
                n_skip = sum(1 for b in scene_blocks if b['check'].get('ok') is None)
                print(f"\n✨ 2-3단계 완료! 장면 {len(scene_blocks)}/{len(scenes)}개 해설, "
                      f"강조 표시 {len(emphasis_blocks)}개, 줄 수 불일치 {n_bad}개 "
                      f"(검증 생략 {n_skip}개)")
                print(f"   {SCENE_COMMENTARY_FILE}")
                print(f"   {md_path}")
                print(f"   📖 판서 읽기 자료: {board_md}, {board_txt} (점자·화면낭독용)")
            elif ready:
                print("  ℹ️ 해설을 만든 장면이 없습니다.")

            if SCENES_MISSING:
                print(f"\n⏸️ 해설을 못 받은 장면 {len(SCENES_MISSING)}개: "
                      f"{', '.join(map(str, SCENES_MISSING))}")
                print("   받은 해설은 저장했습니다. 같은 명령으로 다시 실행하면 남은 장면부터 이어서 합니다.")
                if quota_out:
                    print("   원인: Gemini 하루 한도 소진. 미국 태평양 시간 자정(한국 시간 오후 4~5시쯤)에 초기화됩니다.")
                else:
                    print("   원인: 위의 오류 메시지를 보세요 (인터넷 연결, 서버 혼잡, 응답 시간 초과 등).")
                print("   빠진 장면이 있는 mp3는 만들지 않습니다 (ALLOW_PARTIAL_AUDIO = True 면 만듦).")
