"""
Gemini API 연결: 키 읽기, 연결 점검, 요청, 한도·혼잡 시 모델 순환.

설정 값은 board_pipeline.py 의 설정(설정 파일 포함)을 configure() 로 넘겨받는다.
GEMINI_MODEL 은 '지금 쓰는 모델'로, 한도·오류에 따라 실행 중에 바뀐다.
LAST_GEMINI_MODEL 은 가장 최근에 응답을 준 모델 (장면별 기록용).
"""
import json
import os
import re
import time

import cv2

# --- configure() 로 채워지는 설정 (기본값은 board_pipeline.py 설정과 같게 둔다) ---
GEMINI_API_KEY = ''
GEMINI_API_URL = 'https://generativelanguage.googleapis.com/v1beta/models'
GEMINI_MODEL = ''
GEMINI_MODELS = []
GEMINI_MAX_TOKENS = 16000
GEMINI_AUTO_FALLBACK = True
GEMINI_RETRY_COUNT = 3
GEMINI_RETRY_WAIT = 2


def configure(**settings):
    """board_pipeline.py 의 GEMINI_* 설정을 넘겨받는다. 모델 순서가 있으면 첫 모델부터 쓴다."""
    global GEMINI_MODEL
    unknown = [k for k in settings if k not in globals() or not k.startswith('GEMINI_')]
    if unknown:
        raise KeyError(f"모르는 Gemini 설정: {unknown}")
    globals().update(settings)
    if GEMINI_MODELS:
        GEMINI_MODEL = GEMINI_MODELS[0]


def get_gemini_key():
    """
    키를 읽어온다. 코드 상단의 GEMINI_API_KEY 상수가 우선이고,
    비어 있으면 환경변수를 본다. 따옴표·공백은 자동으로 정리한다.
    """
    key = (GEMINI_API_KEY or os.environ.get('GEMINI_API_KEY') or '')
    key = key.strip().strip('"').strip("'")
    if not key:
        raise RuntimeError(
            "Gemini 키가 없습니다. 코드 상단 GEMINI_API_KEY 에 직접 넣거나 "
            "환경변수 GEMINI_API_KEY 로 등록하세요.")
    return key


def gemini_headers():
    """
    키는 요청 주소(?key=...)가 아니라 헤더로 보낸다.
    주소에 붙이면 연결 오류 메시지에 주소가 통째로 찍히면서 키가 로그에 남는다
    """
    return {'x-goog-api-key': get_gemini_key()}


def list_gemini_models():
    """이 키로 실제로 쓸 수 있는, 텍스트 생성이 가능한 모델 목록"""
    import requests

    resp = requests.get(f"{GEMINI_API_URL}", headers=gemini_headers(),
                        timeout=60)
    if resp.status_code != 200:
        return []

    usable = []
    for m in resp.json().get('models', []):
        if 'generateContent' in m.get('supportedGenerationMethods', []):
            usable.append(m['name'].replace('models/', ''))
    return usable


class GeminiQuotaExhausted(RuntimeError):
    """GEMINI_MODELS 의 모든 모델이 하루 한도를 넘었을 때"""


_GEMINI_EXHAUSTED = set()     # 이번 실행에서 하루 한도를 넘었거나 쓸 수 없는 모델


LAST_GEMINI_MODEL = None      # 가장 최근에 응답을 준 모델 (장면별 기록용)


def next_gemini_model(exclude=()):
    """GEMINI_MODELS 순서대로, 아직 쓸 수 있는 다음 모델. 목록을 비워 두면 자동 선택."""
    if GEMINI_MODELS:
        for m in GEMINI_MODELS:
            if m not in _GEMINI_EXHAUSTED and m not in exclude:
                return m
        return None
    return pick_fallback_model(list_gemini_models(),
                               exclude=tuple(exclude) + tuple(_GEMINI_EXHAUSTED))


def pick_fallback_model(available, exclude=()):
    """
    쓸 수 있는 모델 중 이미지 인식에 적합한 Flash 계열을 고른다.

    구형 모델은 목록에 있어도 신규 사용자에게 막혀 있는 경우가 있으므로
    버전 번호가 높은 쪽을 먼저 시도한다.
    """
    def version_key(name):
        nums = re.findall(r'(\d+(?:\.\d+)?)', name)
        return float(nums[0]) if nums else 0.0

    candidates = []
    for name in available:
        low = name.lower()
        if name in exclude:
            continue
        if 'flash' in low and not any(
                bad in low for bad in ('tts', 'image', 'audio', 'live',
                                       'lite', 'robotics', 'embedding',
                                       'preview')):
            candidates.append(name)

    if candidates:
        candidates.sort(key=version_key, reverse=True)   # 최신 버전 우선
        return candidates[0]

    for name in available:
        if name not in exclude and not any(
                bad in name for bad in ('embedding', 'aqa', 'veo', 'lyria')):
            return name
    return None


def gemini_preflight():
    """
    실행 전에 Gemini 연결을 점검하고, 실제로 쓸 수 있는 모델을 자동으로 고른다.
    별도 테스트 파일 없이 여기서 원인이 다 드러나도록 단계별로 출력한다.
    """
    global GEMINI_MODEL
    import requests

    print("  🔎 Gemini 연결 점검 중...")

    raw = GEMINI_API_KEY or os.environ.get('GEMINI_API_KEY')
    if not raw:
        print("     ❌ Gemini 키를 찾을 수 없습니다.")
        print("        코드 상단 GEMINI_API_KEY 에 직접 붙여넣거나,")
        print("        환경변수 GEMINI_API_KEY 로 등록하세요.")
        return False
    print(f"     · 키 출처: {'코드 상단 상수' if GEMINI_API_KEY else '환경변수'}")

    key = raw.strip().strip('"').strip("'")
    print(f"     · 키 길이 {len(key)}자")

    try:
        resp = requests.get(GEMINI_API_URL, headers={'x-goog-api-key': key}, timeout=60)
    except Exception as e:
        print(f"     ❌ 네트워크 연결 실패: {e}")
        print("        프록시·백신·방화벽이 파이썬 요청을 막을 수 있습니다.")
        print("        휴대폰 핫스팟 등 다른 네트워크에서 시도해보세요.")
        return False

    if resp.status_code != 200:
        try:
            msg = resp.json()['error']['message']
        except Exception:
            msg = resp.text[:300]
        print(f"     ❌ 모델 목록 조회 실패 (HTTP {resp.status_code}): {msg}")
        return False

    usable = [m['name'].replace('models/', '') for m in resp.json().get('models', [])
              if 'generateContent' in m.get('supportedGenerationMethods', [])]
    print(f"     · 사용 가능한 모델 {len(usable)}개")

    if GEMINI_MODEL in usable:
        print(f"     ✅ '{GEMINI_MODEL}' 목록에 있음")
        return True

    # 목록에 없는 모델은 이번 실행에서 빼고, GEMINI_MODELS 순서상 다음 모델을 쓴다
    for m in (GEMINI_MODELS or []):
        if m not in usable:
            _GEMINI_EXHAUSTED.add(m)
    alt = next_gemini_model() if GEMINI_MODELS else pick_fallback_model(usable)
    if alt:
        print(f"     ⚠️ '{GEMINI_MODEL}'을 쓸 수 없어 '{alt}'로 자동 변경합니다.")
        print(f"        (고정하려면 GEMINI_MODEL = '{alt}' 로 수정하세요)")
        GEMINI_MODEL = alt
        return True

    print("     ❌ 쓸 수 있는 텍스트 생성 모델이 없습니다.")
    return False


def gemini_call(parts, purpose='요청', model=None, _retried=False,
                json_mode=False, max_tokens=None, _attempt=0):
    """
    Gemini REST API 호출. SDK를 쓰지 않는 이유는 패키지 버전이 자주 바뀌어
    설치 문제가 잦기 때문이다. requests만 있으면 동작한다.

    parts: [{'text': '...'}, {'inline_data': {...}}] 형태의 리스트
    json_mode: True면 응답을 반드시 JSON으로 받도록 강제한다
    """
    global GEMINI_MODEL
    import requests

    model = model or GEMINI_MODEL
    tokens = max_tokens or GEMINI_MAX_TOKENS
    url = f"{GEMINI_API_URL}/{model}:generateContent"

    gen_config = {'maxOutputTokens': tokens, 'temperature': 0.2}
    if json_mode:
        # 모델이 설명이나 코드펜스를 덧붙이지 못하게 응답 형식을 못박는다
        gen_config['responseMimeType'] = 'application/json'

    payload = {'contents': [{'parts': parts}], 'generationConfig': gen_config}

    print(f"  🤖 Gemini({model})에 {purpose} 중...")
    # 이미지가 여러 장이면 응답이 오래 걸린다 (5장 묶음이 3분을 넘긴 적이 있다)
    n_img = sum(1 for p in parts if 'inline_data' in p)
    try:
        resp = requests.post(url, headers=gemini_headers(),
                             json=payload, timeout=180 + 60 * max(0, n_img - 1))
    except requests.exceptions.Timeout:
        # 응답이 너무 늦으면 혼잡과 같게 다룬다: 기다렸다 한 번 더, 그래도 안 되면 다른 모델
        if _attempt < 1:
            print("  ⏳ 응답 시간 초과. 한 번 더 요청합니다.")
            return gemini_call(parts, purpose, model=model, _retried=_retried,
                               json_mode=json_mode, max_tokens=tokens, _attempt=_attempt + 1)
        alt = next_gemini_model(exclude=(model,)) if not _retried else None
        if alt:
            print(f"  🔄 응답이 계속 늦어 '{alt}' 모델로 바꿔 시도합니다.")
            return gemini_call(parts, purpose, model=alt, _retried=True,
                               json_mode=json_mode, max_tokens=tokens)
        raise

    if resp.status_code == 429:
        # 분당 한도인지 하루 한도인지에 따라 대처가 다르므로 서버 설명을 그대로 보여준다
        retry_s = None
        try:
            err = resp.json()['error']
            detail = err.get('message', '')
            for d in err.get('details', []):
                if 'retryDelay' in d:
                    detail += f" (서버 안내: {d['retryDelay']} 후 재시도)"
                    retry_s = float(str(d['retryDelay']).rstrip('s') or 0)
        except Exception:
            detail = resp.text[:300]
        # 분당 한도는 잠깐 기다리면 풀린다. 하루 한도(몇 시간)는 기다리지 않는다.
        if retry_s is not None and retry_s <= 65 and _attempt < GEMINI_RETRY_COUNT:
            print(f"  ⏳ 분당 요청 한도. 서버 안내대로 {retry_s:.0f}초 기다렸다 재시도합니다.")
            time.sleep(retry_s + 1)
            return gemini_call(parts, purpose, model=model, _retried=_retried,
                               json_mode=json_mode, max_tokens=tokens,
                               _attempt=_attempt + 1)
        # 하루 한도: 이 모델은 오늘 다 썼다. 한도는 모델마다 따로 매겨지므로
        # GEMINI_MODELS 의 다음 모델로 넘어가고, 이번 실행에서는 그 모델을 계속 쓴다.
        _GEMINI_EXHAUSTED.add(model)
        alt = next_gemini_model() if GEMINI_AUTO_FALLBACK else None
        if alt:
            print(f"  ⚠️ '{model}' 오늘 한도 소진. '{alt}' 모델로 넘어갑니다.")
            GEMINI_MODEL = alt
            return gemini_call(parts, purpose, model=alt, json_mode=json_mode,
                               max_tokens=tokens)
        raise GeminiQuotaExhausted(
            f"쓸 수 있는 모델의 하루 한도를 모두 썼습니다 "
            f"({', '.join(sorted(_GEMINI_EXHAUSTED))}). {detail}")

    # 503(서버 혼잡)·500은 코드 문제가 아니라 일시적 장애다. 기다렸다 다시 보낸다.
    if resp.status_code in (500, 502, 503, 504):
        if _attempt < GEMINI_RETRY_COUNT:
            wait = GEMINI_RETRY_WAIT * (2 ** _attempt)   # 2초 → 4초 → 8초
            print(f"  ⏳ 서버 혼잡(HTTP {resp.status_code}). "
                  f"{wait}초 후 재시도합니다 "
                  f"({_attempt + 1}/{GEMINI_RETRY_COUNT})")
            time.sleep(wait)
            return gemini_call(parts, purpose, model=model, _retried=_retried,
                               json_mode=json_mode, max_tokens=tokens,
                               _attempt=_attempt + 1)
        # 같은 모델만 계속 두드려봐야 소용없다. 혼잡은 모델별로 다르므로 갈아탄다.
        # (한도 소진과 달리 일시적이므로 이 모델을 '다 쓴 모델'로 표시하지는 않는다)
        if not _retried and GEMINI_AUTO_FALLBACK:
            alt = next_gemini_model(exclude=(model,))
            if alt:
                print(f"  🔄 혼잡이 계속되어 '{alt}' 모델로 바꿔 시도합니다.")
                result = gemini_call(parts, purpose, model=alt, _retried=True,
                                     json_mode=json_mode, max_tokens=tokens)
                # 대체 모델이 됐으면 이번 실행 동안은 그 모델을 계속 쓴다.
                # 그러지 않으면 호출마다 혼잡한 모델에 재시도를 반복해서
                # 시간도 들고, 그 요청들이 무료 한도(429)를 깎아 먹는다.
                if model == GEMINI_MODEL:
                    GEMINI_MODEL = alt
                    print(f"  📌 이번 실행에서는 '{alt}' 모델을 계속 사용합니다.")
                return result
        raise RuntimeError(
            f"서버 혼잡(HTTP {resp.status_code})이 계속됩니다. "
            "잠시 후 다시 실행하거나 GEMINI_MODEL을 다른 모델로 바꿔보세요.")

    if resp.status_code != 200:
        # 서버가 보낸 실제 메시지를 그대로 보여준다. 임의로 해석하면 원인을 놓친다.
        try:
            server_msg = resp.json()['error']['message']
        except Exception:
            server_msg = resp.text[:400]
        print(f"  ⚠️ HTTP {resp.status_code} — {server_msg}")
        print(f"     요청 URL: {url}")

        # 모델 문제로 보이면 실제 사용 가능한 모델을 조회해 한 번만 자동 재시도
        # 모델이 없거나 막혔으면(404) 이 실행에서는 빼고 다음 모델로 넘어간다
        if resp.status_code == 404 and GEMINI_AUTO_FALLBACK:
            _GEMINI_EXHAUSTED.add(model)
            alt = next_gemini_model()
            if alt:
                print(f"  🔄 '{model}'을 쓸 수 없어 '{alt}' 모델로 넘어갑니다.")
                GEMINI_MODEL = alt
                return gemini_call(parts, purpose, model=alt, json_mode=json_mode,
                                   max_tokens=tokens)
        if resp.status_code == 400 and not _retried and GEMINI_AUTO_FALLBACK:
            alt = next_gemini_model(exclude=(model,))
            if alt:
                print(f"  🔄 '{alt}' 모델로 다시 시도합니다.")
                return gemini_call(parts, purpose, model=alt, _retried=True,
                                   json_mode=json_mode, max_tokens=tokens)

        raise RuntimeError(f"Gemini API 오류 {resp.status_code}: {server_msg}")

    data = resp.json()
    candidate = (data.get('candidates') or [{}])[0]
    finish = candidate.get('finishReason', '')

    try:
        parts_out = candidate['content']['parts']
    except KeyError:
        # 안전 필터에 걸리거나, 추론만 하다 토큰을 다 써서 본문이 비었을 때
        if finish == 'MAX_TOKENS' and not _retried:
            print(f"  ⚠️ 출력 토큰({tokens})을 다 써서 응답이 비었습니다. "
                  f"{tokens * 3}으로 늘려 다시 시도합니다.")
            return gemini_call(parts, purpose, model=model, _retried=True,
                               json_mode=json_mode, max_tokens=tokens * 3)
        raise RuntimeError(f"응답에 텍스트가 없습니다 (종료 사유: {finish}). "
                           f"{str(data)[:200]}")

    text = ''.join(p.get('text', '') for p in parts_out).strip()

    # 응답이 중간에 잘렸으면 JSON이 깨져 파싱이 실패한다. 토큰을 늘려 다시.
    if finish == 'MAX_TOKENS':
        if not _retried:
            print(f"  ⚠️ 응답이 토큰 한도({tokens})에서 잘렸습니다. "
                  f"{tokens * 3}으로 늘려 다시 시도합니다.")
            return gemini_call(parts, purpose, model=model, _retried=True,
                               json_mode=json_mode, max_tokens=tokens * 3)
        print(f"  ⚠️ 응답이 또 잘렸습니다. GEMINI_MAX_TOKENS를 더 올려주세요.")

    global LAST_GEMINI_MODEL
    LAST_GEMINI_MODEL = model
    return text


def image_to_part(image_bgr):
    """OpenCV 이미지 → Gemini inline_data 파트"""
    import base64
    ok, buf = cv2.imencode('.png', image_bgr)
    if not ok:
        raise RuntimeError("이미지 인코딩 실패")
    return {'inline_data': {'mime_type': 'image/png',
                            'data': base64.b64encode(buf.tobytes()).decode('ascii')}}


def parse_ocr_json(raw):
    """LLM이 돌려준 JSON을 줄 목록으로 변환"""
    raw = raw.replace('```json', '').replace('```', '').strip()
    parsed = None

    try:
        parsed = json.loads(raw)['lines']
    except (json.JSONDecodeError, KeyError):
        # 응답이 중간에 잘려 JSON이 깨진 경우, 완성된 항목만이라도 건져낸다.
        # 그냥 줄 단위로 저장하면 JSON 문법이 그대로 결과에 섞여버린다.
        items = re.findall(
            r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"'
            r'(?:[^{}]*?"kind"\s*:\s*"(\w+)")?'
            r'(?:[^{}]*?"column"\s*:\s*(\d+))?[^{}]*\}', raw)
        if items:
            print(f"  ⚠️ JSON이 깨져 있어 완성된 {len(items)}개 항목만 복구했습니다.")
            print("     (응답이 잘렸을 수 있습니다. GEMINI_MAX_TOKENS를 올려보세요)")
            parsed = [{'text': t.encode().decode('unicode_escape')
                       if '\\u' in t else t,
                       'kind': k or None,
                       'column': int(c) if c else 0} for t, k, c in items]
        else:
            print("  ⚠️ JSON 파싱 실패 — 응답을 줄 단위로 저장합니다.")
            parsed = [{'text': ln.strip()} for ln in raw.splitlines() if ln.strip()]

    lines = []
    for order, item in enumerate(parsed):
        text = (item.get('text') or '').strip()
        if not text:
            continue
        # 좌표가 없으므로 순서를 좌표 대신 쓴다 (3단계 정렬이 순서를 그대로 보존)
        lines.append({'text': text, 'conf': 100.0,
                      'kind': item.get('kind'),
                      'x1': 0, 'y1': order, 'x2': 0, 'y2': order,
                      'column': int(item.get('column', 0))})
    return lines
