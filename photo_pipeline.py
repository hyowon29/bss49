"""
판서 사진 처리 (영상이 아니라 판서 사진 한 장이 입력일 때): 2단계 글자 인식,
2-2단계 그림·표 영역 해설, 3단계 노트 정리, 4단계 설명 음성.

이 모듈은 board_pipeline.py 가 설정을 ctx 에 넘긴 뒤에 불러온다.
"""
# ==========================================
# 2단계: 복구된 배경 이미지에서 텍스트 추출
# ==========================================
# [열 단위 인식]
# 판서가 여러 단으로 나뉘어 있으면 화면 전체를 한 번에 OCR해선 안 된다.
# PSM 6은 균일한 블록을 가정하므로 서로 다른 단의 글자를 한 줄로 이어 읽는다.
# 잉크의 세로 투영에서 빈 띠를 찾아 단을 자른 뒤, 각 단을 독립적으로 인식한다.
# 덤으로 읽기 순서(왼쪽 단 → 오른쪽 단)까지 자동으로 확정된다.
# ==========================================
# 2-2단계: 그림·표 영역 인식 및 해설 생성
# ==========================================
# [왜 따로 다루는가]
# 표와 그래프는 글자만 뽑으면 의미가 사라진다. "0  1/2  √2/2  √3/2  1" 을
# 나열해봐야 어느 각도의 사인값인지 알 수 없다. 행과 열이라는 구조 자체가
# 정보이기 때문이다. 그래서 이런 영역은 OCR이 아니라 통째로 잘라
# 멀티모달 AI에 넘겨 '구조를 보존한 텍스트'와 '소리 내어 읽을 문장'을 함께 받는다.
#
# [검출 원리]
# 표와 그래프에는 긴 직선(괘선, 축)이 있다. 글자에는 없다.
# 가로로 긴 커널과 세로로 긴 커널로 모폴로지 열림을 하면 직선만 남으므로,
# 그 직선들이 모인 영역을 그림 후보로 본다.
# ==========================================
# 3단계: 인식된 텍스트를 순서대로 정리
# ==========================================
# 2단계에서 단을 잘라 읽었으므로 읽기 순서는 이미 확정돼 있다.
# 여기서는 제목/항목/수식을 분류하고 끊긴 문장을 합쳐 노트 형태로 만든다.
# ==========================================
# 4단계: 설명체로 변환 후 TTS로 mp3 저장 (판서 사진 처리용)
# ==========================================

from ctx import (ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C_VALUE, CLAHE_CLIP, CLAUDE_MODEL,
                 CLEAN_COMPONENTS, COLUMN_INK_THRESHOLD, COLUMN_MIN_GAP, COLUMN_MIN_WIDTH,
                 COMP_MAX_HEIGHT_RATIO, COMP_MAX_WIDTH_RATIO, COMP_MIN_AREA, CROP_MARGIN,
                 DESKEW_ANGLE_LIMIT, EASYOCR_GPU, EASYOCR_LOW_TEXT, EASYOCR_MAG_RATIO,
                 EASYOCR_MIN_CONF, EASYOCR_TEXT_TH, FIGURE_BACKEND, FIGURE_DEBUG_DIR,
                 FIGURE_LINE_BALANCE, FIGURE_LINE_LENGTH, FIGURE_MIN_H_RATIO, FIGURE_MIN_W_RATIO,
                 FIGURE_PADDING, FIGURE_TEST_IMAGE, FIGURE_WHOLE_IMAGE, FINAL_MP3,
                 HEADING_HEIGHT_RATIO, ILLUM_KERNEL, LLM_PROVIDER, MANUAL_COLUMN_X,
                 MANUAL_FIGURE_BOXES, MEDIAN_K, MORPH_KERNEL, MORPH_MODE, NARRATION_PROMPT,
                 OCR_BACKEND, OCR_DEBUG_DIR, OCR_FALLBACK_BACKEND, OCR_LANG_CANDIDATES,
                 OCR_MIN_CONF, OCR_OEM, OCR_PSM, OCR_TARGET_IMAGE, OUT_DIR, RUN_FIGURE,
                 RUN_STAGE2, RUN_STAGE3, RUN_STAGE4, SPLIT_COLUMNS, TTS_ENGINE, TTS_VOICE,
                 UPSCALE, USE_LLM, VISION_OCR_PROMPT, clean_for_tts, cv2, gemini_call,
                 gemini_preflight, image_to_part, json, np, os, out, parse_ocr_json, pytesseract,
                 re, with_subject)  # noqa: F401
from lecture_audio import (synthesize)  # noqa: F401
from scene_commentary import (describe_figure)  # noqa: F401


# --- 전처리 함수들 ---
def to_grayscale(image):
    """1. 그레이스케일 변환"""
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
def correct_illumination(gray, kernel_size=ILLUM_KERNEL):
    """
    2. 조명 불균일 보정 (배경 나누기)

    큰 블러로 '조명 지도'를 만들어 원본을 그것으로 나눈다.
    화이트보드 반사, 형광등 얼룩, 한쪽만 밝은 사진이 평평해진다.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    background = np.where(background == 0, 1, background).astype(np.float32)
    normalized = (gray.astype(np.float32) / background) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)
def remove_noise(gray, k=MEDIAN_K):
    """3. 소금후추 노이즈 제거 (약하게)"""
    return cv2.medianBlur(gray, k)
def _text_mask(gray):
    """글자 픽셀만 255로 만드는 마스크 (Otsu 반전)"""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask
def upscale(gray, factor=UPSCALE):
    """5. 확대 — 화질 향상이 아니라 Tesseract가 선호하는 글자 크기로 맞추는 것"""
    if factor is None or abs(factor - 1.0) < 1e-3:
        return gray
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
def binarize_adaptive(gray):
    """6-A. 조명이 불균일할 때 유리 (지역별 임계값)"""
    block = ADAPTIVE_BLOCK_SIZE if ADAPTIVE_BLOCK_SIZE % 2 == 1 else ADAPTIVE_BLOCK_SIZE + 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, ADAPTIVE_C_VALUE)
def binarize_otsu(gray):
    """6-B. 조명이 균일할 때 유리 (전역 임계값, 획이 깨끗하게 남음)"""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
def enhance_contrast(gray):
    """6-C. 이진화 없이 대비만 끌어올린 버전 (CLAHE)"""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
    return clahe.apply(gray)
def morphological_ops(binary, mode=MORPH_MODE):
    """
    7. 모폴로지 연산

    글자는 검정(0), 배경은 흰색(255)이다.
      - 끊긴 획 연결 → MORPH_CLOSE
      - 배경 점 제거 → MORPH_OPEN
    """
    if mode == 'none':
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL)
    op = cv2.MORPH_CLOSE if mode == 'close' else cv2.MORPH_OPEN
    return cv2.morphologyEx(binary, op, kernel, iterations=1)
# --- 분석용 마스크 만들기 ---
def analyze_layers(gray):
    """
    글자 마스크와 '글자가 아닌 것' 마스크를 분리해서 만든다.

    조명 보정은 여기(분석)에서만 쓴다. OCR 이미지에까지 적용하면 대비가 눌려
    오히려 인식률이 떨어진다(실측: Otsu 77% vs 조명보정+Otsu 67%).

    반환: (keep=글자 마스크, erase=테두리·사람 등 지울 영역 마스크)
    """
    illum = correct_illumination(gray)
    den = remove_noise(illum)
    mask = _text_mask(den)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    h, w = mask.shape
    keep = np.zeros_like(mask)
    erase = np.zeros_like(mask)
    if not CLEAN_COMPONENTS:
        return mask, erase

    max_w, max_h = w * COMP_MAX_WIDTH_RATIO, h * COMP_MAX_HEIGHT_RATIO
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    n_erase = 0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        cw, ch = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if area < COMP_MIN_AREA:
            continue
        if cw > max_w or ch > max_h:
            erase[labels == i] = 255      # 칠판 테두리, 사람, 벽 경계선 등
            n_erase += 1
        else:
            keep[labels == i] = 255       # 글자 크기의 덩어리

    if n_erase:
        erase = cv2.dilate(erase, np.ones((9, 9), np.uint8), iterations=2)
        print(f"  🧹 글자가 아닌 덩어리 {n_erase}개 제거 (테두리·사람·얼룩 등)")
    return keep, erase
def make_ocr_image(gray, erase):
    """OCR에 넣을 이미지: 원본 그레이에서 '지울 영역'만 흰색으로"""
    out = gray.copy()
    out[erase > 0] = 255
    return out
def mask_bbox(mask, margin=CROP_MARGIN):
    """마스크에 표시된 영역의 경계 상자. 없으면 None"""
    cols = np.where(mask.sum(axis=0) > 0)[0]
    rows = np.where(mask.sum(axis=1) > 0)[0]
    if len(cols) == 0 or len(rows) == 0:
        return None
    h, w = mask.shape
    return (max(0, cols[0] - margin), max(0, rows[0] - margin),
            min(w, cols[-1] + margin), min(h, rows[-1] + margin))
# --- 기울기 보정 ---
def skew_angle_from_mask(mask, limit=DESKEW_ANGLE_LIMIT):
    """글자 마스크를 가로로 뭉쳐 '글줄' 덩어리를 만든 뒤 각도를 잰다"""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    merged = cv2.dilate(mask, kernel, iterations=2)
    coords = cv2.findNonZero(merged)
    if coords is None or len(coords) < 10:
        return 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle > 45:                     # OpenCV 4.5+ 는 (0, 90] 범위 반환
        angle -= 90
    return 0.0 if (abs(angle) < 0.1 or abs(angle) > limit) else float(angle)
def rotate_image(image, angle, border_value=255):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)
# --- 단(column) 분리 ---
def find_columns(mask):
    """
    글자 마스크의 세로 투영에서 빈 띠를 찾아 단 경계를 잡는다.
    반환: [(x1, x2), ...] 왼쪽부터 순서대로
    """
    if MANUAL_COLUMN_X:
        edges = [0] + sorted(MANUAL_COLUMN_X) + [mask.shape[1]]
        return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    projection = (mask > 0).sum(axis=0)
    if projection.max() == 0:
        return [(0, mask.shape[1])]

    threshold = max(1, int(projection.max() * COLUMN_INK_THRESHOLD))
    active = projection > threshold

    columns, start, gap = [], None, 0
    for x, is_active in enumerate(active):
        if is_active:
            if start is None:
                start = x
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= COLUMN_MIN_GAP:
                    columns.append((start, x - gap))
                    start = None
                    gap = 0
    if start is not None:
        columns.append((start, len(active)))

    columns = [(a, b) for a, b in columns if b - a >= COLUMN_MIN_WIDTH]
    return columns if columns else [(0, mask.shape[1])]
def save_column_debug(gray, mask, columns, path):
    """단 경계를 그린 진단 이미지. 검출이 이상하면 여기부터 확인."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vis[mask > 0] = (0, 0, 255)          # 글자로 인정된 픽셀을 빨갛게
    for i, (x1, x2) in enumerate(columns):
        cv2.rectangle(vis, (x1, 0), (x2, vis.shape[0] - 1), (0, 180, 0), 3)
        cv2.putText(vis, str(i + 1), (x1 + 10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 180, 0), 3)
    cv2.imwrite(path, vis)
# --- OCR 실행 ---
def ocr_data_of(image, lang):
    """Tesseract 상세 데이터와 평가 점수를 함께 반환"""
    config = f'-l {lang} --oem {OCR_OEM} --psm {OCR_PSM}'
    data = pytesseract.image_to_data(image, config=config,
                                     output_type=pytesseract.Output.DICT)
    confs = []
    for word, conf in zip(data['text'], data['conf']):
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            continue
        if conf >= 0 and word.strip():
            confs.append(conf)

    mean_conf = sum(confs) / len(confs) if confs else 0.0
    # 신뢰도만 보면 단어 한두 개만 읽고 100%가 나오므로 단어 수를 함께 반영
    return data, mean_conf, len(confs), mean_conf * (len(confs) ** 0.5)
def data_to_lines(data, offset=(0, 0), scale=1.0, min_conf=OCR_MIN_CONF):
    """낱단어를 (block, par, line) 기준으로 묶어 줄 단위로 복원"""
    ox, oy = offset
    groups = {}
    for i, word in enumerate(data['text']):
        word = word.strip()
        if not word:
            continue
        try:
            conf = float(data['conf'][i])
        except (TypeError, ValueError):
            continue
        if conf < min_conf:
            continue

        key = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
        x, y = data['left'][i], data['top'][i]
        w, h = data['width'][i], data['height'][i]
        g = groups.setdefault(key, {'words': [], 'confs': [],
                                    'x1': 10 ** 9, 'y1': 10 ** 9, 'x2': -1, 'y2': -1})
        g['words'].append(word)
        g['confs'].append(conf)
        g['x1'] = min(g['x1'], x)
        g['y1'] = min(g['y1'], y)
        g['x2'] = max(g['x2'], x + w)
        g['y2'] = max(g['y2'], y + h)

    lines = []
    for g in groups.values():
        lines.append({
            'text': ' '.join(g['words']),
            'conf': round(sum(g['confs']) / len(g['confs']), 1),
            'x1': int(g['x1'] / scale) + ox, 'y1': int(g['y1'] / scale) + oy,
            'x2': int(g['x2'] / scale) + ox, 'y2': int(g['y2'] / scale) + oy,
        })
    lines.sort(key=lambda ln: (ln['y1'], ln['x1']))
    return lines
def ocr_with_tesseract(ocr_img, keep_mask, column_bounds):
    """단별로 잘라 Tesseract로 인식. 버전 3종 × 언어 후보를 모두 시도해 최적을 채택."""
    all_lines = []
    for col_idx, (cx1, cx2) in enumerate(column_bounds):
        # 위아래 여백은 '글자 마스크' 기준으로 잘라야 한다.
        # 밝기 기준으로 자르면 칠판 밖의 벽까지 포함돼 Otsu 임계값이 망가진다.
        box = mask_bbox(keep_mask[:, cx1:cx2])
        if box is None:
            continue
        _, cy1, _, cy2 = box

        col_scaled = upscale(ocr_img[cy1:cy2, cx1:cx2])
        versions = {
            'A_Otsu이진화': morphological_ops(binarize_otsu(col_scaled)),
            'B_적응형이진화': morphological_ops(binarize_adaptive(col_scaled)),
            'C_대비보정': enhance_contrast(col_scaled),
        }

        best = None   # (점수, 버전명, 언어, data, 신뢰도, 단어수)
        for vname, vimg in versions.items():
            for lang in OCR_LANG_CANDIDATES:
                data, conf, n_words, score = ocr_data_of(vimg, lang)
                if best is None or score > best[0]:
                    best = (score, vname, lang, data, conf, n_words)

        score, vname, lang, data, conf, n_words = best
        cv2.imwrite(os.path.join(OCR_DEBUG_DIR, f'col{col_idx + 1}_{vname}.png'),
                    versions[vname])
        print(f"  ── 단 {col_idx + 1}: [{vname} / {lang}] 신뢰도 {conf:.1f}%")

        lines = data_to_lines(data, offset=(cx1, cy1), scale=UPSCALE)
        for ln in lines:
            ln['column'] = col_idx
        all_lines.extend(lines)
    return all_lines
def ocr_with_easyocr(image, column_bounds):
    """
    EasyOCR로 인식. 딥러닝 기반이라 손글씨에서 Tesseract보다 낫다.
    좌표를 주므로 단 배정과 정렬이 그대로 가능하다.
    """
    import easyocr

    print("  🧠 EasyOCR 모델 로딩 중... (첫 실행은 다운로드 때문에 오래 걸립니다)")
    reader = easyocr.Reader(['ko', 'en'], gpu=EASYOCR_GPU, verbose=False)

    results = reader.readtext(image, detail=1, paragraph=False,
                              mag_ratio=EASYOCR_MAG_RATIO,
                              text_threshold=EASYOCR_TEXT_TH,
                              low_text=EASYOCR_LOW_TEXT)
    print(f"  🔎 EasyOCR이 {len(results)}개의 텍스트 영역을 찾았습니다.")

    lines, dropped = [], 0
    for box, text, conf in results:
        text = text.strip()
        if not text:
            continue
        if conf * 100 < EASYOCR_MIN_CONF:
            dropped += 1
            continue
        xs = [int(p[0]) for p in box]
        ys = [int(p[1]) for p in box]
        cx = sum(xs) / len(xs)

        column = 0
        for i, (a, b) in enumerate(column_bounds):
            if a <= cx <= b:
                column = i
                break
        else:
            # 어느 단에도 안 들어가면 가장 가까운 단에 배정
            column = min(range(len(column_bounds)),
                         key=lambda i: abs(cx - sum(column_bounds[i]) / 2))

        lines.append({'text': text, 'conf': round(conf * 100, 1),
                      'x1': min(xs), 'y1': min(ys), 'x2': max(xs), 'y2': max(ys),
                      'column': column})

    if dropped:
        print(f"  🗑️  신뢰도 {EASYOCR_MIN_CONF}% 미만이라 버린 조각: {dropped}개")
    if not lines and results:
        print("  ⚠️ 전부 신뢰도 미달로 버려졌습니다. EASYOCR_MIN_CONF를 더 낮춰보세요.")

    lines.sort(key=lambda ln: (ln['column'], ln['y1'], ln['x1']))
    return lines
def ocr_with_gemini(image_bgr):
    """Gemini 비전으로 판서 읽기. Flash 모델은 무료 등급으로 쓸 수 있다."""
    raw = gemini_call([image_to_part(image_bgr),
                       {'text': with_subject(VISION_OCR_PROMPT)}],
                      purpose='판서 이미지 인식 요청', json_mode=True)
    return parse_ocr_json(raw)
def ocr_with_claude(image_bgr):
    """
    Claude 비전 API로 인식. 손글씨·수식·기호를 사람 수준으로 읽는다.
    좌표는 주지 않으므로 모델이 알려준 읽기 순서와 단 번호를 그대로 신뢰한다.
    """
    import base64
    import anthropic

    api_key = os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        raise RuntimeError("환경변수 ANTHROPIC_API_KEY 가 설정되지 않았습니다.")

    ok, buf = cv2.imencode('.png', image_bgr)
    if not ok:
        raise RuntimeError("이미지 인코딩 실패")
    b64 = base64.b64encode(buf.tobytes()).decode('ascii')

    print("  🤖 Claude 비전 API에 판서 이미지를 보내는 중...")
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4000,
        messages=[{'role': 'user', 'content': [
            {'type': 'image',
             'source': {'type': 'base64', 'media_type': 'image/png', 'data': b64}},
            {'type': 'text', 'text': with_subject(VISION_OCR_PROMPT)},
        ]}],
    )

    raw = ''.join(b.text for b in resp.content if b.type == 'text')
    return parse_ocr_json(raw)
ocr_lines = []       # 3단계로 넘길 줄 목록 (열/좌표 정보 포함)
def sort_by_depth(boxes):
    """
    겹쳐 있는 영역은 안쪽(Depth가 깊은) 것부터 설명한다.
    큰 상자 안에 작은 상자가 들어 있으면 작은 쪽을 먼저 말해야
    "표 안의 그래프" 같은 구조가 제대로 전달된다.
    """
    def depth(b):
        x1, y1, x2, y2 = b
        return sum(1 for o in boxes
                   if o != b and o[0] <= x1 and o[1] <= y1
                   and o[2] >= x2 and o[3] >= y2)

    return sorted(boxes, key=lambda b: (-depth(b), b[1], b[0]))
def detect_line_structures(gray):
    """
    긴 가로선과 세로선을 따로 추출한다. 표의 괘선과 그래프의 축이 여기 걸린다.
    가로·세로를 분리해 두는 이유는 뒤에서 '둘 다 있는가'로 표를 가려내기 위해서다.
    반환: (가로선 마스크, 세로선 마스크)
    """
    h, w = gray.shape
    binary = _text_mask(gray)

    h_len = max(15, int(w * FIGURE_LINE_LENGTH))
    v_len = max(15, int(h * FIGURE_LINE_LENGTH))

    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    return horizontal, vertical
def detect_figure_regions(gray):
    """
    그림·표로 보이는 영역의 경계 상자 목록을 돌려준다.
    반환: [(x1, y1, x2, y2), ...]
    """
    if MANUAL_FIGURE_BOXES:
        return [tuple(b) for b in MANUAL_FIGURE_BOXES]

    h, w = gray.shape
    horizontal, vertical = detect_line_structures(gray)
    lines = cv2.bitwise_or(horizontal, vertical)

    # 흩어진 선 조각을 하나의 덩어리로 묶는다
    merge = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    merged = cv2.dilate(lines, merge, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    boxes = []
    for i in range(1, n):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]

        if bw < w * FIGURE_MIN_W_RATIO or bh < h * FIGURE_MIN_H_RATIO:
            continue

        # 화이트보드 테두리는 화면을 가로지르는 얇고 긴 띠로 나타난다
        if (bw > w * 0.9 and bh < h * 0.25) or (bh > h * 0.9 and bw < w * 0.25):
            continue

        # 표와 그래프에는 가로선과 세로선이 함께 있다. 테두리나 밑줄은 한쪽뿐이다.
        h_count = np.count_nonzero(horizontal[y:y + bh, x:x + bw])
        v_count = np.count_nonzero(vertical[y:y + bh, x:x + bw])
        balance = min(h_count, v_count) / max(h_count, v_count, 1)
        if balance < FIGURE_LINE_BALANCE:
            continue

        pad = FIGURE_PADDING
        boxes.append((max(0, x - pad), max(0, y - pad),
                      min(w, x + bw + pad), min(h, y + bh + pad)))

    boxes.sort(key=lambda b: (b[1], b[0]))      # 위 → 아래, 왼 → 오른쪽
    return boxes
figure_blocks = []     # 3단계로 넘길 그림 해설 목록
# 2단계에서 단을 잘라 읽었으므로 읽기 순서는 이미 확정돼 있다.
# 여기서는 제목/항목/수식을 분류하고 끊긴 문장을 합쳐 노트 형태로 만든다.
BULLET_RE = re.compile(r'^\s*([-•·*▪◦※]|\(?\d{1,2}[).]|[①-⑳])\s*')
HEADING_HINT = re.compile(r'^\s*[\[【(]?\s*(제?\s*\d+\s*[장절]|[IVX]+\.|\d+\.\s*\S)')
DATE_RE = re.compile(r'^\s*\d{4}\s*[.\-/]\s*\d{1,2}\s*[.\-/]\s*\d{1,2}')
def classify_lines(lines):
    """제목 / 항목 / 수식 / 본문 분류"""
    heights = sorted(ln['y2'] - ln['y1'] for ln in lines)
    median_h = heights[len(heights) // 2] if heights else 0

    for ln in lines:
        if ln.get('kind'):        # claude 백엔드는 이미 분류돼 있음
            continue
        text = ln['text']
        h = ln['y2'] - ln['y1']
        if BULLET_RE.match(text):
            ln['kind'] = 'bullet'
        elif DATE_RE.match(text):
            ln['kind'] = 'text'
        elif median_h and h >= median_h * HEADING_HEIGHT_RATIO:
            ln['kind'] = 'heading'
        elif HEADING_HINT.match(text) or (len(text) <= 20 and text.endswith(':')):
            ln['kind'] = 'heading'
        elif re.search(r'[=+×÷∫∑√±≤≥]|\d\s*[/^]\s*\d', text):
            ln['kind'] = 'formula'
        else:
            ln['kind'] = 'text'
    return lines
def merge_wrapped(lines):
    """다음 줄로 넘어간 문장을 합친다 (제목/항목은 합치지 않음)"""
    merged = []
    for ln in lines:
        if (merged and ln['kind'] == 'text' and merged[-1]['kind'] == 'text'
                and merged[-1].get('column') == ln.get('column')
                and not re.search(r'[.!?。]\s*$', merged[-1]['text'])
                and len(merged[-1]['text']) > 12):
            merged[-1]['text'] = merged[-1]['text'].rstrip() + ' ' + ln['text'].lstrip()
        else:
            merged.append(dict(ln))
    return merged
organized_blocks = []
SYMBOL_MAP = [
    (r'→', ' 그래서 '), (r'⇒', ' 따라서 '), (r'∴', ' 따라서 '),
    (r'∵', ' 왜냐하면 '), (r'≠', ' 는 같지 않고 '), (r'≤', ' 는 이하이고 '),
    (r'≥', ' 는 이상이고 '), (r'±', ' 플러스 마이너스 '),
    (r'×', ' 곱하기 '), (r'÷', ' 나누기 '), (r'=', ' 는 '),
    (r'\+', ' 더하기 '), (r'%', ' 퍼센트 '),
]
def narrate_rule_based(blocks):
    """API 없이 쓰는 대안. 문장을 복원하진 못하고 읽을 수 있게 다듬기만 한다."""
    out, bullet_no = [], 0
    order = ['첫째', '둘째', '셋째', '넷째', '다섯째', '여섯째']

    for b in blocks:
        # 그림 해설은 이미 소리 내어 읽도록 작성돼 있으므로 그대로 쓴다
        if b['kind'] == 'figure':
            if b.get('speech'):
                out.append(b['speech'])
            continue

        text = b['text']
        for pat, rep in SYMBOL_MAP:
            text = re.sub(pat, rep, text)
        text = BULLET_RE.sub('', text)
        text = re.sub(r'[\[\]{}<>#*`~|]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        if not text:
            continue

        if b['kind'] == 'heading':
            bullet_no = 0
            out.append(f"{text}에 대해 살펴보겠습니다.")
        elif b['kind'] == 'bullet':
            bullet_no += 1
            head = order[bullet_no - 1] if bullet_no <= len(order) else f"{bullet_no}번째"
            out.append(f"{head}, {text}.")
        elif b['kind'] == 'formula':
            out.append(f"식으로 쓰면, {text}.")
        else:
            out.append(text if text.endswith(('.', '요', '다')) else text + '.')
    return '\n'.join(out)
def narrate_with_llm(blocks):
    """LLM으로 OCR 오탈자 보정 + 설명체 변환"""
    parts = []
    for b in blocks:
        if b['kind'] == 'figure':
            # 그림 해설은 이미 완성된 낭독문이므로 그대로 넘기고 수정하지 않게 한다
            parts.append(f"[figure/수정금지] {b.get('speech', b['text'])}")
        else:
            parts.append(f"[{b['kind']}] {b['text']}")
    prompt = with_subject(NARRATION_PROMPT) + '\n' + '\n'.join(parts)

    if LLM_PROVIDER == 'gemini':
        return gemini_call([{'text': prompt}], purpose='설명체 변환 요청')

    import anthropic
    api_key = os.environ.get('ANTHROPIC_API_KEY')
    if not api_key:
        raise RuntimeError("환경변수 ANTHROPIC_API_KEY 가 설정되지 않았습니다.")

    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4000,
        messages=[{'role': 'user', 'content': prompt}],
    )
    return ''.join(b.text for b in resp.content if b.type == 'text').strip()


def run():
    """이 단계를 실행한다 (board_pipeline.py 가 부른다)"""
    if RUN_STAGE2:
        print("\n🔍 [2단계] OCR 최적화 전처리 및 텍스트 추출을 시작합니다...")

        if not os.path.exists(OCR_TARGET_IMAGE):
            print(f"❌ 이미지를 찾을 수 없어 텍스트 추출을 건너뜁니다: {OCR_TARGET_IMAGE}")
        else:
            print(f"  📖 대상 이미지: {OCR_TARGET_IMAGE}")
            original_img = cv2.imread(OCR_TARGET_IMAGE)
            gray_img = to_grayscale(original_img)

            # 분석용 마스크(조명보정 사용) / OCR용 이미지(원본 그레이) 분리
            keep_mask, erase_mask = analyze_layers(gray_img)
            ocr_img = make_ocr_image(gray_img, erase_mask)

            skew_angle = skew_angle_from_mask(keep_mask)
            if skew_angle:
                print(f"  📐 기울기 보정: {skew_angle:+.2f}°")
                ocr_img = rotate_image(ocr_img, skew_angle, 255)
                keep_mask = rotate_image(keep_mask, skew_angle, 0)
            else:
                print("  📐 기울기 보정: 불필요")

            os.makedirs(OCR_DEBUG_DIR, exist_ok=True)
            if SPLIT_COLUMNS:
                column_bounds = find_columns(keep_mask)
                print(f"  📊 {len(column_bounds)}개의 단을 검출했습니다: "
                      + ', '.join(f'{a}~{b}' for a, b in column_bounds))
                if len(column_bounds) == 1:
                    print(f"  ⚠️ 단이 하나로 잡혔습니다. 판서가 여러 단이라면 "
                          f"{OCR_DEBUG_DIR}/columns.png 를 열어 확인하고 "
                          "COLUMN_MIN_GAP을 낮추거나 MANUAL_COLUMN_X로 직접 지정하세요.")
            else:
                column_bounds = [(0, keep_mask.shape[1])]

            save_column_debug(ocr_img, keep_mask, column_bounds,
                              os.path.join(OCR_DEBUG_DIR, 'columns.png'))

            # 엔진별로 결과 파일을 따로 남긴다. 한 파일에 덮어쓰면 실패했을 때
            # 이전 엔진의 결과가 그대로 남아 성공한 것처럼 보인다.
            def run_backend(name):
                if name == 'gemini':
                    return ocr_with_gemini(original_img)
                if name == 'claude':
                    return ocr_with_claude(original_img)
                if name == 'easyocr':
                    return ocr_with_easyocr(ocr_img, column_bounds)
                return ocr_with_tesseract(ocr_img, keep_mask, column_bounds)

            backend = OCR_BACKEND
            print(f"  🔧 OCR 엔진: {backend}")

            # API 엔진은 실행 전에 연결을 점검한다. 문제가 있으면 원인을 출력하고
            # 무료 엔진으로 자동 전환해서, 어떤 경우에도 결과는 나오게 한다.
            if backend == 'gemini' and not gemini_preflight():
                print(f"  ↩️  Gemini를 쓸 수 없어 '{OCR_FALLBACK_BACKEND}'로 전환합니다.")
                backend = OCR_FALLBACK_BACKEND

            result_txt = out(f'extracted_text_{backend}.txt')
            if os.path.exists(result_txt):
                os.remove(result_txt)

            try:
                try:
                    ocr_lines = run_backend(backend)
                except Exception as e:
                    if backend == OCR_FALLBACK_BACKEND:
                        raise
                    print(f"\n  ⚠️ {backend} 실패: {e}")
                    print(f"  ↩️  '{OCR_FALLBACK_BACKEND}'로 다시 시도합니다.")
                    backend = OCR_FALLBACK_BACKEND
                    result_txt = out(f'extracted_text_{backend}.txt')
                    ocr_lines = run_backend(backend)

                # 결과 출력
                current = -1
                for ln in ocr_lines:
                    if ln['column'] != current:
                        current = ln['column']
                        print(f"\n  ── 단 {current + 1} ──")
                    print(f"       [{ln.get('conf', 0):5.1f}%] {ln['text']}")

                with open(result_txt, 'w', encoding='utf-8') as f:
                    current = -1
                    for ln in ocr_lines:
                        if ln['column'] != current:
                            current = ln['column']
                            f.write(f"\n=== 단 {current + 1} ===\n")
                        f.write(ln['text'] + '\n')

                print(f"\n  📊 총 {len(ocr_lines)}줄 인식 (엔진: {backend})")
                print(f"✨ 2단계 완료! 결과가 '{result_txt}'에 저장되었습니다.")

            except pytesseract.TesseractNotFoundError:
                print("\n❌ [오류] Tesseract 프로그램이 설치되어 있지 않거나 경로가 잘못되었습니다.")
                print("   코드 상단의 'tesseract_cmd' 경로를 확인해주세요.")
            except ImportError as e:
                print(f"\n❌ 필요한 라이브러리가 없습니다: {e}")
                print("   easyocr → pip install easyocr")
                print("   claude  → pip install anthropic")
            except Exception as e:
                print("\n" + "!" * 60)
                print(f"❌ OCR 실패 (엔진: {backend})")
                print(f"   {e}")
                print("   → 이번 실행에서는 텍스트가 하나도 추출되지 않았습니다.")
                print("     다른 파일에 남아 있는 이전 결과와 혼동하지 마세요.")
                print("!" * 60)
    if RUN_FIGURE:
        print("\n🖼️ [2-2단계] 그림·표 영역을 인식하고 해설을 생성합니다...")

        target = FIGURE_TEST_IMAGE or OCR_TARGET_IMAGE
        if not os.path.exists(target):
            print(f"❌ 이미지를 찾을 수 없습니다: {target}")
        else:
            print(f"  📖 대상 이미지: {target}")
            fig_img = cv2.imread(target)
            if fig_img is None:
                raise SystemExit(f"❌ 이미지를 읽을 수 없습니다: {target}\n"
                                 "   경로나 파일 형식을 확인해주세요.")
            fig_gray = to_grayscale(fig_img)
            os.makedirs(FIGURE_DEBUG_DIR, exist_ok=True)

            # 2단계를 건너뛰고 그림만 돌릴 때도 모델이 유효한지 먼저 확인한다
            if FIGURE_BACKEND == 'gemini' and not RUN_STAGE2:
                gemini_preflight()

            # 이미 잘라낸 그림 파일 하나를 넣을 때는 검출을 건너뛰고 전체를 쓴다
            h, w = fig_gray.shape
            if FIGURE_WHOLE_IMAGE is True:
                regions = [(0, 0, w, h)]
                print("  ℹ️ FIGURE_WHOLE_IMAGE 설정에 따라 이미지 전체를 그림으로 처리합니다.")
            else:
                regions = detect_figure_regions(fig_gray)
                # 검출이 0개면 그냥 끝내지 않고 이미지 전체를 그림 하나로 본다.
                # 잘라낸 그림을 넣었을 때 설정을 바꾸지 않아도 되고,
                # 판서에서 검출이 실패해도 최소한 결과를 받아 볼 수 있다.
                if not regions and FIGURE_WHOLE_IMAGE != 'never':
                    regions = [(0, 0, w, h)]
                    print("  ℹ️ 그림 영역을 못 찾아, 이미지 전체를 그림 하나로 처리합니다.")
                    print("     (판서 전체를 넣었다면 검출 실패입니다 — "
                          "figure_debug/figure_regions.png 를 확인하세요)")

            # 공통 규칙: 겹친 영역은 안쪽(Depth가 깊은) 것부터 설명한다
            regions = sort_by_depth(regions)
            print(f"  🔍 그림 후보 {len(regions)}개 검출")

            # 검출 결과 진단 이미지
            vis = fig_img.copy()
            for i, (x1, y1, x2, y2) in enumerate(regions):
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), 3)
                cv2.putText(vis, f'F{i + 1}', (x1 + 8, max(28, y1 + 28)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 255), 3)
            cv2.imwrite(os.path.join(FIGURE_DEBUG_DIR, 'figure_regions.png'), vis)

            for i, (x1, y1, x2, y2) in enumerate(regions):
                crop = fig_img[y1:y2, x1:x2]
                crop_path = os.path.join(FIGURE_DEBUG_DIR, f'figure{i + 1}.png')
                cv2.imwrite(crop_path, crop)

                try:
                    result = describe_figure(crop)
                except Exception as e:
                    print(f"    ❌ 그림 {i + 1} 해설 실패: {e}")
                    continue

                if not result.get('is_figure', True):
                    print(f"    · 그림 {i + 1}: 그림이 아니라고 판단되어 건너뜁니다.")
                    continue

                block = {
                    'kind': 'figure',
                    'figure_kind': result.get('kind', 'diagram'),
                    'title': result.get('title', ''),
                    'structured': result.get('structured', ''),
                    'speech': result.get('speech', ''),
                    # 문장별 근거(observed / inferred). 검증용으로 함께 보관한다
                    'speech_items': result.get('speech_items', []),
                    # 유형별로만 나오는 항목 (그래프의 축, 표의 행·열 수 등)
                    'detail': {k: v for k, v in result.items()
                               if k in ('x_axis', 'y_axis', 'trend', 'layout',
                                        'rows', 'cols', 'has_caption')},
                    'bbox': [x1, y1, x2, y2],
                    # notes.md·figures.md 가 항목 폴더 안에 있으므로 그 폴더 기준
                    # 상대 경로로 적어야 마크다운 뷰어에서 그림이 보인다
                    'image': os.path.relpath(crop_path, OUT_DIR).replace('\\', '/'),
                    'column': 0, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'conf': 100.0,
                    'text': result.get('title', '') or '(그림)',
                }
                figure_blocks.append(block)

                kind_name = {'table': '표', 'graph': '그래프', 'formula': '수식',
                             'image': '그림', 'diagram': '도형'}.get(
                                 block['figure_kind'], block['figure_kind'])
                print(f"\n  ── 그림 {i + 1} [{kind_name}] {block['title']}")
                if block.get('detail'):
                    print(f"     {block['detail']}")
                print(f"     {block['structured'][:200]}")
                print(f"     🔊 {block['speech'][:120]}...")

                # 추론 문장이 섞였으면 몇 개인지 알려 준다.
                # 이 숫자가 곧 "원본과 대조해야 할 문장 수"다.
                items = block.get('speech_items', [])
                n_inf = sum(1 for s in items if s['source'] == 'inferred')
                if items:
                    print(f"     📎 근거: 관찰 {len(items) - n_inf}문장 / 추론 {n_inf}문장")
                if n_inf:
                    print(f"     ⚠️ 추론으로 덧붙인 문장 {n_inf}개 — 원본 그림과 대조하세요")
                    for s in items:
                        if s['source'] == 'inferred':
                            print(f"        · {s['text'][:90]}")

            if figure_blocks:
                with open(out('figures.md'), 'w', encoding='utf-8') as f:
                    f.write("# 그림·표 해설\n\n")
                    for i, b in enumerate(figure_blocks, 1):
                        f.write(f"## 그림 {i} — {b['title']} ({b['figure_kind']})\n\n")
                        f.write(f"![]({b['image']})\n\n")
                        f.write(b['structured'] + "\n\n")
                        if b.get('detail'):
                            labels = {'x_axis': '가로축', 'y_axis': '세로축',
                                      'trend': '추세', 'layout': '공간 배치',
                                      'rows': '행 수', 'cols': '열 수',
                                      'has_caption': '캡션 유무'}
                            for k, v in b['detail'].items():
                                if v not in (None, '', []):
                                    f.write(f"- **{labels.get(k, k)}**: {v}\n")
                            f.write("\n")
                        f.write("**낭독문**\n\n" + b['speech'] + "\n\n")

                        # 문장별 근거를 표로 남긴다. 추론 문장만 따로 모아
                        # 원본 그림과 대조할 목록을 만들어 둔다.
                        items = b.get('speech_items', [])
                        inferred = [s['text'] for s in items if s['source'] == 'inferred']
                        if items:
                            f.write(f"**문장별 근거** (관찰 {len(items) - len(inferred)}"
                                    f" / 추론 {len(inferred)})\n\n")
                            f.write("| 근거 | 문장 |\n|---|---|\n")
                            for s in items:
                                tag = '관찰' if s['source'] == 'observed' else '**추론**'
                                f.write(f"| {tag} | {s['text']} |\n")
                            f.write("\n")
                        if inferred:
                            f.write("> ⚠️ **추론으로 덧붙인 문장 (검증 필요)**\n>\n")
                            for t in inferred:
                                f.write(f"> - {t}\n")
                            f.write(">\n> 위 문장은 그림에 적혀 있지 않고 AI의 배경지식에서"
                                    " 온 것입니다. 원본과 대조해 사실 여부를 확인하세요.\n\n")
                total = sum(len(b.get('speech_items', [])) for b in figure_blocks)
                total_inf = sum(1 for b in figure_blocks
                                for s in b.get('speech_items', [])
                                if s['source'] == 'inferred')
                print(f"\n  📊 그림 {len(figure_blocks)}개 해설 완료")
                if total:
                    rate = total_inf / total * 100
                    print(f"  📎 낭독 문장 {total}개 중 추론 {total_inf}개 ({rate:.0f}%)"
                          f" — figures.md 의 '검증 필요' 목록을 확인하세요")
                print(f"✨ 2-2단계 완료! 결과가 '{out('figures.md')}'에 저장되었습니다.")
            else:
                print("  ℹ️ 해설할 그림이 없습니다.")
    if RUN_STAGE3:
        print("\n🧩 [3단계] 인식된 텍스트를 순서대로 정리합니다...")

        if not ocr_lines and not figure_blocks:
            print("❌ 2단계 OCR 결과가 없어 정리를 건너뜁니다.")
        else:
            lines = classify_lines([dict(ln) for ln in ocr_lines])
            # 단(왼→오른쪽) → 세로(위→아래) 순서
            lines.sort(key=lambda ln: (ln.get('column', 0), ln['y1'], ln['x1']))
            organized_blocks = merge_wrapped(lines)

            # 그림 해설을 노트에 합친다.
            # 주의: Gemini·Claude 백엔드는 좌표를 주지 않아 y1에 '읽은 순서'가 들어간다.
            # 그림 블록의 y1은 실제 픽셀값(수백~수천)이므로 그대로 함께 정렬하면
            # 그림이 엉뚱한 자리로 밀려난다. 좌표가 있는 경우에만 위치 기준으로 끼워 넣고,
            # 없으면 본문 뒤에 모아 붙인다.
            if figure_blocks:
                has_real_coords = any(ln.get('x2', 0) > 0 for ln in lines)
                figs = [dict(b) for b in figure_blocks]

                if has_real_coords:
                    organized_blocks.extend(figs)
                    organized_blocks.sort(key=lambda b: (b.get('column', 0),
                                                         b.get('y1', 0), b.get('x1', 0)))
                    print(f"  🖼️ 그림 해설 {len(figs)}개를 위치에 맞춰 배치했습니다.")
                else:
                    max_col = max((b.get('column', 0) for b in organized_blocks),
                                  default=-1)
                    for b in figs:
                        b['column'] = max_col + 1      # 본문 뒤로
                    organized_blocks.extend(figs)
                    print(f"  🖼️ 그림 해설 {len(figs)}개를 본문 뒤에 배치했습니다. "
                          "(좌표 없는 백엔드)")

            n_col = len({ln.get('column', 0) for ln in organized_blocks})
            print(f"  📄 {len(organized_blocks)}개 블록, 단 {n_col}개로 정리했습니다.")

            with open(out('notes.md'), 'w', encoding='utf-8') as f:
                f.write("# 판서 정리 노트\n\n")
                current = -1
                for b in organized_blocks:
                    if b.get('column', 0) != current:
                        current = b.get('column', 0)
                        f.write(f"\n<!-- 단 {current + 1} -->\n\n")
                    if b['kind'] == 'figure':
                        f.write(f"### [그림] {b.get('title', '')}\n\n")
                        if b.get('image'):
                            f.write(f"![]({b['image']})\n\n")
                        f.write(b.get('structured', '') + "\n\n")
                    elif b['kind'] == 'heading':
                        f.write(f"## {BULLET_RE.sub('', b['text'])}\n\n")
                    elif b['kind'] == 'bullet':
                        f.write(f"- {BULLET_RE.sub('', b['text'])}\n")
                    elif b['kind'] == 'formula':
                        f.write(f"\n```\n{b['text']}\n```\n\n")
                    else:
                        f.write(f"{b['text']}\n\n")

            with open(out('notes.json'), 'w', encoding='utf-8') as f:
                json.dump([{'column': b.get('column', 0), 'kind': b['kind'],
                            'text': b['text'],
                            **({'title': b.get('title', ''),
                                'structured': b.get('structured', ''),
                                'speech': b.get('speech', ''),
                                'speech_items': b.get('speech_items', []),
                                'image': b.get('image', '')}
                               if b['kind'] == 'figure' else {})}
                           for b in organized_blocks], f, ensure_ascii=False, indent=2)

            print(f"✅ 3단계 완료! 정리된 노트가 '{out('notes.md')}'에 저장되었습니다.")
    if RUN_STAGE4:
        print("\n🎙️ [4단계] 설명체로 변환 후 음성 파일을 만듭니다...")

        if not organized_blocks:
            print("❌ 3단계 정리 결과가 없어 음성 변환을 건너뜁니다.")
        else:
            if USE_LLM:
                try:
                    print(f"  ✍️  {LLM_PROVIDER}로 오탈자 보정 및 설명체 변환을 시작합니다...")
                    script = narrate_with_llm(organized_blocks)
                except Exception as e:
                    print(f"  ⚠️ LLM 변환 실패({e}) — 규칙 기반으로 대체합니다.")
                    script = narrate_rule_based(organized_blocks)
            else:
                script = narrate_rule_based(organized_blocks)

            script = clean_for_tts(script)

            with open(out('narration_script.txt'), 'w', encoding='utf-8') as f:
                f.write(script)
            print(f"  📝 대본 저장: {out('narration_script.txt')} ({len(script)}자)")
            print("\n──────── [나레이션 대본 미리보기] ────────")
            print(script[:300] + ('...' if len(script) > 300 else ''))
            print("──────────────────────────────────────────\n")

            if not script:
                print("❌ 변환할 텍스트가 없습니다.")
            else:
                try:
                    print(f"  🔊 음성 합성 중... (엔진: {TTS_ENGINE}, 음성: {TTS_VOICE})")
                    synthesize(script, FINAL_MP3)
                    print(f"\n✅ 4단계 완료! 음성 파일이 저장되었습니다: {FINAL_MP3}")
                except ImportError:
                    print(f"\n❌ TTS 라이브러리가 없습니다. 설치해주세요: pip install edge-tts")
                except Exception as e:
                    print(f"\n❌ 음성 합성 실패: {e}")
