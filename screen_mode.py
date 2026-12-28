"""
화면 교체형 영상(애니메이션·슬라이드 녹화)용 1단계: 장면 타임라인 만들기.

판서형 강의(board_pipeline.py 의 SceneTracker)는 '강사에게 가려진 칠판에 글씨가
쌓인다'는 전제로 만들어졌다. 사람이 없고 화면 전체가 서서히 바뀌는 영상은 이 전제가
맞지 않아서, 장면을 거의 못 잡고 장면 이미지에 서로 다른 화면이 섞였다

이 모듈의 방식 (자세한 규칙은 build_screen_timeline 설명)
  1. SAMPLE_SEC 마다 화면을 축소해 보고, 배경색과 다른 부분을 '내용'으로 본다.
  2. 화면이 크게 바뀌기 직전(내용이 사라지기 직전, 또는 쉬었다가 새 내용이 다시
     나타나기 직전)을 한 장면으로 찍는다. 그때가 그 화면이 가장 꽉 찬 순간이다.
  3. 직전 장면에 비해 대부분이 새 내용이면 '새 화면', 일부만 새로우면 '추가된 내용'이고
     새로 나타난 영역을 focus_bbox(주황 상자)로 남긴다.
  4. 장면 이미지는 그 시각의 실제 영상 화면이다. 가리는 사람이 없으므로 캔버스를
     만들 필요가 없고, 뒤 장면 내용이 앞 장면 이미지에 섞이지도 않는다.

결과는 board_pipeline.py 의 timeline.json 과 같은 형식이어서 2단계 이후는 그대로 쓴다.
(획별 시각 지도 times_map 은 없으므로 강조 표시·판서 줄 시각 기능은 건너뛴다)
"""
import json
import os

import cv2
import numpy as np

SAMPLE_SEC = 0.5          # 이 간격으로 화면을 본다
SMALL_WIDTH = 320         # 축소 화면 너비 (판단용)
CONTENT_DIFF = 40         # 배경색과 이만큼(0~255, 색 채널 최대) 다르면 '내용'
REMOVE_RATIO = 0.2        # 직전 화면 내용의 이 비율 이상이 사라지면 그 직전을 한 장면으로 찍는다
SWITCH_LOST_RATIO = 0.5   # 이 비율 이상이 한꺼번에 사라지면 '화면 전환'으로 기록한다
SWITCH_HOLD_SEC = 1.0     # 화면 전환 뒤 이 시간 동안은 또 세지 않는다 (서서히 사라지는 전환)
ADD_GAP_SEC = 4.0         # 내용이 나타난 시각이 이만큼 벌어지면 다른 장면으로 나눈다
                          # (2초로 하면 1분 영상이 15장면으로 잘게 나뉘어 해설이 너무 자주 끼어들었다)
MIN_SCENE_AREA = 0.002    # 직전 장면보다 새 내용이 화면의 이 비율도 안 되면 장면으로 치지 않는다
MERGE_SEC = 1.0           # 직전 장면과 이 시간 안에 연달아 찍히면 하나로 합친다
NEW_SCREEN_RATIO = 0.9    # 화면 내용의 이 비율 이상이 새것이면 '새 화면'(전체 해설), 아니면
                          # '추가된 내용'(새 부분만 주황 상자로 해설). 0.6 으로 했더니 화면이
                          # 바뀌어도 남아 있는 제목·문제를 장면마다 다시 읽었다
PERSON_RATIO_BOARD = 0.3  # 표본 화면의 이 비율 이상에 사람이 있으면 판서형으로 본다


def fmt_time(sec):
    m, s = divmod(int(round(sec)), 60)
    return f"{m:02d}:{s:02d}"


def detect_video_type(video_path, yolo_weights='yolov8n.pt', samples=20, conf=0.4):
    """
    'board'(판서형: 강사가 화면에 있음) 또는 'screen'(화면 교체형: 사람이 거의 없음).
    영상 전체에서 고르게 samples 장을 뽑아 사람 인식을 돌린다.
    반환: (종류, 사람이 보인 표본 비율)
    """
    from ultralytics import YOLO
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    model = YOLO(yolo_weights)
    seen = total = 0
    for i in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * n / samples))
        ok, frame = cap.read()
        if not ok:
            continue
        total += 1
        r = model.predict(frame, classes=0, conf=conf, verbose=False)[0]
        seen += int(r.boxes is not None and len(r.boxes) > 0)
    cap.release()
    ratio = seen / total if total else 0.0
    return ('board' if ratio >= PERSON_RATIO_BOARD else 'screen'), ratio


def _content_mask(small):
    """배경(가장 흔한 색 = 채널별 중앙값)과 다른 픽셀"""
    bg = np.median(small.reshape(-1, 3), axis=0)
    diff = np.abs(small.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    m = (diff >= CONTENT_DIFF).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


def _bbox(mask, scale, Wf, Hf, pad):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [max(0, int(xs.min() * scale) - pad), max(0, int(ys.min() * scale) - pad),
            min(Wf, int((xs.max() + 1) * scale) + pad), min(Hf, int((ys.max() + 1) * scale) + pad)]


def build_screen_timeline(video_path, scene_dir, out_dir, timeline_path):
    """
    화면 교체형 영상의 장면 타임라인을 만들어 timeline_path 에 저장하고 사건 목록을 돌려준다.

    장면은 '화면이 크게 바뀌기 직전'에 찍는다 (친구 설계의 아이디어).
      - 내용의 REMOVE_RATIO 이상이 사라지면 → 사라지기 직전 화면이 한 장면
        (애니메이션은 한 화면 안에서도 요소가 나타났다 사라진다. 묶음이 끝난 뒤에
         찍으면 이미 사라진 요소가 빠졌다 — 실제로 '부분적분' 공식이 빠졌다)
      - 새 내용이 ADD_GAP_SEC 넘게 쉬었다가 다시 나타나면 → 다시 나타나기 직전 화면이 한 장면
      - 직전 장면에 비해 새 내용이 MIN_SCENE_AREA 도 안 되면 장면으로 치지 않는다
        (잠깐 깜빡이거나 같은 내용이 다시 나타나면 같은 장면이 두 번 잡혔었다)
    """
    os.makedirs(scene_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    Wf, Hf = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = Wf / SMALL_WIDTH
    size = (SMALL_WIDTH, max(1, int(round(Hf / scale))))
    k3 = np.ones((3, 3), np.uint8)
    grow = lambda m: cv2.dilate(m.astype(np.uint8), k3).astype(bool)
    min_px = MIN_SCENE_AREA * size[0] * size[1]

    events = []
    st = {'scene_no': 0, 'board': 1, 'captured': None, 'first': None}

    def flush(tc, mc):
        """tc 시각(화면 mc)을 장면으로 남긴다. 직전 장면보다 새 내용이 적으면 넘어간다."""
        # 직전 장면과 MERGE_SEC 안에 연달아 찍히면 (제목이 움직이는 애니메이션, 서서히
        # 사라지는 도중 등) 하나만 남긴다. 내용이 더 많은(더 꽉 찬) 쪽을 남긴다
        last = next((e for e in reversed(events) if e['type'] == 'scene'), None)
        if last is not None and tc - last['time_s'] <= MERGE_SEC:
            if np.count_nonzero(mc) <= st['last_count']:
                return                                  # 직전 장면이 더 꽉 찼다
            events.remove(last)
            st['scene_no'] -= 1
            st['captured'] = st['captured_before']
            st['first'] = np.minimum(st['first'], st['first_before'])
        captured = st['captured'] if st['captured'] is not None else np.zeros_like(mc)
        new = mc & ~grow(captured)
        if np.count_nonzero(new) < min_px:
            st['captured'] = mc
            return
        cap.set(cv2.CAP_PROP_POS_MSEC, tc * 1000)
        ok, frame = cap.read()
        if not ok:
            return
        st['scene_no'] += 1
        n = st['scene_no']
        if n == 1:
            reason = '처음부터 있던 내용'
        elif np.count_nonzero(new) >= NEW_SCREEN_RATIO * np.count_nonzero(mc):
            reason = '새 화면'
        else:
            reason = '추가된 내용'
        box = _bbox(mc, scale, Wf, Hf, 20) or [0, 0, Wf, Hf]
        x1, y1, x2, y2 = box
        focus = _bbox(new, scale, Wf, Hf, 12) if reason == '추가된 내용' else None
        stem = f"scene_{n:03d}"
        crop_path = os.path.join(scene_dir, stem + '.png')
        view_path = os.path.join(scene_dir, stem + '_view.png')
        cv2.imencode('.png', frame[y1:y2, x1:x2])[1].tofile(crop_path)
        view = frame.copy()
        if focus:
            cv2.rectangle(view, (focus[0], focus[1]), (focus[2], focus[3]), (0, 140, 255), 3)
        cv2.imencode('.png', view)[1].tofile(view_path)
        firsts = st['first'][new]
        firsts = firsts[np.isfinite(firsts)]
        start = float(firsts.min()) if len(firsts) else tc
        area = float(np.count_nonzero(new)) / new.size
        events.append({
            'type': 'scene', 'index': n, 'board': st['board'],
            'time_s': round(float(tc), 2), 'time': fmt_time(tc),
            'start_s': round(start, 2), 'reason': reason, 'new_area': round(area, 5),
            'bbox': box, 'focus_bbox': focus,
            'image': os.path.relpath(crop_path, out_dir).replace('\\', '/'),
            'view_image': os.path.relpath(view_path, out_dir).replace('\\', '/'),
            'times_map': None,
        })
        print(f"  📌 장면 {n} [{fmt_time(start)}~{fmt_time(tc)}] 화면 {st['board']}: "
              f"새 내용 {area * 100:.2f}% ({reason})")
        st['captured_before'], st['first_before'] = st['captured'], st['first'].copy()
        st['last_count'] = np.count_nonzero(mc)
        st['captured'] = mc
        st['first'][:] = np.inf

    prev_m = prev_t = last_add = None
    switch_until = -1.0
    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        m = _content_mask(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        if prev_m is None:
            st['first'] = np.full(m.shape, np.inf, np.float32)
            prev_m, prev_t = m, t
        fresh = m & np.isinf(st['first'])
        st['first'][fresh] = t
        gone = prev_m & ~grow(m)
        n_prev = max(1, np.count_nonzero(prev_m))
        added = m & ~grow(prev_m)
        if np.count_nonzero(gone) >= min_px and np.count_nonzero(gone) / n_prev >= REMOVE_RATIO:
            flush(prev_t, prev_m)                       # 사라지기 직전 화면
            if np.count_nonzero(gone) / n_prev >= SWITCH_LOST_RATIO and t > switch_until:
                events.append({'type': 'switch', 'board': st['board'],
                               'frame': int(prev_t * fps), 'time_s': round(float(prev_t), 2),
                               'time': fmt_time(prev_t)})
                st['board'] += 1
                switch_until = t + SWITCH_HOLD_SEC      # 서서히 사라지는 동안 또 세지 않는다
        elif np.count_nonzero(added) >= min_px and last_add is not None \
                and t - last_add > ADD_GAP_SEC:
            flush(prev_t, prev_m)                       # 새 내용이 다시 나타나기 직전 화면
        if np.count_nonzero(added) >= min_px:
            last_add = t
        prev_m, prev_t = m, t
        t += SAMPLE_SEC
    if prev_m is not None:
        flush(prev_t, prev_m)
    cap.release()

    events.sort(key=lambda e: (e['time_s'], e['type'] != 'switch'))
    data = {'video': str(video_path), 'fps': fps, 'frames': n_frames,
            'duration_s': round(duration, 2), 'mode': 'screen',
            'params': {'SAMPLE_SEC': SAMPLE_SEC, 'CONTENT_DIFF': CONTENT_DIFF,
                       'REMOVE_RATIO': REMOVE_RATIO, 'SWITCH_LOST_RATIO': SWITCH_LOST_RATIO,
                       'ADD_GAP_SEC': ADD_GAP_SEC, 'MIN_SCENE_AREA': MIN_SCENE_AREA},
            'events': events}
    with open(timeline_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return events
