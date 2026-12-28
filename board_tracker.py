"""
1단계: 영상에서 판서를 추출하고 장면 타임라인을 만든다 (판서형 강의).
사람(강사)을 가린 채 칠판을 누적하고, 획마다 처음 나타난 시각을 기록해 장면을 나눈다.
사람이 없는 화면 교체형 영상은 screen_mode.py 가 처리한다.

이 모듈은 board_pipeline.py 가 설정을 ctx 에 넘긴 뒤에 불러온다.
"""
# ==========================================
# 1단계: 영상에서 최종 판서 이미지 만들기
# ==========================================
# [누적 캔버스 방식]
# 프레임을 파일로 저장해뒀다가 나중에 합치지 않는다. 캔버스 한 장을 메모리에 들고
# 매 프레임 '사람에 가려지지 않은 픽셀만' 덮어쓴다. 영상이 끝나면 캔버스가 곧
# 최종 판서다. 중간 저장이 없어 디스크를 쓰지 않고, 30프레임 간격이 아니라
# 모든 프레임을 복구 재료로 쓰므로 복구율도 훨씬 높다.

from ctx import (ADD_GAP_SEC, ADD_MAX_SPAN_SEC, BUILD_TIMELINE, DEBUG_DIR, DETECT_CONF,
                 DETECT_ERASE, EMPHASIS_MIN_CHANGE, ERASE_CONFIRM_CHECKS, ERASE_COOLDOWN_SEC,
                 ERASE_DROP_RATIO, ERASE_MIN_STROKE_INK, FINAL_FRAME_REVEAL, HISTORY_DIR,
                 HISTORY_INTERVAL, INK_BLOCK_SIZE, INK_CHECK_INTERVAL, INK_C_VALUE,
                 MASK_HOLD_FRAMES, MASK_MODE, MASK_PADDING, MIN_INK_FOR_ERASE, OUT_DIR,
                 PROGRESS_INTERVAL, RESTORED_IMAGE, REVEAL_TOL_SEC, RUN_STAGE1,
                 SAVE_BOARD_HISTORY, SAVE_CLEAN_IMAGES, SAVE_DEBUG_FRAMES, SCENE_DIR,
                 SCENE_DONE_PERCENTILE, SCENE_MIN_NEW_AREA, SEG_HOLD_FRAMES, SEG_MASK_PADDING,
                 SHOW_PREVIEW, STABLE_DIFF, STABLE_FRAMES, STOP_ON_ERASE, SWITCH_LOST_RATIO,
                 TIMELINE_PATH, UNSHARP_AMOUNT, UNSHARP_SIGMA, VIDEO_FRAME_STRIDE, VIDEO_MODE,
                 VIDEO_PATH, YOLO, clean_board, cv2, deque, fmt_time, json, np, os, out,
                 screen_mode)  # noqa: F401


# [누적 캔버스 방식]
# 프레임을 파일로 저장해뒀다가 나중에 합치지 않는다. 캔버스 한 장을 메모리에 들고
# 매 프레임 '사람에 가려지지 않은 픽셀만' 덮어쓴다. 영상이 끝나면 캔버스가 곧
# 최종 판서다. 중간 저장이 없어 디스크를 쓰지 않고, 30프레임 간격이 아니라
# 모든 프레임을 복구 재료로 쓰므로 복구율도 훨씬 높다.
def unsharp_mask(image, sigma=UNSHARP_SIGMA, amount=UNSHARP_AMOUNT):
    """
    언샤프 마스크 = 원본 + (원본 - 블러) × amount

    기존의 [[-1,-1,-1],[-1,9,-1],[-1,-1,-1]] 커널보다 부드럽게 선명해진다.
    그 커널은 강도 조절이 불가능하고 노이즈와 JPEG 블록까지 같이 증폭시킨다.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)
def build_person_mask(boxes, height, width):
    """YOLO 박스 → 사람이 가린 영역 마스크 (True = 가려짐)"""
    occluded = np.zeros((height, width), dtype=bool)
    if boxes is None or len(boxes) == 0:
        return occluded

    # 여유 폭은 854px 너비 기준이다. 해상도가 크면 사람도 크게 찍히므로 비례해서 늘린다
    # (1080p 에서 30px 그대로 쓰면 상자 밖으로 나온 팔·옷이 판서로 남았다)
    pad = int(round(MASK_PADDING * max(1.0, width / 854)))
    for box in boxes:
        xmin, ymin, xmax, ymax = box.xyxy[0].tolist()
        x1 = max(0, int(xmin) - pad)
        x2 = min(width, int(xmax) + pad)
        if MASK_MODE == 'column':
            occluded[:, x1:x2] = True
        else:
            y1 = max(0, int(ymin) - pad)
            y2 = min(height, int(ymax) + pad)
            occluded[y1:y2, x1:x2] = True
    return occluded
def build_seg_mask(result, height, width):
    """
    YOLO 분할 결과 → 사람 몸 윤곽 마스크 (True = 가려짐), 여유 폭만큼 넓힌다.

    상자·세로 띠로 가리면, 강사가 판서하며 팔을 뻗을 때 상자가 팔 끝까지 넓어져
    몸 옆의 보이는 판서까지 오래 가려졌다.
    윤곽이 빗나간 가장자리는 여유 폭과 '안정된 픽셀만 받기'가 막는다.
    """
    occluded = np.zeros((height, width), dtype=np.uint8)
    masks = getattr(result, 'masks', None)
    if masks is None or masks.xy is None:
        return occluded.astype(bool)
    for poly in masks.xy:
        if len(poly) >= 3:
            cv2.fillPoly(occluded, [np.round(poly).astype(np.int32)], 1)
    pad = int(round(SEG_MASK_PADDING * max(1.0, width / 854)))
    occluded = cv2.dilate(occluded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2))
    return occluded.astype(bool)
def _ink_binary_small(image):
    """
    가로 640px로 줄인 뒤 잉크(획) 마스크를 만든다. 255 = 획.

    조명을 평탄화한 뒤 이진화해서 어두운 획만 남긴다. 해상도를 줄이는 이유는
    속도 때문이고, 잉크 비율이나 대략적인 위치만 필요하므로 충분하다.
    """
    h, w = image.shape[:2]
    if w > 640:
        image = cv2.resize(image, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    bg = cv2.GaussianBlur(gray, (31, 31), 0)
    bg = np.where(bg == 0, 1, bg).astype(np.float32)
    flat = np.clip(gray.astype(np.float32) / bg * 255.0, 0, 255).astype(np.uint8)

    block = INK_BLOCK_SIZE if INK_BLOCK_SIZE % 2 == 1 else INK_BLOCK_SIZE + 1
    return cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block, INK_C_VALUE)
def measure_ink(image):
    """화면에 적힌 글씨(잉크)가 전체 픽셀의 몇 %인지 잰다."""
    ink = _ink_binary_small(image)
    return np.count_nonzero(ink) / ink.size
def board_snapshot(canvas, filled):
    """
    지금 시점의 판서 이미지. 아직 한 번도 드러나지 않은 자리(사람이 계속
    서 있던 곳)는 흰색으로 덮는다. 그 자리엔 첫 프레임의 사람이 남아 있어서다.
    """
    snap = canvas.copy()
    snap[~filled] = 255
    return unsharp_mask(snap)
def clean_strokes(mask, min_area):
    """
    잉크 마스크에서 '글씨·그림의 획'이 아닌 것을 지운다.
      - 잡음: min_area 보다 작은 점
      - 칠판 틀: 화면을 길게 가로지르는 직선 (가로·세로 40% 이상이거나,
        폭이 화면의 8% 이상이면서 가로세로비가 20을 넘는 가는 선)
    밑줄처럼 짧은 선은 남는다.
    """
    H, W = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # 덩어리마다 반복하면 잡음 점이 수천 개일 때 매우 느려서, 한 번에 판정한다
    w, h, area = (stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT],
                  stats[:, cv2.CC_STAT_AREA])
    long_side = np.maximum(w, h)
    short_side = np.maximum(1, np.minimum(w, h))
    keep = ((area >= min_area)
            & (w < 0.4 * W) & (h < 0.4 * H)
            & ~((long_side >= 0.08 * max(W, H)) & (long_side / short_side >= 20)))
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)
def mask_box(mask):
    """마스크의 경계 상자 [x1,y1,x2,y2]. 비어 있으면 None"""
    pts = cv2.findNonZero(mask)
    if pts is None:
        return None
    x, y, bw, bh = cv2.boundingRect(pts)
    return [int(x), int(y), int(x + bw), int(y + bh)]
class SceneTracker:
    """
    판서를 '언제 완성된 블록인가'로 나눠 장면 목록을 만든다.

    [왜 이렇게 하는가]
    강사는 쉬지 않고 이어서 쓰고, 사람 영역은 세로 띠째 가려지므로 판서는
    강사가 오가는 대로 조금씩 드러난다. 그래서 '잠잠해진 순간'이나 '다른 곳에
    새 획이 생긴 순간'을 실시간으로 잡으면 장면이 쪼개지거나 합쳐진다.
    영상은 이미 다 찍혀 있으므로, 끝까지 본 뒤에 거꾸로 정리한다.

      1) 측정할 때마다 획이 '처음 나타난 시각'을 기록한다.
         - 두 번 연속 측정에서 보인 것만 인정한다 (깜빡이는 잡음 제외)
         - 가는 획의 가장자리 픽셀은 보였다 안 보였다 하므로, 반경 2px 안에
           획이 나타나면 그 자리도 나타난 것으로 본다
      2) 한 판(지우기 전까지)에서 '세 번 연속 측정에 남아 있던 획'이 가장
         많았던 때를 그 판의 완성본으로 삼는다. 일시적인 잔상은 여기서 빠진다.
      3) 완성본을 블록(단)으로 나누고, 블록 획의 SCENE_DONE_PERCENTILE %가
         나타난 시각을 그 블록의 '완성 시각'으로 보고 그때 해설을 넣는다.

    잉크량은 measure_ink 가 아니라 '획만 남긴 마스크'로 잰다. measure_ink 는
    칠판 결·조명 얼룩까지 세어 바닥값이 높아서(이 영상에서 약 7.6%), 판서
    전체를 지워도 60% 아래로 떨어지지 않아 지우기를 놓친다.
    """

    def __init__(self, fps, scene_dir):
        self.fps = fps
        self.scene_dir = scene_dir
        self.events = []
        self.scene_no = 0
        self.board_images = []          # 판마다 가장 꽉 찬 순간의 전체 판서 이미지 경로
        self.board_no = 1
        self.board_start_t = 0.0
        self.board_base = None          # 이번 판이 시작될 때 이미 있던 획
        self.first_seen = None          # 획(픽셀)별 처음 나타난 시각
        self.recent = deque(maxlen=3)   # 최근 측정 3번의 (마스크, 판서 이미지)
        self.prev_dil = None
        self.prev_t = 0.0
        self.board_max = 0.0            # 이번 판의 최대 획 잉크 (지우기 판정용)
        self.best_count = 0             # 이번 판에서 '3번 연속 남은 획'의 최대 개수
        self.best_snap = None
        self.best_small = None
        self.low_count = 0              # 잉크가 떨어진 상태가 연속된 측정 횟수
        self.switch_count = 0           # 화면이 바뀐 상태가 연속된 측정 횟수
        self.cooldown_kind = 'erase'
        self.prev_best_dil = None       # 바로 앞 판의 완성본 (판이 바뀐 직후 비교용)
        self.erase_cooldown_until = -1.0

    @staticmethod
    def _clean(small):
        """
        판서 획만 남긴다. clean_strokes(잡음·칠판 틀) 뒤에 두 가지를 더 지운다.
          - 획보다 두꺼운 덩어리: 사람 검출을 놓친 프레임에 남는 잔상.
            이 해상도에서 펜 획은 반 두께 1.4px 이하라 3px로 넉넉히 가른다
          - 주변에 아무것도 없는 작은 점 무리: 블록 사이를 잇는 다리가 된다
        """
        m = clean_strokes(small, min_area=4)
        n, lab, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        thick = np.zeros(n, np.float32)
        np.maximum.at(thick, lab.ravel(), dist.ravel())
        keep = thick <= 3.0
        keep[0] = False
        m = np.where(keep[lab], 255, 0).astype(np.uint8)

        grp = cv2.dilate(m, np.ones((9, 9), np.uint8))
        n, lab, _, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
        cnt = np.bincount(lab[m > 0], minlength=n)
        keep = cnt >= 40
        keep[0] = False
        return np.where(keep[lab] & (m > 0), 255, 0).astype(np.uint8)

    def update(self, frame, ink, canvas, filled, visible=None):
        t = frame / self.fps
        snap = board_snapshot(canvas, filled)
        small = self._clean(_ink_binary_small(snap))
        stroke_ink = np.count_nonzero(small) / small.size
        if os.environ.get('BOARD_DUMP_INK'):        # 장면 판정 튜닝용 기록
            self.__dict__.setdefault('_dump', []).append((frame, ink, small))

        dil = cv2.dilate(small, np.ones((5, 5), np.uint8))
        if self.first_seen is None:
            self.first_seen = np.full(small.shape, np.inf, dtype=np.float32)
            self.first_visible = np.full(small.shape, np.inf, dtype=np.float32)
            # 영상 시작 때 보이는 판서도 해설 대상이다 (첫 판은 '이미 본 것'이 없다)
            self.board_base = np.zeros_like(small)
        else:
            fresh = (self.prev_dil > 0) & (dil > 0) & np.isinf(self.first_seen)
            self.first_seen[fresh] = self.prev_t
        # 자리마다 '이번 판에서 처음 보인 시각'. 획이 나타난 시각과 비교해서
        # 원래 있던 내용(가려졌다 드러남)인지, 나중에 쓴 내용인지 가른다
        if visible is not None:
            vis = cv2.resize(visible.astype(np.uint8), (small.shape[1], small.shape[0]),
                             interpolation=cv2.INTER_NEAREST) > 0
            self.first_visible[vis & np.isinf(self.first_visible)] = t

        self.recent.append((small, snap))
        if len(self.recent) == 3:
            stable = np.logical_and.reduce([r[0] > 0 for r in self.recent])
            count = int(stable.sum())
            if count > self.best_count:
                self.best_count = count
                self.best_small = (stable * 255).astype(np.uint8)
                self.best_snap = snap
        # --- 판이 바뀐 직후에는 다시 세지 않는다 ---
        # 지우기는 몇 초에 걸쳐 진행되므로 그동안 남은 판서를 '이미 본 것'으로
        # 계속 갱신한다. 단, 판이 바뀌기 전에도 있던 획만이다. 그러지 않으면
        # 슬라이드가 넘어가며 새로 나타난 내용까지 '이미 본 것'이 되어 해설되지 않는다
        if t < self.erase_cooldown_until:
            if self.prev_best_dil is not None:
                self.board_base = cv2.bitwise_and(small, self.prev_best_dil)
            self.board_max = stroke_ink
            self.low_count = self.switch_count = 0
            self.prev_dil, self.prev_t = dil, t
            return

        self.board_max = max(self.board_max, stroke_ink)

        # --- 지우기: 판서가 충분히 있었고(ERASE_MIN_STROKE_INK), 잉크가 떨어진
        #     상태가 ERASE_CONFIRM_CHECKS 번 연속이면 지운 것으로 본다 ---
        dropped = (self.board_max > ERASE_MIN_STROKE_INK
                   and stroke_ink < self.board_max * ERASE_DROP_RATIO)
        self.low_count = self.low_count + 1 if dropped else 0

        # --- 화면 전환: 잉크 양은 그대로인데 이번 판의 획이 절반 이상 사라졌다 ---
        # 전자칠판·슬라이드 강의에서 화면이 넘어가는 경우. 지우기와 달리 새 내용이
        # 한꺼번에 들어오므로 잉크 양만 봐서는 알 수 없다.
        switched = False
        if (not dropped and self.best_small is not None
                and np.count_nonzero(self.best_small) >= ERASE_MIN_STROKE_INK * small.size):
            ref = self.best_small > 0
            lost = np.count_nonzero(ref & (dil == 0)) / np.count_nonzero(ref)
            switched = lost >= SWITCH_LOST_RATIO
        self.switch_count = self.switch_count + 1 if switched else 0

        if self.low_count >= ERASE_CONFIRM_CHECKS:
            self._end_board(frame, t, 'erase', small, stroke_ink)
        elif self.switch_count >= ERASE_CONFIRM_CHECKS:
            self._end_board(frame, t, 'switch', small, stroke_ink)

        self.prev_dil, self.prev_t = dil, t

    def _end_board(self, frame, t, kind, small, stroke_ink):
        """한 판을 정리하고 새 판을 시작한다 (kind: 'erase' 지우기 | 'switch' 화면 전환)"""
        prev_best = self.best_small
        self._finalize_board(t)
        self.events.append({
            'type': kind, 'board': self.board_no,
            'frame': int(frame), 'time_s': round(t, 2), 'time': fmt_time(t),
            'ink_before': round(self.board_max, 5), 'ink_after': round(stroke_ink, 5),
        })
        if kind == 'erase':
            print(f"  🧽 [{fmt_time(t)}] 칠판 {self.board_no}판 지우기 "
                  f"(획 잉크 {self.board_max * 100:.2f}% → {stroke_ink * 100:.2f}%)")
        else:
            print(f"  🔀 [{fmt_time(t)}] {self.board_no}판 → 화면 전환")
        # 판이 바뀐 뒤에도 남아 있는, 바뀌기 전부터 있던 획만 '이미 본 것'으로 둔다
        # (지우고 남은 판서, 슬라이드의 제목 띠 등). 새로 나타난 내용은 새 판의 해설 대상
        self.prev_best_dil = cv2.dilate(prev_best, np.ones((5, 5), np.uint8)) \
            if prev_best is not None else np.zeros_like(small)
        self.board_base = cv2.bitwise_and(small, self.prev_best_dil)
        self.board_no += 1
        self.board_start_t = t
        self.first_seen[:] = np.inf
        self.first_visible[:] = np.inf
        self.board_max = stroke_ink
        self.best_count, self.best_small, self.best_snap = 0, None, None
        self.recent.clear()
        self.low_count = self.switch_count = 0
        self.cooldown_kind = kind
        self.erase_cooldown_until = t + ERASE_COOLDOWN_SEC

    def finish(self, frame, ink, canvas, filled):
        """영상 끝: 마지막 판을 정리한다"""
        if self.first_seen is None:
            return
        # 마지막 화면도 판단에 넣는다. '가장 꽉 찬 순간'은 3번(약 3초) 연속 남아 있는 획만
        # 세어 고르므로, 영상 끝 몇 초 안에 쓰거나 드러난 판서가 빠졌다.
        # 지우는 도중에 끝난 경우를 막으려고, 기존 최대 판서의 90% 이상이 남아 있을 때만 쓴다
        t = frame / self.fps
        snap = board_snapshot(canvas, filled)
        small = self._clean(_ink_binary_small(snap))
        keep = True
        if self.best_small is not None and np.count_nonzero(self.best_small):
            ref = self.best_small > 0
            kept = np.count_nonzero(ref & (cv2.dilate(small, np.ones((5, 5), np.uint8)) > 0))
            keep = kept / np.count_nonzero(ref) >= 0.9
        if keep:
            fresh = (small > 0) & np.isinf(self.first_seen)
            self.first_seen[fresh] = t          # 끝에 처음 잡힌 획은 끝 시각으로
            self.best_small, self.best_snap = small, snap
        self._finalize_board(t)

    def _finalize_board(self, end_t):
        if self.best_small is None:          # 측정이 3번도 안 된 짧은 판
            if not self.recent:
                return
            self.best_small, self.best_snap = self.recent[-1]
        snap, small = self.best_snap, self.best_small
        H, W = small.shape
        scale = snap.shape[1] / W
        base = cv2.dilate(self.board_base, np.ones((5, 5), np.uint8))
        new = cv2.bitwise_and(small, cv2.bitwise_not(base))

        # --- 이번 판의 새 획을 '원래 있던 내용'과 '나중에 추가된 내용'으로 가른다 ---
        # 획 덩어리마다 '그 자리가 이번 판에서 처음 보인 시각'과 '획이 처음 나타난
        # 시각'을 비교한다.
        #   거의 같다 → 보이자마자 이미 있었다 = 원래 있던 내용
        #              (슬라이드가 넘어오며 나타남, 강사에게 가려졌다 드러남)
        #   차이가 크다 → 그 자리는 전부터 보였는데 획이 나중에 생겼다 = 추가된 내용
        #              (손글씨, 그림, 차례로 나타나는 글)
        # 원래 있던 내용은 한 장면(슬라이드 한 장)으로, 추가된 내용은 나타난 시각별로
        # 묶어 따로 해설한다. 칠판 강의에서는 대부분 '추가된 내용'이 되어 쓴 순서대로 나뉜다.
        fs, fv = self.first_seen, self.first_visible
        mask = new > 0
        n, lab = cv2.connectedComponents(cv2.dilate(new, np.ones((5, 5), np.uint8)),
                                         connectivity=8)
        lab = np.where(mask, lab, 0)
        initial = np.zeros_like(new)
        added = []                                    # (나타난 시각, 덩어리 마스크)
        for i in range(1, n):
            sel = lab == i
            if np.count_nonzero(sel) < 4:
                continue
            ts = fs[sel]
            ts = ts[np.isfinite(ts)]
            t = float(np.median(ts)) if len(ts) else end_t
            vs = fv[sel]
            vs = vs[np.isfinite(vs)]
            v = float(np.median(vs)) if len(vs) else t
            if t - v <= REVEAL_TOL_SEC:
                initial[sel] = 255
            else:
                added.append((t, sel))

        def span(part):
            ts = fs[part > 0]
            ts = ts[np.isfinite(ts)]
            if len(ts) == 0:
                return end_t, end_t
            return (float(np.percentile(ts, SCENE_DONE_PERCENTILE)),
                    float(np.percentile(ts, 100 - SCENE_DONE_PERCENTILE)))

        found = []
        min_px = SCENE_MIN_NEW_AREA * small.size
        if np.count_nonzero(initial) >= min_px:
            done_t, start_t = span(initial)
            found.append((done_t, start_t, mask_box(initial), initial,
                          '처음부터 있던 내용' if self.board_no == 1 else '새 화면'))

        # 추가된 내용: 나타난 시각 순으로 늘어놓고, 앞 덩어리와 ADD_GAP_SEC 넘게
        # 떨어지거나 한 묶음이 ADD_MAX_SPAN_SEC 를 넘으면 새 장면으로 끊는다
        clusters = []
        for t, sel in sorted(added, key=lambda a: a[0]):
            c = clusters[-1] if clusters else None
            if c and t - c['last'] <= ADD_GAP_SEC and t - c['first'] <= ADD_MAX_SPAN_SEC:
                c['mask'][sel] = 255
                c['last'] = t
            else:
                m = np.zeros_like(new)
                m[sel] = 255
                clusters.append({'first': t, 'last': t, 'mask': m})
        # 너무 작은 묶음(화살표 하나 등)은 버리지 않고 바로 앞 묶음에 합친다
        merged = []
        for c in clusters:
            if merged and np.count_nonzero(c['mask']) < min_px:
                merged[-1]['mask'] |= c['mask']
            else:
                merged.append(c)
        if len(merged) > 1 and np.count_nonzero(merged[0]['mask']) < min_px:
            merged[1]['mask'] |= merged[0]['mask']
            merged = merged[1:]
        for c in merged:
            if np.count_nonzero(c['mask']) < min_px:
                continue
            done_t, start_t = span(c['mask'])
            found.append((done_t, start_t, mask_box(c['mask']), c['mask'], '추가된 내용'))

        # 획별 '처음 나타난 시각' 지도를 남긴다. 2-3단계가 이것으로
        #   - 판서 줄마다 언제 쓰였는지 (강사가 '이거'라고 한 대상 찾기)
        #   - 나중에 그은 강조 표시
        # 를 계산한다. 판정 규칙을 고쳐도 시간이 오래 걸리는 1단계를 다시 돌릴 필요가 없다.
        # 판 전체 이미지: 이 판이 가장 꽉 찼을 때(지우기·화면 전환 직전)의 판서, 강사 제거됨
        board_dir = os.path.join(os.path.dirname(self.scene_dir), 'boards')
        os.makedirs(board_dir, exist_ok=True)
        board_path = os.path.join(board_dir, f"board_{self.board_no}.png")
        cv2.imencode('.png', snap)[1].tofile(board_path)
        if SAVE_CLEAN_IMAGES:
            cv2.imencode('.png', clean_board(snap))[1].tofile(
                os.path.join(board_dir, f"board_{self.board_no}_clean.png"))
        self.board_images.append(board_path)
        self.last_board = snap

        times_path = os.path.join(self.scene_dir, f"board_{self.board_no}_times.npz")
        np.savez_compressed(times_path, first_seen=self.first_seen.astype(np.float16),
                            first_visible=self.first_visible.astype(np.float16),
                            strokes=small, scale=np.float32(scale))
        self.times_path = os.path.relpath(times_path, OUT_DIR).replace('\\', '/')

        # 장면 이미지는 모두 이 판이 가장 꽉 찼을 때의 화면(snap)에서 자른다. 그대로 두면
        # 앞 장면 이미지에 뒤 장면에서 쓸 판서가 미리 들어가, 같은 내용을 두 번 해설한다
        # 그래서 장면마다
        # 같은 판의 '뒤 장면 획'을 지운 화면에서 자른다.
        # 지우는 것은 뒤 장면에서 새 획이 실제로 몰린 부분(주황 상자와 같은 기준)뿐이다.
        # 흩어진 작은 획은 획 인식이 깜빡여 원래 있던 글자가 뒤 장면에 잘못 묶인
        # 경우가 많아서, 그것까지 지우면 앞 장면의 글자가 지워진다
        ordered = sorted(found, key=lambda f: f[0])
        cap = cv2.VideoCapture(VIDEO_PATH) if len(ordered) > 1 else None
        # 색으로 비교한다. 분홍·노랑 분필은 초록 칠판과 흑백 밝기가 비슷해서, 흑백으로 비교하면
        # 새로 쓴 획도 '변화 없음'으로 나온다
        snap_small = cv2.resize(snap, (W, H),
                               interpolation=cv2.INTER_AREA)
        for k, (done_t, start_t, box, part, reason) in enumerate(ordered):
            later = np.zeros_like(new)
            for f in ordered[k + 1:]:
                later |= self._dense(f[3])
            keep_px = np.zeros_like(new)
            if later.any() and cap is not None:
                later, keep_px = self._truly_later(later, fv, done_t, cap, snap_small)
            self._save_scene(self._without(snap, later, part | keep_px, scale, fv, cap),
                             part, box, scale, done_t, start_t, reason)
        if cap is not None:
            cap.release()

    @staticmethod
    def _truly_later(later, fv, before_t, cap, snap_small):
        """
        later(뒤 장면 획) 중 '정말로 이 장면 뒤에 쓴' 덩어리만 남긴다.

        획 인식이 깜빡이면, 원래 있던 글자가 늦게 잡혀 뒤 장면에 묶인다. 픽셀마다 그 자리가 처음 보인
        시각의 영상 화면을 보고, 그때 이미 지금(snap)과 같은 모습이었으면 원래 있던
        내용으로 본다. 판단은 덩어리가 아니라 픽셀 단위로 한다. 상자와 바로 옆 글자가
        한 덩어리로 묶이면, 상자 때문에 글자까지 '새로 쓴 것'이 되기 때문이다.
        반환: (지울 픽셀, 원래 있던 픽셀 = 지우는 범위를 넓힐 때도 보호할 곳)
        """
        H, W = later.shape
        remove, existing = np.zeros_like(later), np.zeros_like(later)
        ys, xs = np.nonzero(later)
        # 기준은 '이 장면 시점'이 아니라 '그 자리가 처음 보인 순간'이다. 이 장면 때 강사가
        # 가리고 있었어도, 처음 보인 순간에 이미 있었으면 원래 있던 내용이다 (슬라이드 글자).
        # 뒤 장면의 '추가된 내용'은 처음 보인 뒤 2초 넘게 지나 나타난 획이므로, 그 순간엔 비어 있다
        tv = fv[ys, xs].astype(np.float32) + 0.5
        unknown = ~np.isfinite(tv)
        remove[ys[unknown], xs[unknown]] = 255     # 한 번도 보인 적 없음 → 판단 불가, 지운다
        ys, xs, tv = ys[~unknown], xs[~unknown], tv[~unknown]
        keys = np.round(tv).astype(int)            # 1초 단위로 묶어 영상 화면을 한 번씩만 읽는다
        for key in np.unique(keys):
            sel = keys == key
            cap.set(cv2.CAP_PROP_POS_MSEC, float(np.median(tv[sel])) * 1000)
            ok, f = cap.read()
            if not ok:
                remove[ys[sel], xs[sel]] = 255
                continue
            g = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            # 획 지도와 영상이 1픽셀쯤 어긋날 수 있어 주변 3×3의 최대 변화로 본다
            dif = cv2.dilate(cv2.absdiff(g, snap_small).max(axis=2), np.ones((3, 3), np.uint8))
            changed = dif[ys[sel], xs[sel]] >= EMPHASIS_MIN_CHANGE
            remove[ys[sel][changed], xs[sel][changed]] = 255      # 그때는 없던 획
            existing[ys[sel][~changed], xs[sel][~changed]] = 255  # 그때도 있던 획
        return remove, existing

    @staticmethod
    def _without(snap, later, own, scale, fv=None, cap=None):
        """
        snap 에서 later(축소 해상도 획 마스크) 자리를 '뒤 장면 판서를 쓰기 전' 모습으로 되돌린 사본.
        이 장면 자신의 획(own)과 겹치는 자리는 건드리지 않는다 (글자에 붙여 그은 선 등).

        되돌리는 방법: 그 자리가 처음 보인 순간(fv)의 실제 영상 화면 픽셀로 바꿔 넣는다.
        뒤 장면 판서는 그 순간보다 나중에 썼으므로, 그때 화면은 빈 칠판과 원래 있던 글자다.
        주변 색으로 추측해 칠하는 방식(inpaint)은 넓게 칠하면 옆 글자가 깎이고 좁게
        칠하면 찌꺼기가 얼룩으로 남았다. 한 번도 보인 적 없는 자리만 그 방식으로 메운다.
        """
        # 획 지도는 가는 선만 '획'으로 잡으므로 굵은 글자 부분이 빠져 있다.
        # 넓혀서 글자 덩어리를 통째로 덮는다 (실제 화면으로 되돌리므로 넓혀도 옆 글자는 그대로다)
        grown = cv2.morphologyEx(cv2.dilate(later, np.ones((5, 5), np.uint8)),
                                 cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        rm = cv2.bitwise_and(grown, cv2.bitwise_not(cv2.dilate(own, np.ones((5, 5), np.uint8))))
        if not rm.any():
            return snap
        Hf, Wf = snap.shape[:2]
        big = cv2.resize(rm, (Wf, Hf), interpolation=cv2.INTER_NEAREST)
        big = cv2.dilate(big, np.ones((max(3, int(round(scale)) * 2 + 1),) * 2, np.uint8)) > 0
        out = snap.copy()
        left = big.copy()                           # 아직 못 메운 자리
        if fv is not None and cap is not None:
            fv_big = cv2.resize(fv.astype(np.float32), (Wf, Hf), interpolation=cv2.INTER_NEAREST)
            ok_t = big & np.isfinite(fv_big)
            keys = np.full(fv_big.shape, -1, np.int32)
            keys[ok_t] = np.round(fv_big[ok_t] + 0.5).astype(np.int32)
            for key in np.unique(keys[ok_t]):
                sel = keys == key
                cap.set(cv2.CAP_PROP_POS_MSEC, (float(key)) * 1000)
                ok, f = cap.read()
                if not ok or f.shape[:2] != (Hf, Wf):
                    continue
                out[sel] = f[sel]
                left &= ~sel
            # 한계: 그 자리가 처음 보인 순간이 슬라이드 글자가 서서히 나타나는 도중이면
            # 흐린 잔상이 남는다 낙하하는 물체'). 잔상만 골라 지우는 방법은
            # 원래 있던 옆 글자까지 깎아서(눈금 글자 '속력') 쓰지 않았다.
        if left.any():
            out = cv2.inpaint(out, left.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        return out

    @staticmethod
    def _dense(part):
        """새 획 중 실제로 몰려 있는 덩어리만 (새 획의 20% 이상을 가진 덩어리). 없으면 빈 마스크"""
        grp = cv2.dilate(part, np.ones((15, 15), np.uint8))
        n, lab = cv2.connectedComponents(grp, connectivity=8)
        if n <= 1:
            return np.zeros_like(part)
        cnt = np.bincount(lab[part > 0], minlength=n)
        cnt[0] = 0
        keep = cnt >= 0.2 * cnt.sum()
        return (np.isin(lab, np.where(keep)[0]) & (part > 0)).astype(np.uint8) * 255

    @staticmethod
    def _focus_box(part, scale, Wf, Hf):
        """
        '추가된 내용' 장면에서 새 획이 실제로 몰린 영역(원본 해상도 상자).

        장면 이미지는 새 획 전체의 경계 상자로 자르는데, 흩어진 작은 획 몇 개
        때문에 슬라이드 대부분이 들어가곤 한다. 그러면 AI가 이미 해설한 그래프를
        다시 읽는다. 획이 몰린 덩어리만
        골라 상자로 표시해서, 그 안만 해설하게 한다.
        """
        b = mask_box(SceneTracker._dense(part))
        if b is None:
            return None
        pad = 12
        return [max(0, int(b[0] * scale) - pad), max(0, int(b[1] * scale) - pad),
                min(Wf, int((b[2] + 1) * scale) + pad), min(Hf, int((b[3] + 1) * scale) + pad)]

    def _save_scene(self, snap, part, box, scale, done_t, start_t, reason):
        self.scene_no += 1
        stem = f"scene_{self.scene_no:03d}"
        Hf, Wf = snap.shape[:2]
        pad = 20
        x1 = max(0, int(box[0] * scale) - pad)
        y1 = max(0, int(box[1] * scale) - pad)
        x2 = min(Wf, int((box[2] + 1) * scale) + pad)
        y2 = min(Hf, int((box[3] + 1) * scale) + pad)

        crop_path = os.path.join(self.scene_dir, stem + '.png')
        view_path = os.path.join(self.scene_dir, stem + '_view.png')
        cv2.imwrite(crop_path, snap[y1:y2, x1:x2])
        if SAVE_CLEAN_IMAGES:   # 사람이 보거나 인쇄할 때용 (AI 에는 원래 이미지를 보낸다)
            cv2.imencode('.png', clean_board(snap[y1:y2, x1:x2]))[1].tofile(
                os.path.join(self.scene_dir, stem + '_clean.png'))

        # 확인용: 판 전체에서 이 블록만 또렷하게, 새 획은 빨갛게
        view = (snap * 0.35 + 165).astype(np.uint8)
        view[y1:y2, x1:x2] = snap[y1:y2, x1:x2]
        big = cv2.resize(part, (Wf, Hf), interpolation=cv2.INTER_NEAREST)
        view[big > 0] = (0, 0, 255)
        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 160, 0), 3)
        cv2.putText(view, f"#{self.scene_no} {fmt_time(done_t)}", (x1 + 6, max(30, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 120, 0), 2)
        cv2.imwrite(view_path, view)

        area = np.count_nonzero(part) / part.size
        self.events.append({
            'type': 'scene', 'index': self.scene_no, 'board': self.board_no,
            'time_s': round(done_t, 2), 'time': fmt_time(done_t),
            'start_s': round(start_t, 2), 'reason': reason,
            'new_area': round(area, 5), 'bbox': [x1, y1, x2, y2],
            'focus_bbox': self._focus_box(part, scale, Wf, Hf) if reason == '추가된 내용' else None,
            'image': os.path.relpath(crop_path, OUT_DIR).replace('\\', '/'),
            'view_image': os.path.relpath(view_path, OUT_DIR).replace('\\', '/'),
            'times_map': getattr(self, 'times_path', None),
        })
        print(f"  📌 장면 {self.scene_no} [{fmt_time(start_t)}~{fmt_time(done_t)}] "
              f"판 {self.board_no}: 새 획 {area * 100:.2f}% ({reason})")

    def save(self, path, video_path, total_frames):
        # 사건을 시간순으로 정렬한다 (판 정리 순서와 다를 수 있음)
        self.events.sort(key=lambda e: (e['time_s'], e['type'] == 'erase'))
        data = {
            'video': str(video_path), 'fps': self.fps,
            'frames': int(total_frames),
            'duration_s': round(total_frames / self.fps, 2),
            'params': {
                'REVEAL_TOL_SEC': REVEAL_TOL_SEC,
                'ADD_GAP_SEC': ADD_GAP_SEC,
                'ADD_MAX_SPAN_SEC': ADD_MAX_SPAN_SEC,
                'SCENE_DONE_PERCENTILE': SCENE_DONE_PERCENTILE,
                'SCENE_MIN_NEW_AREA': SCENE_MIN_NEW_AREA,
                'ERASE_DROP_RATIO': ERASE_DROP_RATIO,
                'ERASE_MIN_STROKE_INK': ERASE_MIN_STROKE_INK,
                'ERASE_CONFIRM_CHECKS': ERASE_CONFIRM_CHECKS,
                'ERASE_COOLDOWN_SEC': ERASE_COOLDOWN_SEC,
                'INK_CHECK_INTERVAL': INK_CHECK_INTERVAL,
            },
            'events': self.events,
            'boards': [os.path.relpath(b, OUT_DIR).replace(os.sep, '/') for b in self.board_images],
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        dump = getattr(self, '_dump', None)
        if dump:
            np.savez_compressed(os.environ['BOARD_DUMP_INK'],
                                frames=np.array([d[0] for d in dump]),
                                inks=np.array([d[1] for d in dump]),
                                smalls=np.stack([d[2] for d in dump]))


def run():
    """이 단계를 실행한다 (board_pipeline.py 가 부른다)"""
    global RUN_STAGE1
    # --- 영상 종류 판별: 판서형(강사가 칠판에 씀) / 화면 교체형(사람 없이 화면이 바뀜) ---
    # 화면 교체형(애니메이션·슬라이드 녹화)은 판서형 처리의 전제('강사에게 가려진 칠판에
    # 글씨가 쌓인다')가 맞지 않아 장면을 거의 못 잡았다. screen_mode.py 로 따로 처리한다.
    if RUN_STAGE1 and BUILD_TIMELINE:
        _video_mode = VIDEO_MODE
        if VIDEO_MODE == 'auto':
            print("🔎 영상 종류를 판별합니다 (화면에 사람이 보이는지)...")
            _video_mode, _person = screen_mode.detect_video_type(VIDEO_PATH, conf=DETECT_CONF)
            print(f"   → {'판서형 (강사가 화면에 있음)' if _video_mode == 'board' else '화면 교체형 (사람이 거의 없음)'}"
                  f", 표본 화면 중 사람이 보인 비율 {_person:.0%}")
        if _video_mode == 'screen':
            print("🚀 [1단계] 화면 교체형 영상의 장면을 나눕니다...")
            _events = screen_mode.build_screen_timeline(VIDEO_PATH, SCENE_DIR, OUT_DIR, TIMELINE_PATH)
            _n_scene = sum(1 for e in _events if e['type'] == 'scene')
            _n_switch = sum(1 for e in _events if e['type'] == 'switch')
            print(f"\n  🗓️ 타임라인: 장면 {_n_scene}개, 화면 전환 {_n_switch}번 → {TIMELINE_PATH}")
            print("  ℹ️ 화면 교체형은 강조 표시 검출과 판서 줄 시각(지시어 연결)을 쓰지 않습니다.")
            print("\n✅ 1단계 완료!")
            RUN_STAGE1 = False          # 아래 판서형 처리는 건너뛴다
    if RUN_STAGE1:
        print("🚀 [1단계] 영상 분석 및 판서 복구를 시작합니다...")

        # 'seg' 는 사람 윤곽(분할) 모델을 쓴다. 처음 쓸 때 yolov8n-seg.pt(약 7MB)를 자동으로 받는다
        model = YOLO('yolov8n-seg.pt' if MASK_MODE == 'seg' else 'yolov8n.pt')
        if SAVE_DEBUG_FRAMES:
            os.makedirs(DEBUG_DIR, exist_ok=True)
        if SAVE_BOARD_HISTORY:
            os.makedirs(HISTORY_DIR, exist_ok=True)

        results = model.track(
            source=VIDEO_PATH,
            show=False,
            tracker="bytetrack.yaml",
            classes=0,
            conf=DETECT_CONF,
            stream=True,
            vid_stride=max(1, int(VIDEO_FRAME_STRIDE)),
        )
        stride = max(1, int(VIDEO_FRAME_STRIDE))

        canvas = None      # 사람이 제거된 누적 판서
        filled = None      # 한 번이라도 관측된 픽셀 (True = 복구됨)
        frame_idx = 0
        history_count = 0
        best_canvas = None     # 판서가 가장 많이 쌓였던 시점의 캔버스
        best_ratio = 0.0
        best_frame = 0
        erased = False
        mask_history = []  # 최근 프레임들의 사람 마스크
        recent_frames = [] # 최근 프레임들 (안정된 픽셀만 캔버스에 받기 위해)
        gui_available = SHOW_PREVIEW   # headless OpenCV면 실행 중에 False로 바뀐다

        # 프레임 번호를 '초'로 바꾸려면 fps가 필요하다
        _cap = cv2.VideoCapture(VIDEO_PATH)
        video_fps = _cap.get(cv2.CAP_PROP_FPS) or 30.0
        _cap.release()

        tracker = None
        last_ink = None
        if BUILD_TIMELINE:
            os.makedirs(SCENE_DIR, exist_ok=True)
            tracker = SceneTracker(video_fps, SCENE_DIR)
            if STOP_ON_ERASE:
                print("  ℹ️ 타임라인을 만들기 위해 지우기를 감지해도 영상 끝까지 분석합니다.")

        for frame_idx, result in enumerate(results):
            frame = result.orig_img
            height, width = frame.shape[:2]

            if canvas is None:
                canvas = frame.copy()
                filled = np.zeros((height, width), dtype=bool)

            occluded = (build_seg_mask(result, height, width) if MASK_MODE == 'seg'
                        else build_person_mask(result.boxes, height, width))

            # 최근 프레임의 마스크를 누적해서 함께 적용한다.
            # YOLO가 한두 프레임 사람을 놓쳐도 그 자리가 계속 보호되므로
            # 사람 픽셀이 캔버스에 새겨지는 사고를 막는다.
            own_mask = occluded.copy()      # 이번 프레임만의 사람 영역 (영상 끝 마지막 반영용)
            hold = SEG_HOLD_FRAMES if MASK_MODE == 'seg' else MASK_HOLD_FRAMES
            if hold > 1:
                mask_history.append(occluded.copy())
                if len(mask_history) > hold:
                    mask_history.pop(0)
                for past in mask_history:
                    occluded |= past

            visible = ~occluded

            # 핵심: 보이는 픽셀만 캔버스에 갱신
            # → 사람이 움직이면 그 뒤에 가려져 있던 판서가 자동으로 채워진다
            # 다만 최근 STABLE_FRAMES 장 동안 거의 변하지 않은 픽셀만 받는다. 사람 인식
            # 상자 밖으로 잠깐 나온 팔·옷은 움직이므로 걸러진다.
            # 판서 획은 쓴 뒤로 변하지 않으므로 아주 조금 늦게 들어갈 뿐이다
            update = visible
            if STABLE_FRAMES > 0 and len(recent_frames) >= STABLE_FRAMES:
                for past in recent_frames:
                    update = update & (cv2.absdiff(frame, past).max(axis=2) < STABLE_DIFF)
            recent_frames.append(frame)
            if len(recent_frames) > STABLE_FRAMES:
                recent_frames.pop(0)
            canvas[update] = frame[update]
            filled |= update

            # 지워지기 전 판서를 남기기 위한 시간별 기록 (사람이 제거된 상태로 저장)
            if SAVE_BOARD_HISTORY and frame_idx % HISTORY_INTERVAL == 0:
                cv2.imwrite(os.path.join(HISTORY_DIR, f"board_{frame_idx:06d}.png"), canvas)
                history_count += 1

            # --- 칠판 지우기 감지 ---
            if (DETECT_ERASE or tracker) and frame_idx % INK_CHECK_INTERVAL == 0:
                ink_ratio = measure_ink(canvas)
                last_ink = ink_ratio
                if tracker:
                    # 프레임을 건너뛰며 처리하므로 실제 영상 프레임 번호로 바꿔 넘긴다
                    tracker.update(frame_idx * stride, ink_ratio, canvas, filled,
                                   visible=visible)

                if not DETECT_ERASE:
                    pass
                elif ink_ratio > best_ratio:
                    # 판서가 늘었다 → 이 시점을 최고 기록으로 갱신
                    best_ratio = ink_ratio
                    best_canvas = canvas.copy()
                    best_frame = frame_idx
                elif (best_ratio > MIN_INK_FOR_ERASE
                      and ink_ratio < best_ratio * ERASE_DROP_RATIO
                      and not erased):
                    if not tracker:     # 타임라인을 만들 때는 tracker가 따로 알린다
                        print(f"\n  🧽 [프레임 {frame_idx}] 칠판을 지운 것으로 판단합니다 "
                              f"(잉크 {best_ratio*100:.2f}% → {ink_ratio*100:.2f}%)")
                        print(f"      프레임 {best_frame} 시점의 판서를 최종본으로 사용합니다.")
                    erased = True
                    if STOP_ON_ERASE and not tracker:
                        break

            if frame_idx % PROGRESS_INTERVAL == 0:
                recovered = filled.mean() * 100
                n_person = len(result.boxes) if result.boxes is not None else 0
                print(f"  🎬 [프레임 {frame_idx}] 사람 {n_person}명  복구율 {recovered:.2f}%")

                if SAVE_DEBUG_FRAMES:
                    dbg = frame.copy()
                    dbg[occluded] = 0
                    cv2.imwrite(os.path.join(DEBUG_DIR, f"frame{frame_idx}.png"), dbg)

            if SHOW_PREVIEW and gui_available:
                preview = canvas.copy()
                cv2.putText(preview, f"frame {frame_idx}  recovered {filled.mean()*100:.1f}%",
                            (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
                try:
                    cv2.imshow("Board Recovery (q=stop)", preview)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n⛔ 종료 신호(q)가 입력되어 영상 분석을 중단합니다.")
                        break
                except cv2.error:
                    # opencv-python-headless 등 GUI 없는 빌드 → 미리보기만 포기하고 계속
                    gui_available = False
                    print("  ℹ️ 이 OpenCV 빌드는 창 표시를 지원하지 않아 미리보기를 끕니다.")
                    print("     (진행 상황은 콘솔로 계속 출력됩니다)")

        if gui_available:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        if canvas is None:
            print("❌ 영상에서 프레임을 하나도 읽지 못했습니다. 경로를 확인해주세요.")
        else:
            # 영상 끝: 마지막 화면을 '그 화면의 사람 영역만' 빼고 한 번 더 반영한다.
            # 앞 프레임들의 사람 영역을 겹쳐 가리면, 강사가 마지막에 팔을 뻗어 쓴 자리가 모두
            # 가린 곳이 되어 영상 끝에 다 보이는 판서가 빠졌다.
            # 최근 화면과 비교해 변하지 않은 픽셀만 받으므로 움직이는 팔·옷은 들어가지 않는다
            if FINAL_FRAME_REVEAL and recent_frames:
                last_frame = recent_frames[-1]
                update = ~own_mask
                for past in recent_frames[:-1]:
                    update = update & (cv2.absdiff(last_frame, past).max(axis=2) < STABLE_DIFF)
                canvas[update] = last_frame[update]
                filled |= update

            if tracker:
                # 마지막 프레임 상태로 잉크를 한 번 더 재서 끝부분 판서를 놓치지 않는다
                final_ink = measure_ink(canvas)
                tracker.finish(frame_idx * stride, final_ink, canvas, filled)
                tracker.save(TIMELINE_PATH, VIDEO_PATH, frame_idx * stride + 1)
                n_scene = sum(1 for e in tracker.events if e['type'] == 'scene')
                n_erase = sum(1 for e in tracker.events if e['type'] == 'erase')
                n_switch = sum(1 for e in tracker.events if e['type'] == 'switch')
                print(f"\n  🗓️ 타임라인: 장면 {n_scene}개, 지우기 {n_erase}번, "
                      f"화면 전환 {n_switch}번 → {TIMELINE_PATH}")
                for e in tracker.events:
                    if e['type'] == 'scene':
                        print(f"     {e['time']}  장면 {e['index']} (판 {e['board']}) "
                              f"새 획 {e['new_area'] * 100:.2f}%  {e['image']}")
                    else:
                        what = '화면 전환' if e['type'] == 'switch' else '지우기'
                        print(f"     {e['time']}  ── {what} (판 {e['board']} 끝)")

            # 타임라인을 만들었으면 마지막 판이 가장 꽉 찼을 때의 판서를 최종본으로 쓴다.
            # (아래 '잉크가 가장 많은 시점' 기준은 강사의 어두운 옷까지 잉크로 세어서, 실제로
            #  판서가 거의 없는 영상 첫 화면이나 지워진 앞 판을 최종본으로 골랐다)
            if tracker and getattr(tracker, 'board_images', None):
                canvas = tracker.last_board.copy()
                if len(tracker.board_images) > 1:
                    print(f"  🗂️ 판 {len(tracker.board_images)}개의 전체 판서: {os.path.dirname(tracker.board_images[0])}/")
            # 칠판을 지웠다면 지우기 직전(판서 최대) 시점의 캔버스를 최종본으로 되돌린다
            elif erased and best_canvas is not None:
                canvas = best_canvas
            elif DETECT_ERASE and best_canvas is not None and best_ratio > measure_ink(canvas):
                # 지우기로 판정될 만큼은 아니어도 잉크가 줄었다면 최대 시점 쪽이 낫다
                print(f"  ℹ️  마지막 프레임보다 프레임 {best_frame} 시점의 판서가 더 많아 "
                      f"그쪽을 사용합니다.")
                canvas = best_canvas

            never_seen = ~filled
            loss_rate = never_seen.mean() * 100
            if never_seen.any():
                # 영상 내내 한 번도 드러나지 않은 영역 (사람이 계속 서 있던 자리).
                # 첫 프레임의 사람 이미지가 남아 있으면 OCR을 방해하므로 흰색으로 덮는다.
                canvas[never_seen] = 255

            print(f"\n  📊 총 {frame_idx + 1}프레임 처리, 최종 손실률 {loss_rate:.2f}%")
            if loss_rate > 5.0:
                print("  ⚠️ 손실률이 높습니다. 사람이 오래 서 있던 자리는 복구되지 않습니다.")

            print("  ✨ 텍스트 인식을 위해 이미지 선명도를 높이는 중...")
            sharpened_img = unsharp_mask(canvas)
            cv2.imwrite(RESTORED_IMAGE, sharpened_img)
            if SAVE_CLEAN_IMAGES:
                cv2.imencode('.png', clean_board(canvas))[1].tofile(out('restored_clean.png'))
                print(f"  🧼 배경을 고르게 한 판서 이미지: {out('restored_clean.png')}")
            if history_count:
                print(f"  🗂️  판서 기록 {history_count}장 저장됨: {HISTORY_DIR}/")
                print("      (지워지기 전 판서를 읽으려면 OCR_TARGET_IMAGE를 해당 파일로 바꾸세요)")
            print(f"\n✅ 1단계 완료! 복구된 판서가 저장되었습니다: {RESTORED_IMAGE}")
