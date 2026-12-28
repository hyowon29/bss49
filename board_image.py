"""
판서 이미지를 '스캔본'처럼 깨끗하게 만든다 (사람이 보거나 인쇄·OCR 할 때용).

1단계가 만든 판서 이미지에는 다음이 남는다.
  - 세로 줄무늬 : 강사를 세로 띠째 가리고 칠판을 여러 시점에 나눠 채워서, 조명·노출이
                  다른 띠가 이어 붙는다
  - 조명 반사   : 화이트보드의 형광등 반사, 칠판의 밝고 어두운 얼룩
이것들은 모두 '넓고 완만한 밝기 차이'다. 판서 획은 가늘다. 그래서 획보다 넓은 창으로
배경을 추정해 나누면(밝은 판) 또는 빼면(어두운 판) 배경은 고르게 되고 획만 남는다.
판서의 색(파란 마커, 분홍 분필 등)은 그대로 살린다.
"""
import cv2
import numpy as np


def _odd(n):
    n = int(round(n))
    return n if n % 2 else n + 1


def is_light_board(img):
    """
    화이트보드·종이처럼 밝고 색이 옅은 바탕인지 (칠판·어두운 화면이면 False).
    밝기만 보면 초록 칠판(흑백 밝기 110 안팎)을 밝은 판으로 잘못 볼 수 있어 색의 진하기도 본다.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(np.median(hsv[..., 2])) >= 150 and float(np.median(hsv[..., 1])) < 60


def clean_board(img):
    """
    판서 이미지 → 배경을 고르게 한 깨끗한 이미지 (같은 크기, BGR).
      밝은 판 : 흰 바탕에 판서 색 그대로
      어두운 판: 고른 칠판색 바탕에 분필 색 그대로
    """
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    # 배경 추정: 획보다 넉넉히 넓은 창의 중앙값. 가는 획·반사선은 중앙값에서 빠진다.
    # (최댓값·최솟값 필터는 밝은 덩어리 둘레에 테두리 번짐을 만들었다)
    k = _odd(max(21, min(h, w) / 25))
    small = cv2.resize(img, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, _odd(k / 2))                # 절반 크기에서 계산해 빠르게
    bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), k / 6), (w, h)).astype(np.float32)
    f = img.astype(np.float32)
    if is_light_board(img):
        out = f / np.maximum(bg, 1) * 250
        out[np.all(out > 232, axis=2)] = 255               # 배경·반사선을 완전히 흰색으로
    else:
        board = np.median(bg.reshape(-1, 3), axis=0)       # 고르게 깔 칠판색
        out = board + (f - bg)
    return np.clip(out, 0, 255).astype(np.uint8)
