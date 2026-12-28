# -*- coding: utf-8 -*-
from ultralytics import YOLO
import cv2
import os
import re
import time
import json
import numpy as np
import pytesseract
from collections import deque

# 역할별로 나눈 모듈 (같은 폴더)
import gemini_client
import screen_mode
from board_image import clean_board
from gemini_client import (GeminiQuotaExhausted, gemini_call, gemini_preflight,
                           image_to_part, parse_ocr_json)
from media_tools import (find_pauses, media_duration, probe_media, run_ffmpeg,
                         snap_to_pause)
from prompts import (CLASSIFY_PROMPT, DIAGRAM_PROMPT, FIGURE_COMMON_RULES,
                     FIGURE_PROMPTS, NARRATION_PROMPT, SCENE_BATCH_PROMPT,
                     SCENE_PROMPT, SPEECH_CONTEXT_RULES, VISION_OCR_PROMPT)
from speech_text import (clean_for_tts, emphasis_verb, plain_text, positional_refs,
                         spoken_ref, strip_unreadable)

# ==========================================
# 🛠️ [설정] 튜닝 파라미터 및 경로
# ==========================================
# Tesseract 설치 경로 설정 (본인의 PC 환경에 맞게 수정해주세요)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# --- 입력 ---
VIDEO_PATH = 'WIN_20260619_15_44_41_Pro.mp4'

# 여러 건을 한 번에 처리하려면 여기에 나열한다. 영상과 이미지를 섞어도 된다.
# 비워두면 위 VIDEO_PATH(또는 아래 OCR_TARGET_IMAGE) 하나만 처리한다.zl
# 예: BATCH_INPUTS = ['lecture1.mp4', 'lecture2.mp4', 'table.png']
BATCH_INPUTS = []

# 산출물은 입력 파일명으로 만든 폴더 아래에 따로 저장된다.
#   output/lecture1/notes.md, output/lecture1/figures.md, ...
#   output/lecture2/notes.md, ...
# 한 폴더에 전부 쏟으면 두 번째 입력이 첫 번째 결과를 덮어쓴다.
OUTPUT_ROOT = 'output'
ITEM_NAME = ''            # 폴더 이름. 비우면 입력 파일명에서 자동으로 정한다

# --- 처리 경로 ---
# 'auto'  : 입력 종류에 따라 자동으로 고른다 (권장)
#           영상     → 1단계 → 2-3 장면 해설 → 2-4 받아쓰기 → 4-2 해설 mp3
#           판서 사진 → 2 글자 인식 → 2-2 그림 해설 → 3 노트 → 4 음성
#           이때 아래 RUN_* 값은 무시된다
# 'custom': 아래 RUN_* 값대로 실행한다 (단계별 실험용)
# 명령줄 --only 를 주면 어느 쪽이든 그 단계 하나만 실행한다.
PIPELINE_MODE = 'auto'

# --- 실행할 단계 (PIPELINE_MODE = 'custom' 일 때만 적용, False로 끄면 건너뜀) ---
RUN_STAGE1 = False   # 영상 → 최종 판서 이미지 (이미 만들어둔 이미지 재사용)
RUN_STAGE2 = True    # OCR
RUN_FIGURE = True    # 그림·표 영역 인식 및 해설 생성
RUN_SCENES = True    # 판서 장면별 해설 (1단계 timeline.json 필요, 영상 해설용)
SCENE_REUSE = True   # 이미 해설한 장면은 API를 다시 부르지 않는다.
                     # 해설 규칙(프롬프트)을 고친 뒤 다시 만들려면 False
SCENE_BATCH_SIZE = 5 # 판서 블록을 이 개수씩 묶어 Gemini 한 번에 보낸다 (1이면 한 장씩).
                     # 무료 등급은 모델별 하루 20번이라 묶어야 긴 강의를 처리할 수 있다.
                     # 너무 크면 응답이 길어져 잘리거나 개수가 어긋날 수 있다
RUN_TRANSCRIBE = True  # 강사 음성 받아쓰기 (faster-whisper, 내 컴퓨터에서 실행)
RUN_STAGE3 = True    # 텍스트 순서 정리
RUN_STAGE4 = True    # 설명체 변환 + TTS mp3

# --- 1단계: 마스킹 및 복구 ---
MASK_MODE = 'column'      # 'column'(세로 전체, 사람 제거 확실) | 'bbox'(박스만)
                          # | 'seg'(사람 몸 윤곽만. 팔을 뻗어도 몸 옆 판서가 가려지지 않는다)
MASK_PADDING = 30         # 마스크 여유 픽셀 (사람 윤곽 잔상 방지). 854px 너비 기준, 해상도에 비례해 늘린다
SEG_MASK_PADDING = 12     # (MASK_MODE='seg') 몸 윤곽 둘레 여유 픽셀. 윤곽이 정확해 작게 둔다 (854px 기준)
SEG_HOLD_FRAMES = 3       # (MASK_MODE='seg') 최근 이 장수의 사람 영역을 겹쳐 가린다
FINAL_FRAME_REVEAL = True # 영상 끝 화면을 그 화면의 사람 영역만 빼고 한 번 더 반영한다
STABLE_FRAMES = 3         # 최근 이 장수(처리 프레임) 동안 거의 안 변한 픽셀만 캔버스에 받는다 (0이면 끔)
STABLE_DIFF = 25          # '거의 안 변함'의 기준 (0~255, 색 채널 최대 차이)
SAVE_CLEAN_IMAGES = True  # 배경을 고르게 한 깨끗한 판서 이미지(*_clean.png)도 저장한다
VIDEO_FRAME_STRIDE = 2    # N프레임마다 한 번만 처리한다 (사람 검출이 가장 오래 걸려서).
                          # 2면 처리 시간이 절반. 판서는 천천히 바뀌므로 2~3이면 충분하다
DETECT_CONF = 0.15        # YOLO 검출 신뢰도 하한. 낮출수록 놓치는 프레임이 줄어든다
                          # (판서 앞에 서서 반쯤 가려진 사람은 확신도가 낮게 나옴)
MASK_HOLD_FRAMES = 10     # 최근 N프레임의 마스크를 겹쳐서 적용.
                          # 검출을 한두 프레임 놓쳐도 그 자리가 계속 보호된다.
                          # 이걸 안 하면 놓친 프레임의 사람 픽셀이 캔버스에 새겨진다.
SHOW_PREVIEW = True       # 진행 화면 표시 (q 누르면 중단하고 그 시점까지로 복구).
                          # opencv-python-headless가 설치돼 있으면 자동으로 꺼진다
PROGRESS_INTERVAL = 30    # 몇 프레임마다 진행 상황을 출력할지
UNSHARP_SIGMA = 1.2       # 언샤프 마스크 반경 (기존 9-커널 샤프닝 대체)
UNSHARP_AMOUNT = 0.8      # 선명도 강도. 0.5~1.5 권장, 2.0 넘으면 노이즈 증폭

# --- 1단계: 판서 기록 보존 ---
# 캔버스는 최신 픽셀로 계속 덮어쓰므로, 강사가 칠판을 지우면 이전 내용이 사라진다.
# 일정 간격으로 캔버스를 저장해두면 '사람이 제거된 판서'가 시간순으로 남는다.
SAVE_BOARD_HISTORY = True
HISTORY_DIR = 'board_history'
HISTORY_INTERVAL = 60     # 몇 프레임마다 판서 기록을 저장할지 (30fps면 2초)

SAVE_DEBUG_FRAMES = False # True면 마스킹 원본 프레임도 저장 (마스킹 확인용)
DEBUG_DIR = 'debug_frames'

# --- 1단계: 칠판 지우기 대응 ---
# 캔버스는 최신 픽셀로 덮어쓰므로, 마지막에 칠판을 지우면 그 장면까지 반영돼
# 애써 복구한 판서가 빈 칠판이 되어버린다. 잉크량을 계속 재다가 급감하면
# '지웠다'고 판단하고, 판서가 가장 많이 쌓였던 시점의 캔버스를 최종본으로 쓴다.
DETECT_ERASE = True
INK_CHECK_INTERVAL = 15   # 몇 프레임마다 잉크량을 잴지 (매 프레임 재면 느림)
ERASE_DROP_RATIO = 0.6    # 잉크가 최대치의 이 비율 아래로 떨어지면 지운 것으로 판단
MIN_INK_FOR_ERASE = 0.004 # 이만큼도 안 쌓였으면 판정하지 않음 (빈 칠판 오판 방지)
STOP_ON_ERASE = False     # True면 지우기 감지 시 영상 분석을 즉시 종료.
                          # 타임라인(아래)을 만들 때는 영상 끝까지 봐야 하므로 무시된다
INK_BLOCK_SIZE = 35       # 잉크 검출용 임계값 블록 크기 (홀수)
INK_C_VALUE = 12

# --- 1단계: 판서 장면 타임라인 (영상 해설용) ---
# 판서 최종본 한 장으로는 '언제' 무엇이 나왔는지 알 수 없어서, 해설을 영상의
# 알맞은 시점에 끼워 넣을 수 없다. 두 종류의 사건을 기록한다.
#   장면(scene) : 판서 한 블록(단)이 완성된 시점. 그 블록의 해설이 들어갈 자리
#   지우기(erase): 잉크가 급감한 시점. 여기서 '칠판 한 판'이 끝난다
# 선행연구의 '슬라이드 전환 시점 추출'(박동연, 2022, 4.3.2절)에 해당하는 단계다.
BUILD_TIMELINE = True
VIDEO_MODE = 'auto'   # 'auto': 사람이 보이는지로 자동 판별 | 'board': 판서형 | 'screen': 화면 교체형(애니메이션·슬라이드)
REVEAL_TOL_SEC = 2.0        # 자리가 보이고 이 시간 안에 획이 있으면 '원래 있던 내용'
                             # (슬라이드·가려졌다 드러난 판서). 넘으면 '추가된 내용'(손글씨)
ADD_GAP_SEC = 4.0            # 추가된 획 사이가 이만큼 벌어지면 다른 장면으로 나눈다
ADD_MAX_SPAN_SEC = 30.0      # 한 장면에 묶는 추가 판서의 최대 시간 폭
SCENE_DONE_PERCENTILE = 80   # 장면 획의 80%가 나타난 시각을 '완성 시각'으로 본다
                             # (100에 가까울수록 늦게 잡힌 잡음 몇 점에 끌려간다)
SCENE_MIN_NEW_AREA = 0.001   # 블록의 획이 화면의 이 비율도 안 되면 장면으로 치지 않음
                             # (판서 한 단은 0.4~0.6% 정도. 0.05%로 두면 사람 잔상
                             #  조각이 장면으로 잡혔다. 한두 단어짜리 블록은 빠질 수 있다)
# 타임라인의 지우기 판정은 '획만 남긴 잉크'로 한다 (위 MIN_INK_FOR_ERASE 와 별개)
ERASE_MIN_STROKE_INK = 0.005 # 판서 획이 화면의 0.5%는 있어야 지우기를 판정한다
ERASE_CONFIRM_CHECKS = 2     # 잉크가 떨어진 상태가 이만큼 연속돼야 지우기로 본다
ERASE_COOLDOWN_SEC = 5.0     # 지우기·화면 전환 감지 후 이 시간 동안은 또 세지 않는다
SWITCH_LOST_RATIO = 0.5      # 이번 판 획의 이 비율 이상이 사라지면 화면 전환으로 본다
                             # (전자칠판·슬라이드가 넘어가는 경우. 잉크 양은 그대로일 수 있다)
SCENE_DIR = 'scenes'       # 장면별 판서 이미지 저장 폴더
TIMELINE_FILE = 'timeline.json'

# --- 2단계: OCR 전처리 ---
# 비워두면 1단계가 만든 복구 이미지를 자동으로 쓴다.
# 지워지기 전 판서를 읽고 싶을 때만 board_history/ 안의 파일명을 직접 지정한다.
OCR_TARGET_IMAGE = ''
UPSCALE = 3.0                 # Tesseract는 글자 높이 30~40px에서 성능 최고.
                              # 손글씨는 2.0보다 3.0이 유리한 경우가 많다
AUTO_CROP = True              # (참고용) 여백 제거는 단별로 글자 마스크 기준 자동 적용
CROP_MARGIN = 20              # 잘라낼 때 남길 여백
OCR_DEBUG_DIR = 'ocr_debug'   # 단별 전처리 이미지 저장 위치

# --- 2단계: 단(column) 분리 ---
# 판서가 여러 단이면 반드시 켜야 한다. 끄면 서로 다른 단의 글자가 한 줄로 섞인다.
SPLIT_COLUMNS = True
COLUMN_MIN_GAP = 25           # 세로 빈 띠가 이 픽셀 이상이면 단 경계로 판단
COLUMN_MIN_WIDTH = 80         # 이보다 좁은 덩어리는 얼룩으로 보고 버림
COLUMN_INK_THRESHOLD = 0.02   # 세로줄의 잉크가 최대치의 이 비율을 넘으면 '글자 있음'
MANUAL_COLUMN_X = []          # 자동 검출이 실패하면 경계 x좌표를 직접 지정
                              # 예: [400, 780, 1150, 1500]  (4개 값 → 5개 단)

# --- 2단계: 글자 아닌 덩어리 제거 ---
# 화이트보드 테두리는 가로로 화면 전체를 가로지르므로, 그대로 두면 모든 x좌표에
# 잉크가 있는 셈이 되어 단 경계를 하나도 찾지 못한다. 사람, 벽, 조명 반사도 같다.
# 글자 크기를 벗어나는 덩어리를 통째로 지워서 글자만 남긴다.
CLEAN_COMPONENTS = True
COMP_MIN_AREA = 10            # 이보다 작은 점은 노이즈
COMP_MAX_WIDTH_RATIO = 0.22   # 가로가 이미지 폭의 이 비율을 넘으면 글자가 아님
COMP_MAX_HEIGHT_RATIO = 0.12  # 세로가 이미지 높이의 이 비율을 넘으면 글자가 아님
ILLUM_KERNEL = 51             # 조명 불균일 보정용 배경 추정 커널 (홀수)
MEDIAN_K = 3                  # 소금후추 노이즈 제거. 5 이상이면 획이 뭉개짐
ADAPTIVE_BLOCK_SIZE = 31      # 홀수. 글자 크기의 2~3배 (기존 15는 너무 작았음)
ADAPTIVE_C_VALUE = 10
CLAHE_CLIP = 2.0
MORPH_MODE = 'close'          # 'close'(끊긴 획 연결) | 'open'(배경 점 제거) | 'none'
MORPH_KERNEL = (2, 2)
DESKEW_ANGLE_LIMIT = 15.0     # 이 각도를 넘게 계산되면 오검출로 보고 회전 안 함

# --- 2단계: OCR 엔진 선택 ---
# 'tesseract' : 무료·오프라인. 인쇄체 전용 엔진이라 손글씨는 한계가 명확하다.
# 'easyocr'   : 무료. 딥러닝 기반이라 손글씨에 Tesseract보다 강하다.
#               pip install easyocr  (첫 실행 시 모델 자동 다운로드, 약 100MB)
# 'gemini'    : Google Gemini 비전 API. 손글씨를 잘 읽고 Flash 모델은 무료 등급이 있다.
#               환경변수 GEMINI_API_KEY 필요 (aistudio.google.com 에서 카드 없이 발급)
# 'claude'    : Claude 비전 API. 손글씨·수식·기호까지 사람 수준으로 읽는다.
#               pip install anthropic + 환경변수 ANTHROPIC_API_KEY 필요 (유료)
OCR_BACKEND = 'gemini'
OCR_FALLBACK_BACKEND = 'easyocr'   # gemini/claude 실패 시 자동으로 이걸로 재시도
EASYOCR_GPU = False           # CUDA 그래픽카드가 있으면 True (훨씬 빠름)
EASYOCR_MIN_CONF = 15         # EasyOCR은 Tesseract와 신뢰도 체계가 달라 문턱을 따로 둔다.
                              # 손글씨는 0.2~0.5(20~50%)가 흔해서 45로 자르면 다 버려진다.
EASYOCR_MAG_RATIO = 2.0       # EasyOCR 내부 확대 배율. 작은 글씨일수록 올리면 좋다
EASYOCR_TEXT_TH = 0.5         # 글자로 인정할 문턱 (낮출수록 많이 잡되 오검출도 늘어남)
EASYOCR_LOW_TEXT = 0.3        # 획이 흐린 글자를 살리는 하한

# --- 2단계: Tesseract ---
# 단마다 아래 언어를 모두 시도해 신뢰도가 가장 높은 결과를 채택한다.
# 한글 단과 영문 단이 섞여 있을 때 kor+eng 하나로 밀어붙이면 양쪽 다 나빠진다.
OCR_LANG_CANDIDATES = ['kor', 'eng', 'kor+eng']
OCR_OEM = 3
OCR_PSM = 6                   # 단을 잘라서 넣으므로 6(균일 블록)이 맞다.
                              # 단 분리를 끌 경우엔 4(다단)로 바꿀 것
OCR_MIN_CONF = 45             # 이보다 신뢰도 낮은 단어는 버림

# --- 2·4단계: Gemini API ---
# 키를 넣는 방법은 두 가지. 둘 중 아무거나 쓰면 된다.
#   (A) 아래 GEMINI_API_KEY 에 따옴표 안으로 직접 붙여넣기  ← 가장 간단
#   (B) 비워두고 환경변수 GEMINI_API_KEY 로 등록
# 코드에 직접 넣으면 파일을 공유할 때 키가 같이 노출되니, 남에게 줄 일이 있으면
# 그때는 다시 비우고 환경변수 방식으로 바꾸세요.
GEMINI_API_KEY = ''           # 예: GEMINI_API_KEY = '여기에 내 키' (공개 저장소에는 절대 넣지 말 것)

# 무료 등급은 Flash 계열만 해당된다. Pro 계열은 2026년 4월부터 유료 전용.
# 주의: 목록 조회에 나오는 모델이라고 다 쓸 수 있는 건 아니다. 구형 모델은
# 기존 사용자에게만 열려 있어서, 목록에는 보여도 호출하면 404가 난다.
# (예: gemini-2.5-flash → "no longer available to new users")
GEMINI_MODEL = 'gemini-3.6-flash'
GEMINI_API_URL = 'https://generativelanguage.googleapis.com/v1beta/models'
GEMINI_MAX_TOKENS = 16000     # 신형 모델은 내부 추론(thinking) 토큰도 이 예산에서
                              # 함께 쓰므로 넉넉해야 한다. 부족하면 응답이 중간에
                              # 잘리고 JSON이 깨진다.
GEMINI_AUTO_FALLBACK = True   # 모델 오류 시 사용 가능한 모델을 조회해 자동 재시도

# 쓸 모델의 순서. 앞에서부터 쓰고, 하루 한도에 걸리면 다음 모델로 넘어간다.
# 무료 등급 한도는 모델마다 따로 매겨지므로(모델당 하루 20번 정도) 여러 모델을
# 적어 두면 하루에 처리할 수 있는 양이 늘어난다. 품질이 좋은 모델을 앞에 둔다.
# 목록을 다 쓰면 그날은 멈추고, 다시 실행하면 남은 장면부터 이어서 한다.
# 비워 두면 GEMINI_MODEL 하나만 쓰고, 막히면 쓸 수 있는 모델을 자동으로 고른다.
GEMINI_MODELS = ['gemini-3.8-flash', 'gemini-3.7-flash', 'gemini-3.6-flash',
                 'gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-flash-lite']
GEMINI_RETRY_COUNT = 3        # 서버 혼잡(503) 시 재시도 횟수
GEMINI_RETRY_WAIT = 2         # 첫 재시도까지 대기 초. 실패할수록 2배씩 늘어난다

# --- 2-2단계: 그림·표 분석 ---
# 표와 그래프는 글자만 뽑으면 구조가 사라진다. 영역을 통째로 잘라
# 멀티모달 AI에 넘겨 '구조 보존 텍스트'와 '낭독문'을 함께 받는다.
FIGURE_BACKEND = 'gemini'     # 'gemini' | 'claude'
FIGURE_TEST_IMAGE = ''        # 그림 파일 하나만 시험할 때 경로 지정
                              # (비우면 OCR_TARGET_IMAGE 를 사용)
FIGURE_WHOLE_IMAGE = False    # True  : 검출을 건너뛰고 늘 이미지 전체를 그림으로
                              # False : 검출하고, 못 찾으면 전체를 그림으로 (권장)
                              # 'never': 검출만 하고, 못 찾으면 넘어간다
FIGURE_LINE_LENGTH = 0.25     # 이 비율 이상 긴 직선을 표의 괘선/그래프 축으로 본다
FIGURE_MIN_W_RATIO = 0.05     # 그림으로 인정할 최소 가로 비율
FIGURE_MIN_H_RATIO = 0.05     # 그림으로 인정할 최소 세로 비율
FIGURE_LINE_BALANCE = 0.35    # 가로선과 세로선의 균형. 표·그래프는 둘 다 있지만
                              # 칠판 테두리나 밑줄은 한쪽뿐이라 이 값으로 걸러진다
FIGURE_PADDING = 15           # 잘라낼 때 남길 여백
MANUAL_FIGURE_BOXES = []      # 자동 검출 실패 시 직접 지정 [(x1,y1,x2,y2), ...]
FIGURE_DEBUG_DIR = 'figure_debug'

# 근거 구분: 멀티모달 AI는 그림에 없는 내용을 배경지식으로 덧붙이는 성질이 있다.
# 그래서 낭독문을 문장 단위로 받아 observed(그림에 보이는 것)와
# inferred(모델이 덧붙인 것)로 나눠 기록한다. 검증할 지점이 어디인지 드러난다.
SPEECH_DROP_INFERRED = False  # True면 추론 문장을 낭독문에서 아예 뺀다
SPEECH_MARK_INFERRED = True   # 낭독문에서 추론 문장 앞에 안내 어구를 붙인다
SPEECH_INFERRED_PREFIX = '참고로, '   # 위 옵션이 True일 때 붙일 어구

# --- 3단계: 순서 정리 ---
HEADING_HEIGHT_RATIO = 1.25   # 평균 글자 높이의 이 배 이상이면 제목으로 간주

# --- 4단계: 설명체 + TTS ---
USE_LLM = True                # True면 LLM으로 오탈자 보정 + 설명체 변환
                              # 실패하면 자동으로 규칙 기반으로 넘어간다
LLM_PROVIDER = 'gemini'       # 'gemini'(무료 등급 있음) | 'claude'(유료)
CLAUDE_MODEL = 'claude-sonnet-5'
TTS_ENGINE = 'edge'           # 'edge'(추천, 무료 신경망 음성) | 'gtts'
TTS_VOICE = 'ko-KR-SunHiNeural'   # 남성: ko-KR-InJoonNeural
TTS_RATE = '+0%'
FINAL_MP3 = 'lecture_narration.mp3'

# --- 4-2단계: 강의 음성에 판서 해설을 끼워 넣은 mp3 ---
# 선행연구(박동연, 2022)에서 해설을 강의 음성과 겹쳐 틀 때보다 강의를 멈추고
# 해설을 들려줄 때 이해도가 1.4배 높았다. 그 '일시정지' 방식을 소리로 구현한다.
#   [강사 0~11초] → [판서 해설 1] → [강사 11~20초] → [판서 해설 2] → ...
RUN_LECTURE_AUDIO = True
LECTURE_AUDIO_MP3 = 'lecture_with_commentary.mp3'
COMMENTARY_INTRO = '판서 해설.'     # 해설 시작 알림 (선행연구: 시작·끝 표시 필요)
COMMENTARY_OUTRO = '해설 끝.'       # 비우면 말하지 않는다
COMMENTARY_GAP_SEC = 0.6           # 강사 음성과 해설 사이에 둘 쉼 (갑자기 끼어드는 느낌 완화)
SNAP_TO_PAUSE_SEC = 2.0            # 장면 시각 ±이 범위에 강사 말이 끊기는 곳이 있으면 거기에 넣는다
PAUSE_MODE = 'adaptive'            # 'adaptive': 영상마다 쉼 기준 계산 | 'fixed': 아래 고정값
PAUSE_SPEECH_DROP_DB = 28          # (adaptive) 말소리 크기보다 이만큼 작으면 쉼
PAUSE_FLOOR_MARGIN_DB = 3          # (adaptive) 쉼 기준이 바닥 소음 + 이 값보다 낮아지지 않게
PAUSE_NOISE_DB = -35               # (fixed) 이 크기보다 작은 소리를 '쉼'으로 본다
PAUSE_MIN_SEC = 0.3                # 이만큼 이어져야 쉼으로 본다
# 해설을 넣을 자리 (친구 프로그램 v3 방식을 합침)
# True 면 장면 완성 시각이 아니라 '강사가 그 판서 설명을 마친 뒤 ~ 다음 판서 설명이
# 시작되기 전'의 문장 끝 쉼에 넣는다. 강사가 그 판서를 설명하는 도중에 끼어들지 않게 한다.
# 설명 구간은 2-3단계에서 Gemini 가 표시한 문장 번호로 알고, 없으면 판서 글자와 강사
# 말을 대조해 찾는다. False 면 예전처럼 장면 완성 시각 ±SNAP_TO_PAUSE_SEC 의 쉼.
INSERT_AFTER_EXPLANATION = True
MAX_INSERT_DELAY_SEC = 20.0        # 장면 완성 뒤 이 시간보다 늦게 넣지는 않는다
SKIP_FULLY_SPOKEN_BRIEF = True     # '짧게' mp3 에서는 강사 말로 다 전달된 판서(spoken=full)의 해설을 뺀다
                                   # (구조 해설이 있는 트리·그래프는 빼지 않는다)
MATCH_COMMENTARY_LEVEL = True      # 해설 음성 크기를 강의 말소리 크기에 맞춘다
COMMENTARY_CHIME = True            # 해설 앞에 짧은 알림음 (말로 하는 '판서 해설' 알림과 함께)
TTS_FALLBACK = True                # edge-tts 가 실패하면(인터넷 문제 등) gTTS 로 대신 만든다

# --- ④ 듣는 사람에게 맞추기 ---
# 만들 mp3 종류. 기본은 해설본 하나('detailed')만 만든다.
# 'brief'를 더하면 강사가 다 설명한 판서의 해설을 뺀 짧은 본도 함께 만든다 (실험용)
COMMENTARY_LEVELS = ['detailed']
ALLOW_PARTIAL_AUDIO = False # True면 해설이 빠진 장면(한도 소진 등)이 있어도 mp3를 만든다
MP3_CHAPTERS = True         # mp3에 챕터 표시를 넣어 재생기에서 해설 단위로 건너뛸 수 있게

# --- ③ AI 결과 검증 ---
# 영상 처리로 판서 블록의 줄 수를 세서 AI가 옮겨 적은 줄 수와 대조한다.
# 글자를 읽는 게 아니라 획 덩어리의 줄을 세는 것이라 손글씨에도 정확하다.
VERIFY_LINES = True
VERIFY_RETRY = True         # 줄 수가 다르면 줄 수를 알려 주고 한 번 다시 읽힌다

# --- ② 강조 표시 ---
# 글씨를 다 쓴 뒤 그 옆·위에 나중에 그은 획(밑줄·동그라미·별표)을 찾는다.
DETECT_EMPHASIS = True
EMPHASIS_DELAY_SEC = 3.0    # 주변 글씨보다 이만큼 늦게 나타난 획만 '나중에 그은 표시'로 본다
EMPHASIS_MIN_UNDERLINE = 0.04   # 밑줄로 칠 최소 길이 (화면 너비 비율, 480p에서 약 34픽셀)
EMPHASIS_MIN_MARK = 0.02        # 표시로 칠 최소 크기 (화면 너비 비율, 480p에서 약 17픽셀)
EMPHASIS_MIN_CHANGE = 30.0      # 표시 자리의 밝기가 전후로 이만큼(0~255) 바뀌어야 새로 그은 것
                                # (시험: 실제로 그은 동그라미 116, 획 인식 깜빡임 9~12)
EMPHASIS_MERGE_SEC = 2.0    # 같은 장면에서 이 시간 안의 강조 표시는 한 번에 말한다
RECHECK_POSITIONAL = True   # 해설에 '그림을 봐야 아는 말'이나 강사 행동 표현('~를 가리키며', '~라고 적었습니다')이 있으면 한 번 다시 받는다 (Gemini 호출 추가)
SUPPLEMENT_MISSING = True   # 처음 해설에서 빠진 그림·표시만 찾아 문장을 보충한다 (묶음마다 Gemini 호출 1번 추가)

# --- ① 강사 말 활용 (RUN_TRANSCRIBE 결과가 있을 때) ---
WHISPER_MODEL = 'small'     # tiny | base | small | medium (클수록 정확, 느림)
SPOKEN_COVERAGE_BRIEF = 0.6 # 블록 판서 줄의 이 비율 이상을 강사가 말로 읽었으면 짧은 해설로
SAVE_AI_IMAGES = True       # AI 에 보낸 이미지(주황 상자 포함)를 scenes/scene_NNN_ai.png 로 남긴다
SAVE_TACTILE_IMAGES = True  # 트리·자료구조 그래프는 촉각 그래픽용 단순 그림(scene_NNN_tactile.png)도 만든다
KEEP_OLD_MP3 = True         # mp3 를 다시 만들 때 예전 것을 mp3_history/ 에 만든 시각을 붙여 남긴다
SEND_LECTURE_SPEECH = True # 장면 해설을 요청할 때 그 장면 전후의 강사 말을 함께 보낸다
SPEECH_CONTEXT_AFTER_SEC = 15.0  # 장면 완성 뒤 이 시간까지의 강사 말을 포함 (설명은 쓴 직후에 많다)
SPEECH_CONTEXT_MAX_CHARS = 700   # 장면 하나에 붙이는 강사 말의 최대 글자 수 (넘으면 앞부분을 줄인다)
DEICTIC_WORDS = ['이거', '이것', '이게', '요거', '여기', '저거', '저기', '이 부분']
DEICTIC_NOT_POINTING = ('여기서',)   # 가리키는 말이 아닌 쓰임 ('여기서는' = 이 경우에는)
DEICTIC_ATTACH_SEC = 10.0  # 지시어 뒤 이 시간 안에 해설이 있으면 거기 붙이고, 없으면 따로 넣는다


# ==========================================
# 📚 교과 맥락 (2022 개정 교육과정 중학교 과학)
# ==========================================
# [왜 넣는가]
# 같은 손글씨라도 "무엇에 관한 자료인지" 알려주면 인식률이 올라간다.
# '마이토콘드리아'를 모르는 상태에서 읽으면 '마이토콘드리마'로 읽히지만,
# 중학교 생명과학 단원임을 알면 바르게 복원된다.
# 단위와 화학식의 낭독 규칙도 교과마다 다르므로 함께 지정한다.
SUBJECT_CONTEXT_ENABLED = True
SUBJECT_GRADE = ''        # '1' | '2' | '3' | '' (비우면 세 학년 전체)
SUBJECT_UNIT = ''         # 단원을 알면 적는다. 예: '동물과 에너지'
                          # 적을수록 정확해지지만, 틀리게 적으면 오히려 방해가 된다

# 2022 개정 교육과정 중학교 과학 23개 단원
# (1학년 2025년, 2학년 2026년, 3학년 2027년부터 순차 적용)
CURRICULUM_UNITS = {
    '1': ['과학과 인류의 지속가능한 삶', '생물의 구성과 다양성', '열',
          '물질의 상태 변화', '힘의 작용', '기체의 성질', '태양계'],
    '2': ['물질의 특성', '지권의 변화', '빛과 파동', '물질의 구성',
          '식물과 에너지', '동물과 에너지', '전기와 자기', '별과 우주'],
    '3': ['화학 반응의 규칙성', '날씨와 기후변화', '수권과 해수의 순환',
          '운동과 에너지', '자극과 반응', '생식과 유전',
          '재해·재난과 안전', '과학과 나의 미래'],
}

# 중학교 과학에서 자주 나오는 기호의 낭독 규칙.
# TTS는 기호를 소리로 바꾸지 못하므로 미리 말로 풀어 쓰게 한다.
SCIENCE_READING_RULES = """과학 기호 낭독 규칙:
- 단위는 우리말로 풀어 읽습니다.
  m/s → "초속 몇 미터" 또는 "미터 매 초", m/s² → "미터 매 초 제곱"
  ℃ → "섭씨 몇 도", g/cm³ → "세제곱센티미터당 몇 그램"
  N → "뉴턴", J → "줄", W → "와트", Pa → "파스칼",
  A → "암페어", V → "볼트", Ω → "옴", Hz → "헤르츠"
- 화학식은 원소 기호를 하나씩 읽고, 아래첨자는 숫자로 읽습니다.
  H₂O → "에이치 투 오", CO₂ → "씨오 투", NaCl → "엔에이 씨엘"
  널리 쓰이는 이름이 있으면 괄호 없이 덧붙입니다. ("에이치 투 오, 물")
- 화학 반응식은 계수를 먼저 읽고 화살표는 "생성된다"로 읽습니다.
  2H₂ + O₂ → 2H₂O → "이 에이치 투 더하기 오 투가 이 에이치 투 오를 생성한다"
- 그리스 문자: Δ "델타", θ "세타", λ "람다", μ "마이크로"
- 지수는 "제곱", "세제곱"으로 읽습니다."""

# 교육과정이 바뀌면서 용어가 달라진 것들. OCR 보정에 쓰인다.
CURRICULUM_TERMS = """용어 주의:
- 2022 개정 교육과정에서 '미토콘드리아'는 '마이토콘드리아'로 표기합니다.
- '온대 저기압'은 '중위도 저기압'으로 표기합니다."""


def subject_context():
    """프롬프트에 덧붙일 교과 맥락 문단을 만든다"""
    if not SUBJECT_CONTEXT_ENABLED:
        return ''

    if SUBJECT_GRADE in CURRICULUM_UNITS:
        units = CURRICULUM_UNITS[SUBJECT_GRADE]
        scope = f"중학교 {SUBJECT_GRADE}학년 과학"
    else:
        units = sum(CURRICULUM_UNITS.values(), [])
        scope = "중학교 과학(1~3학년군)"

    lines = [f"\n--- 교과 맥락 ---",
             f"이 자료는 2022 개정 교육과정 {scope} 강의에서 가져온 것입니다."]

    if SUBJECT_UNIT:
        lines.append(f"단원은 '{SUBJECT_UNIT}'입니다.")
    else:
        lines.append("다루는 단원은 다음 중 하나입니다: " + ", ".join(units))

    lines.append("중학교 수준을 벗어나는 심화 개념을 끌어들이지 마세요. "
                 "교과서에 나오는 용어로 읽고 설명하세요.")
    lines.append("")
    lines.append(SCIENCE_READING_RULES)
    lines.append("")
    lines.append(CURRICULUM_TERMS)
    return "\n".join(lines)


def with_subject(prompt):
    """프롬프트 끝에 교과 맥락을 덧붙인다"""
    ctx = subject_context()
    return prompt + ctx if ctx else prompt


# ==========================================
# ⚙️ 자동화: 설정 파일 · 명령줄 · 입력 폴더
# ==========================================
# [왜 필요한가]
# 샘플마다 소스를 고쳐 넣으면 자동화가 아니다. 코드·설정·입력을 분리한다.
#
#   코드   이 파일              — 다시 건드리지 않는다
#   설정   board_config.json   — 키, 모델, 단계 스위치
#   입력   input/ 폴더          — 파일을 넣기만 한다
#
# 우선순위는 명령줄 > 설정 파일 > 이 파일의 상수.
# 뒤에서 덮어쓰는 쪽이 이기므로, 급할 때는 명령줄로 그때만 바꿀 수 있다.

INPUT_DIR = ''            # 이 폴더의 영상·이미지를 전부 처리한다 (비우면 사용 안 함)
SKIP_DONE = True          # 이미 끝낸 항목은 건너뛴다. 파일을 추가하고 다시 돌리면 된다
DONE_MARKER = '_done.txt'  # 완료 표시 파일 이름

VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.wmv', '.m4v')
IMAGE_INPUT_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def same_video(a, b):
    """
    두 영상 경로가 같은 파일인지. 역슬래시와 슬래시, 상대·절대 경로처럼 표기만
    다른 경우도 같다고 본다.
    """
    if not a or not b:
        return False
    norm = lambda p: os.path.normcase(os.path.abspath(os.path.normpath(str(p))))
    return norm(a) == norm(b)


def item_stem(path):
    """파일 경로에서 폴더 이름으로 쓸 이름만 뽑는다"""
    return os.path.splitext(os.path.basename(path))[0]

_CFG_PATH = os.environ.get('BOARD_CONFIG') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'board_config.json')


def apply_config(path):
    """
    설정 파일의 값으로 위 상수들을 덮어쓴다.

    이렇게 두면 프로그램 파일을 새로 받아도 경로와 키를 다시 적지 않아도 되고,
    API 키가 소스에 남지 않으므로 이 파일은 그대로 제출해도 안전하다.
    """
    if not os.path.exists(path):
        return {}
    try:
        # utf-8-sig: 윈도우 메모장 등이 붙이는 BOM이 있어도 읽힌다
        with open(path, encoding='utf-8-sig') as f:
            cfg = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"⚠️ 설정 파일을 읽을 수 없습니다 ({e}). 소스의 설정으로 진행합니다.")
        return {}

    g = globals()
    unknown = []
    for key, value in cfg.items():
        if key.startswith('_'):
            continue
        if key in g:
            g[key] = value
        else:
            unknown.append(key)
    if unknown:
        print(f"⚠️ 설정 파일에 모르는 항목이 있어 무시합니다: {', '.join(unknown)}")
    return cfg


_cfg = apply_config(_CFG_PATH)
if _cfg and not os.environ.get('BOARD_BATCH_CHILD'):
    print(f"⚙️ 설정을 {os.path.basename(_CFG_PATH)} 에서 읽었습니다 "
          f"({len(_cfg)}개 항목)")

# Gemini 연결 모듈에 설정을 넘긴다 (설정 파일로 바뀐 값까지 반영된 뒤에)
gemini_client.configure(
    GEMINI_API_KEY=GEMINI_API_KEY, GEMINI_API_URL=GEMINI_API_URL,
    GEMINI_MODEL=GEMINI_MODEL, GEMINI_MODELS=GEMINI_MODELS,
    GEMINI_MAX_TOKENS=GEMINI_MAX_TOKENS, GEMINI_AUTO_FALLBACK=GEMINI_AUTO_FALLBACK,
    GEMINI_RETRY_COUNT=GEMINI_RETRY_COUNT, GEMINI_RETRY_WAIT=GEMINI_RETRY_WAIT)


def parse_args():
    """
    명령줄 인자를 읽는다. 없으면 아무것도 바꾸지 않는다.

      python board_pipeline.py a.mp4 b.jpg     ← 이 두 개만 처리
      python board_pipeline.py --input-dir input   ← 폴더 전체
      python board_pipeline.py --force         ← 이미 끝낸 것도 다시
    """
    import argparse
    p = argparse.ArgumentParser(
        description='강의 판서를 읽어 설명 음성으로 바꾼다',
        add_help=True)
    p.add_argument('inputs', nargs='*',
                   help='처리할 영상 또는 이미지 파일')
    p.add_argument('--input-dir', default=None,
                   help='이 폴더의 영상·이미지를 전부 처리')
    p.add_argument('--output', default=None, help='산출물 상위 폴더')
    p.add_argument('--force', action='store_true',
                   help='이미 끝낸 항목도 다시 처리')
    p.add_argument('--only', default=None,
                   choices=['board', 'ocr', 'figure', 'scenes', 'transcribe',
                            'notes', 'tts', 'audio'],
                   help='한 단계만 실행')
    try:
        return p.parse_args()
    except SystemExit:
        raise


def collect_inputs(folder):
    """
    폴더에서 처리할 파일을 모은다. 하위 폴더는 보지 않는다.

    산출물 폴더를 입력으로 다시 집어넣는 사고를 막기 위해
    OUTPUT_ROOT 아래는 건너뛴다.
    """
    if not os.path.isdir(folder):
        print(f"⚠️ 입력 폴더가 없습니다: {folder}")
        return []

    exts = VIDEO_EXTS + IMAGE_INPUT_EXTS
    out_abs = os.path.abspath(OUTPUT_ROOT)
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() not in exts:
            continue
        if os.path.abspath(path).startswith(out_abs):
            continue
        found.append(path)
    return found


def is_done(item):
    """완료 표시 파일이 있으면 이미 처리된 항목이다."""
    return os.path.exists(os.path.join(OUTPUT_ROOT, item_stem(item),
                                       DONE_MARKER))


def apply_only(name):
    """--only 옵션: 지정한 단계 하나만 켠다"""
    global RUN_STAGE1, RUN_STAGE2, RUN_FIGURE, RUN_SCENES, RUN_TRANSCRIBE
    global RUN_STAGE3, RUN_STAGE4, RUN_LECTURE_AUDIO
    RUN_STAGE1 = name == 'board'
    RUN_STAGE2 = name == 'ocr'
    RUN_FIGURE = name == 'figure'
    RUN_SCENES = name == 'scenes'
    RUN_TRANSCRIBE = name == 'transcribe'
    RUN_STAGE3 = name == 'notes'
    RUN_STAGE4 = name == 'tts'
    RUN_LECTURE_AUDIO = name == 'audio'


# --- 명령줄이 설정 파일을 덮어쓴다 (자식 프로세스는 부모가 넘긴 값을 쓴다) ---
_force = False
_only = os.environ.get('BOARD_ONLY') or None    # 일괄 처리의 자식 프로세스용
if not os.environ.get('BOARD_BATCH_CHILD'):
    _args = parse_args()
    _force = _args.force
    if _args.output:
        OUTPUT_ROOT = _args.output
    if _args.input_dir:
        INPUT_DIR = _args.input_dir
    if _args.inputs:
        BATCH_INPUTS = _args.inputs
    _only = _args.only

    # 입력 폴더가 지정됐고 처리 목록이 비어 있으면 폴더에서 모은다
    if INPUT_DIR and not BATCH_INPUTS:
        BATCH_INPUTS = collect_inputs(INPUT_DIR)
        print(f"📁 '{INPUT_DIR}' 에서 {len(BATCH_INPUTS)}개 파일을 찾았습니다")

    # 이미 끝낸 항목 걸러내기
    # --only 로 단계를 지정하면 그 단계를 다시 돌리겠다는 뜻이므로 완료 표시를 보지 않는다
    if BATCH_INPUTS and SKIP_DONE and not _force and not _only:
        before = len(BATCH_INPUTS)
        BATCH_INPUTS = [it for it in BATCH_INPUTS if not is_done(it)]
        skipped = before - len(BATCH_INPUTS)
        if skipped:
            print(f"⏭️ 이미 끝낸 {skipped}개를 건너뜁니다 "
                  f"(다시 하려면 --force)")
        if not BATCH_INPUTS:
            print("✅ 처리할 새 항목이 없습니다.")
            raise SystemExit(0)


# ==========================================
# 📦 처리 대상 결정 및 출력 폴더 준비
# ==========================================
# [왜 폴더를 나누는가]
# 산출물 이름(notes.md, figures.md, mp3 ...)이 고정이라 여러 입력을 연달아
# 돌리면 뒤엣것이 앞엣것을 덮어쓴다. 입력마다 전용 폴더를 만들어 분리한다.
#
# [일괄 처리 방식]
# BATCH_INPUTS 에 여러 건이 있으면 자기 자신을 입력 하나씩 다시 실행한다.
# 한 프로세스에서 반복문으로 돌리면 앞 입력의 변수(캔버스, 인식 결과)가
# 뒤 입력에 섞일 위험이 있는데, 프로세스를 나누면 그 걱정이 없다.
if BATCH_INPUTS and not os.environ.get('BOARD_BATCH_CHILD'):
    import subprocess
    import sys

    print(f"📦 일괄 처리를 시작합니다. 총 {len(BATCH_INPUTS)}건")
    log, failed = [], []
    batch_started = time.time()

    for idx, item in enumerate(BATCH_INPUTS, 1):
        print("\n" + "=" * 64)
        print(f"[{idx}/{len(BATCH_INPUTS)}] {item}")
        print("=" * 64)
        started = time.time()

        # 자식도 같은 설정 파일을 읽게 경로를 넘긴다
        # --only 도 넘긴다 (예전에는 자식에게 전달되지 않아 모든 단계가 돌았다)
        child_env = dict(os.environ,
                         BOARD_BATCH_CHILD='1', BOARD_BATCH_ITEM=str(item),
                         BOARD_CONFIG=_CFG_PATH, BOARD_OUTPUT_ROOT=OUTPUT_ROOT,
                         BOARD_ONLY=_only or '')
        result = subprocess.run([sys.executable, os.path.abspath(__file__)],
                                env=child_env)
        took = time.time() - started

        ok = result.returncode == 0
        log.append({'input': str(item), 'stem': item_stem(item), 'ok': ok,
                    'seconds': round(took, 1), 'code': result.returncode,
                    'at': time.strftime('%Y-%m-%d %H:%M:%S')})
        if result.returncode == 3:
            failed.append(item)
            print(f"⏸️ '{item}' 은 해설을 못 받은 장면이 남았습니다 (한도·연결 문제 등). "
                  "다시 실행하면 이어서 합니다.")
        elif not ok:
            failed.append(item)
            print(f"⚠️ '{item}' 처리 중 오류가 났지만 다음 항목을 계속 진행합니다.")

    # 무엇이 언제 어떻게 끝났는지 남긴다. 다음 실행에서 참고한다.
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    log_path = os.path.join(OUTPUT_ROOT, '_batch_log.json')
    history = []
    if os.path.exists(log_path):
        try:
            with open(log_path, encoding='utf-8') as f:
                history = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            history = []
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(history + log, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 64)
    print(f"🏁 일괄 처리 완료 — 성공 {len(BATCH_INPUTS) - len(failed)}건, "
          f"실패 {len(failed)}건 "
          f"(총 {(time.time() - batch_started) / 60:.1f}분)")
    if failed:
        print("   실패 목록: " + ", ".join(str(f) for f in failed))
        print("   실패한 것만 다시 하려면 그대로 다시 실행하세요 "
              "(성공한 것은 건너뜁니다)")
    print(f"   결과: '{OUTPUT_ROOT}/' 아래 항목별 폴더")
    print(f"   기록: {log_path}")
    raise SystemExit(0)


# 자식 프로세스로 실행된 경우, 넘겨받은 입력 하나만 처리한다
_batch_item = os.environ.get('BOARD_BATCH_ITEM')
if _batch_item:
    if os.path.splitext(_batch_item)[1].lower() in VIDEO_EXTS:
        VIDEO_PATH = _batch_item
        RUN_STAGE1 = True
    else:
        # 이미지가 들어오면 영상 단계를 건너뛰고 그 이미지를 대상으로 삼는다
        OCR_TARGET_IMAGE = _batch_item
        FIGURE_TEST_IMAGE = _batch_item
        RUN_STAGE1 = False

# 입력 종류: 영상이면 영상 경로, 판서 사진이면 이미지 경로로 처리한다
if _batch_item:
    _input_kind = 'video' if os.path.splitext(_batch_item)[1].lower() in VIDEO_EXTS else 'image'
else:
    _input_kind = 'image' if (FIGURE_TEST_IMAGE or OCR_TARGET_IMAGE) else 'video'

# 폴더 이름의 기준이 되는 입력 파일
if PIPELINE_MODE == 'auto' and not _only:
    _source = _batch_item or (VIDEO_PATH if _input_kind == 'video'
                              else (FIGURE_TEST_IMAGE or OCR_TARGET_IMAGE))
else:
    _source = (_batch_item or (VIDEO_PATH if RUN_STAGE1 else
                               (FIGURE_TEST_IMAGE or OCR_TARGET_IMAGE or VIDEO_PATH)))
ITEM_NAME = ITEM_NAME or item_stem(_source)
OUTPUT_ROOT = os.environ.get('BOARD_OUTPUT_ROOT') or OUTPUT_ROOT
OUT_DIR = os.path.join(OUTPUT_ROOT, ITEM_NAME)
os.makedirs(OUT_DIR, exist_ok=True)


def out(name):
    """산출물 경로를 항목 폴더 아래로 돌린다"""
    return os.path.join(OUT_DIR, name)


# ---------- 판서 장면 타임라인 ----------
def fmt_time(sec):
    """초 → '분:초' 문자열"""
    m, s = divmod(int(round(sec)), 60)
    return f"{m:02d}:{s:02d}"


# 산출물 경로를 전부 항목 폴더 기준으로 다시 잡는다
HISTORY_DIR = out(HISTORY_DIR)
DEBUG_DIR = out(DEBUG_DIR)
OCR_DEBUG_DIR = out(OCR_DEBUG_DIR)
FIGURE_DEBUG_DIR = out(FIGURE_DEBUG_DIR)
SCENE_DIR = out(SCENE_DIR)
TIMELINE_PATH = out(TIMELINE_FILE)
RESTORED_IMAGE = out('restored_background_final.png')
OCR_TARGET_IMAGE = OCR_TARGET_IMAGE or RESTORED_IMAGE
FINAL_MP3 = out(FINAL_MP3)

print(f"📂 처리 대상: {_source}")
print(f"   산출물 폴더: {OUT_DIR}/")

# --- 처리 경로 정하기 ---
if _only:
    apply_only(_only)
    print(f"   단계: --only {_only}")
    # 한 단계를 다시 돌리면 그 뒤 단계의 결과는 낡은 것이 된다. 예전 완료 표시를
    # 지워서, 다음 일괄 실행 때 이 항목을 건너뛰지 않고 나머지 단계를 다시 하게 한다
    if os.path.exists(os.path.join(OUT_DIR, DONE_MARKER)):
        os.remove(os.path.join(OUT_DIR, DONE_MARKER))
        print("   🧹 결과가 바뀌므로 예전 완료 표시를 지웠습니다 (다음 실행 때 나머지 단계를 다시 함)")
elif PIPELINE_MODE == 'auto':
    if _input_kind == 'video':
        # 1단계는 오래 걸리므로(1분 영상에 약 12분) 같은 영상의 타임라인이 있으면 재사용한다
        _reuse_tl = False
        if os.path.exists(TIMELINE_PATH):
            try:
                with open(TIMELINE_PATH, encoding='utf-8') as _f:
                    _reuse_tl = same_video(json.load(_f).get('video'), VIDEO_PATH)
            except (json.JSONDecodeError, UnicodeDecodeError):
                _reuse_tl = False
        RUN_STAGE1 = not _reuse_tl
        RUN_SCENES = RUN_TRANSCRIBE = RUN_LECTURE_AUDIO = True
        RUN_STAGE2 = RUN_FIGURE = RUN_STAGE3 = RUN_STAGE4 = False
        print("   경로: 영상 (1단계 → 2-3 장면 해설 → 2-4 받아쓰기 → 4-2 해설 mp3)")
        if _reuse_tl:
            print("   ♻️ 이 영상의 타임라인이 있어 1단계를 건너뜁니다 "
                  "(다시 만들려면 --only board 또는 timeline.json 삭제)")
    else:
        RUN_STAGE1 = RUN_SCENES = RUN_TRANSCRIBE = RUN_LECTURE_AUDIO = False
        RUN_STAGE2 = RUN_FIGURE = RUN_STAGE3 = RUN_STAGE4 = True
        print("   경로: 판서 사진 (2 글자 인식 → 2-2 그림 해설 → 3 노트 → 4 음성)")
else:
    print("   경로: 직접 지정 (PIPELINE_MODE = 'custom', RUN_* 설정대로)")


# ==========================================
# 0단계: 입력 영상 검사
# ==========================================
# 몇 시간 돌린 뒤에야 '소리가 없다', '영상이 깨졌다'를 알게 되는 일을 막는다.
# ffmpeg 로 길이·영상 트랙·소리 트랙을 읽고, 첫 화면을 실제로 열어 본다.
if _input_kind == 'video' and (RUN_STAGE1 or RUN_TRANSCRIBE or RUN_LECTURE_AUDIO):
    print("\n🔎 [0단계] 입력 영상을 검사합니다...")
    _problems = []
    if not os.path.exists(VIDEO_PATH) or os.path.getsize(VIDEO_PATH) == 0:
        _problems.append("파일이 없거나 비어 있습니다")
        _probe = {}
    else:
        _probe = probe_media(VIDEO_PATH)
        if not _probe['duration'] or _probe['duration'] < 1:
            _problems.append("영상 길이를 읽을 수 없습니다 (파일이 깨졌을 수 있음)")
        if not _probe['video']:
            _problems.append("영상(화면) 트랙이 없습니다")
        else:
            _cap = cv2.VideoCapture(VIDEO_PATH)
            _ok, _ = _cap.read()
            _cap.release()
            if not _ok:
                _problems.append("첫 화면을 열 수 없습니다 (지원하지 않는 코덱일 수 있음)")
    if _problems:
        for _p in _problems:
            print(f"   ❌ {_p}")
        print("   입력 파일을 확인한 뒤 다시 실행하세요.")
        raise SystemExit(1)
    _d = _probe['duration']
    print(f"   ✅ 길이 {int(_d // 60)}분 {_d % 60:.0f}초, 화면: {_probe['video']}")
    if _probe['audio']:
        print(f"   ✅ 소리: {_probe['audio']}")
    else:
        # 소리가 없으면 '강의 소리 + 해설' mp3 를 만들 수 없다. 판서 해설 파일만 만든다
        print("   ⚠️ 소리 트랙이 없습니다 → 받아쓰기와 mp3 합성을 건너뛰고 판서 해설만 만듭니다")
        RUN_TRANSCRIBE = RUN_LECTURE_AUDIO = False


# ==========================================
# 단계 실행 — 단계마다 파일이 따로 있다
# ==========================================
#   board_tracker.py    1단계   영상에서 판서 추출, 장면 타임라인 (화면 교체형은 screen_mode.py)
#   photo_pipeline.py   2~4단계 판서 사진 처리 (글자 인식, 그림 해설, 노트, 음성)
#   transcribe.py       2-4단계 강사 음성 받아쓰기
#   scene_commentary.py 2-3단계 장면별 해설 (Gemini)
#   lecture_audio.py    4-2단계 강의 음성 + 해설 mp3
# 위에서 정한 설정을 ctx 에 넘긴 뒤 단계 모듈을 불러온다 (모듈은 불러올 때 ctx 에서 설정을 읽는다)
import ctx  # noqa: E402
ctx.share(globals())
import board_tracker  # noqa: E402
import photo_pipeline  # noqa: E402
import transcribe  # noqa: E402
import scene_commentary  # noqa: E402
import lecture_audio  # noqa: E402

if RUN_STAGE1:
    board_tracker.run()
if RUN_STAGE2 or RUN_FIGURE or RUN_STAGE3 or RUN_STAGE4:
    photo_pipeline.run()
if RUN_TRANSCRIBE:
    transcribe.run()
if RUN_SCENES:
    scene_commentary.run()
if RUN_LECTURE_AUDIO:
    lecture_audio.run()
SCENES_MISSING = scene_commentary.SCENES_MISSING


# 끝까지 왔다는 표시를 남긴다. 다음 실행에서 이 항목을 건너뛰는 근거가 된다.
# 중간에 오류로 멈추면 이 줄에 닿지 않으므로 표시가 생기지 않고,
# 다시 실행하면 그 항목만 재처리된다.
# 해설이 빠진 장면이 있으면(한도 소진 등) 완료로 치지 않는다. 그래야 다음 일괄
# 실행 때 이 영상을 건너뛰지 않고 남은 장면부터 이어서 한다.
if SCENES_MISSING:
    print(f"\n⏸️ 미완료: 장면 {len(SCENES_MISSING)}개의 해설이 남아 완료 표시를 남기지 않습니다.")
    print("\n🏁 이번 실행을 마칩니다. 같은 명령으로 다시 실행하면 이어서 합니다.")
    raise SystemExit(3)
# --only 로 일부 단계만 돌렸으면 완료가 아니다. 표시를 남기면 다음 일괄 실행 때
# 나머지 단계가 남았는데도 이 영상을 건너뛴다
if _only:
    print(f"\n🏁 --only {_only} 실행을 마칩니다 (일부 단계만 돌렸으므로 완료 표시는 남기지 않음).")
    raise SystemExit(0)
try:
    with open(out(DONE_MARKER), 'w', encoding='utf-8') as _f:
        _f.write(f"입력: {_source}\n")
        _f.write(f"완료: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        _f.write(f"단계: stage1={RUN_STAGE1} stage2={RUN_STAGE2} "
                 f"figure={RUN_FIGURE} scenes={RUN_SCENES} stage3={RUN_STAGE3} "
                 f"stage4={RUN_STAGE4} audio={RUN_LECTURE_AUDIO}\n")
        if RUN_STAGE2:
            _f.write(f"OCR 엔진: {OCR_BACKEND}\n")
except OSError as _e:
    print(f"⚠️ 완료 표시를 남기지 못했습니다: {_e}")

print("\n🏁 모든 작업이 종료되었습니다.")