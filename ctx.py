"""
단계 모듈들이 함께 쓰는 설정·도우미 이름 모음.

board_pipeline.py 가 설정 파일·명령줄·입력에 따라 설정을 모두 정한 뒤 share() 로 채운다.
단계 모듈(board_tracker.py 등)은 그 뒤에 불러와지며 'from ctx import ...' 로 값을 읽는다.
"""


def share(namespace):
    """board_pipeline.py 의 전역 이름(설정, 경로, 도우미 함수)을 이 모듈에 담는다."""
    globals().update({k: v for k, v in namespace.items() if not k.startswith('__')})
