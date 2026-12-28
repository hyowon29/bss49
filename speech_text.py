"""
소리 내어 읽을 해설 문장 다듬기와 검사.

- strip_unreadable, clean_for_tts : 낭독에 맞지 않는 기호 정리
- spoken_ref, content_phrase : 판서를 '적힌 글자'로 부르는 이름 만들기
- positional_refs : '첫 번째 줄', '그림과 같은'처럼 그림을 봐야 아는 말 찾기
"""
import re


def strip_unreadable(text):
    """
    TTS가 소리 내어 읽을 수 없는 기호를 지운다.
    괄호나 별표를 그대로 두면 "별표", "괄호" 라고 발음되거나
    엉뚱하게 끊어 읽는다.
    """
    text = re.sub(r'[*_`~|#<>\[\]{}☆★※•·]', ' ', text)
    text = re.sub(r'[→⇒←↔]', ' 에서 ', text)
    text = spoken_punct(text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


_LATEX_SYMBOLS = {
    r'\pi': 'π', r'\theta': 'θ', r'\alpha': 'α', r'\beta': 'β', r'\Delta': 'Δ', r'\infty': '∞',
    r'\times': '×', r'\cdot': '·', r'\div': '÷', r'\pm': '±', r'\leq': '≤', r'\geq': '≥',
    r'\le': '≤', r'\ge': '≥', r'\neq': '≠', r'\approx': '≈', r'\to': '→', r'\rightarrow': '→',
    r'\int': '∫', r'\sum': 'Σ', r'\ln': 'ln', r'\log': 'log', r'\sin': 'sin', r'\cos': 'cos',
    r'\tan': 'tan', r'\arcsin': 'arcsin', r'\arccos': 'arccos', r'\arctan': 'arctan',
}


def latex_to_text(s):
    """
    LaTeX 수식을 화면낭독기가 읽을 수 있는 기호 글로 바꾼다.
    ('$$\\int_{0}^{1} \\arcsin x \\, dx$$' → '∫[0→1] arcsin x dx')
    완전한 변환기는 아니고, 판서에 자주 나오는 꼴만 다룬다.
    """
    s = re.sub(r'\$\$?|\\\(|\\\)|\\\[|\\\]', '', s)
    s = re.sub(r'\\left|\\right|\\,|\\;|\\!|\\quad', ' ', s)
    s = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r'\1', s)   # 분수 안의 글자도 풀리도록 먼저
    for _ in range(3):   # 중첩된 분수·루트를 몇 겹까지 푼다
        s = re.sub(r'\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1)/(\2)', s)
        s = re.sub(r'\\sqrt\{([^{}]*)\}', r'√(\1)', s)
    s = re.sub(r'\\int_\{?([^{}\s^]*)\}?\^\{?([^{}\s]*)\}?', r'∫[\1→\2]', s)
    for k in sorted(_LATEX_SYMBOLS, key=len, reverse=True):
        s = re.sub(re.escape(k) + r'(?![A-Za-z])', _LATEX_SYMBOLS[k], s)
    s = re.sub(r'\^\{?2\}?', '²', s)
    s = re.sub(r'\^\{([^{}]*)\}', r'^(\1)', s)
    s = re.sub(r'_\{([^{}]*)\}', r'_\1', s)
    s = re.sub(r'\\(?:bar|overline)\{?(\w)\}?', '\\1\u0304', s)   # \bar{v} → v̄
    s = re.sub(r'\((\w)\)/\((\w+)\)', r'\1/\2', s)          # (π)/(2) → π/2
    s = re.sub(r'\)/\((\w+)\)', r')/\1', s)                 # (a + b)/(2) → (a + b)/2
    s = s.replace('{', '').replace('}', '')
    return re.sub(r'[ \t]+', ' ', s).strip()


def plain_text(md):
    """
    마크다운 → 화면낭독·점자 변환용 일반 글.
    표는 칸을 ' / ' 로 잇고, 제목·목록·강조 기호와 표 구분선은 뺀다.
    (수식 기호 = + / ∫ 등은 판서 내용이므로 남긴다)
    """
    lines = []
    for ln in str(md or '').splitlines():
        s = ln.strip()
        if not s or re.fullmatch(r'\|?[\s:\-|]+\|?', s):      # 빈 줄, 표 구분선
            continue
        if s.startswith('|'):
            s = ' / '.join(c.strip() for c in s.strip('|').split('|'))
        s = re.sub(r'^#+\s*', '', s)
        s = re.sub(r'^[-*•]\s+', '', s)
        s = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', s)              # 그림 링크
        s = re.sub(r'(\*\*|__|`)', '', s)
        if '\\' in s or '$' in s:
            s = latex_to_text(s)
        if s.strip():
            lines.append(s.strip())
    return '\n'.join(lines)


# 문장부호를 이름으로 읽은 것 ("볼까요 물음표, 댓글로") → 실제 부호로 되돌린다.
# 낱말 바로 뒤에 홀로 놓인 경우만 고친다. "물음표입니다", "물음표가 있습니다"처럼
# 문장 속에서 부호를 설명하는 말은 그대로 둔다.
_PUNCT_NAMES = {'쉼표': ',', '물음표': '?', '느낌표': '!', '마침표': '.'}


def spoken_punct(text):
    """'어떤 역함수든 쉼표, 그림 한 장이면' → '어떤 역함수든, 그림 한 장이면'"""
    for name, mark in _PUNCT_NAMES.items():
        text = re.sub(rf'(?<=[가-힣A-Za-z0-9])\s+{name}\s*[,.]?(?=\s|$)', mark, text)
    return text


# 모양을 둘 이상 합쳐 말할 때: (앞 모양, 마지막 모양)
EMPHASIS_VERB = {'밑줄': ('밑줄을 긋고', '밑줄을 그었습니다'),
                 '동그라미': ('동그라미를 치고', '동그라미를 쳤습니다'),
                 '표시': ('표시를 하고', '표시를 했습니다')}


def emphasis_verb(shapes):
    """['밑줄', '동그라미'] → '밑줄을 긋고 동그라미를 쳤습니다'"""
    parts = [EMPHASIS_VERB.get(s, EMPHASIS_VERB['표시']) for s in shapes]
    return ' '.join([p[0] for p in parts[:-1]] + [parts[-1][1]])


def spoken_label(block):
    """장면을 부를 짧은 이름. AI가 준 label(2~6단어)이 있으면 그것을 쓴다."""
    lab = strip_unreadable(block.get('label') or '').strip()
    return lab if lab and len(lab) <= 20 else None


def _josa(word, with_final, without_final):
    """받침 유무에 맞는 조사 ('힘 일정' → '이라고', '버스' → '라고')"""
    ch = word.strip()[-1:] if word.strip() else ''
    if '가' <= ch <= '힣':
        return with_final if (ord(ch) - 0xAC00) % 28 else without_final
    return with_final


def content_phrase(block, limit=18):
    """
    해설해 둔 구조 텍스트(structured)에서 판서를 부를 짧은 글귀를 뽑는다.
    '[ 힘 일정 ]' → '힘 일정', 표 머리글 '정지해 있는 물체 (정지 상태를…)' → '정지해 있는 물체'.
    제목('네모 상자 속 힘 일정 개념 요소')은 생김새를 묘사한 말이라 듣기에 어색하므로,
    판서에 실제로 적힌 글자를 우선한다.
    """
    for raw in str(block.get('structured') or '').splitlines():
        s = raw.strip()
        if not s or s.endswith(':') or set(s) <= set('|-: '):
            continue
        s = s.split('|')[1] if s.startswith('|') and s.count('|') >= 2 else s
        s = re.sub(r'\([^)]*\)', '', s)                         # 괄호 속 덧말
        s = re.sub(r'^[#*\-•>\s!]+|[\[\]!↓↑→←*_`]', ' ', s)     # 마크다운·화살표
        s = re.sub(r'^\s*(\d+\.|[①-⑳]|\(\d+\)|예\))\s*', '', s)   # 번호 머리
        s = strip_unreadable(re.sub(r'\s+', ' ', s)).strip(' .,:')
        if not re.search(r'[가-힣A-Za-z0-9]', s):
            continue
        if len(s) > limit:                                     # 낱말 경계에서 자른다
            s = s[:limit].rsplit(' ', 1)[0] if ' ' in s[:limit] else s[:limit]
        return s
    return None


def spoken_ref(block):
    """
    판서 블록을 말로 부르는 이름 (지시어·강조 표시 해설용).
    '화면 오른쪽 위'나 '두 번째 줄'은 볼 수 없는 사람에게 뜻이 없어서,
    적힌 글자로 부른다: 짧은 이름 → 적힌 글귀 → 장면 제목 순.
    """
    lab = spoken_label(block)
    if lab:
        return lab
    ph = content_phrase(block)
    if ph:
        if block.get('kind') in ('graph', 'image'):
            return ph
        return f"'{ph}'{_josa(ph, '이라고', '라고')} 적힌 판서"
    return strip_unreadable(block.get('title') or '판서')


# 해설 본문에서 볼 수 없는 사람에게 뜻이 없는 '가리키는 말'을 찾는다.
# '첫째, 카리나'처럼 내용이 바로 뒤따르는 나열은 괜찮으므로 줄·칸 등이 붙은 경우만 잡는다
POSITIONAL_RE = re.compile(
    r'(?:첫|두|세|네|다섯|여섯|일곱|여덟|아홉|열|\d+)\s*(?:번째|째)\s*(?:줄|칸|행|열|항목|단|칸에|부분)'
    r'|(?:여기|이쪽|저쪽|저기)(?:에|는|가|를|의|서|\b)'
    # 표를 칸 위치로 부르는 말 ('왼쪽 열 머리글', '가운데 칸'). 머리글 이름으로 불러야 한다
    r'|(?:왼쪽|오른쪽|가운데|맨\s*위|맨\s*아래)\s*(?:열|칸|행)(?!\s*(?:로|으로)\s*(?:이동|가))'
    r'|(?:가로|세로)\s*(?:\d+|한|두|세|네|다섯|여섯)\s*(?:칸|줄)'
    r'|(?:기존|앞의|이전|원래)\s*판서\s*(?:의\s*)?(?:위|아래|왼|오른)쪽'
    # 기준 0: 그림을 봐야 아는 말 ('그림과 같은 사각형'은 듣는 사람에게 정보가 없다)
    r'|(?:그림|사진|도형|이미지)\s*(?:과|와)\s*같(?:은|이)|(?:그림|사진|이미지)처럼'
    r'|보이는\s*(?:것처럼|바와\s*같이|대로)|보시(?:다시피|는\s*것처럼|는\s*바와)'
    r'|이렇게\s*생긴|이런\s*모양|저런\s*모양'
    r'|(?:위|아래|앞|다음)(?:의)?\s*(?:그림|사진|도형)(?:에서|을|를|과|와|처럼|의)')


# 강사가 무엇을 했는지 말하는 표현. 학생에게 필요한 것은 판서의 내용이다.
# ('화살표가 시간 축을 가리킵니다'처럼 그림 속 화살표의 방향은 내용이라 잡지 않는다)
ACTOR_RE = re.compile(
    r'강사|선생님'
    r'|가리키(?:며|면서)'
    r'|(?:적었|썼|그었|그렸|감쌌|표시했|설명했|강조했|덧붙였|추가했|언급했|메모했)'
    r'(?:습니다|다|고|으며|는데)'
    r'|(?:동그라미|밑줄|별표|체크)\s*(?:를|을)?\s*쳤')


def actor_refs(r):
    """해설 결과(자세히·짧게)에 남은 강사 행동 표현 목록"""
    text = ' '.join(str(r.get(k) or '') for k in ('speech', 'brief'))
    return sorted({m.group(0) for m in ACTOR_RE.finditer(text)})


def positional_refs(r):
    """해설 결과(자세히·짧게)에 남은 가리키는 말 목록"""
    text = ' '.join(str(r.get(k) or '') for k in ('speech', 'brief'))
    return sorted({m.group(0) for m in POSITIONAL_RE.finditer(text)})


def clean_for_tts(text):
    """TTS가 기호를 그대로 읽어버리는 사고 방지"""
    text = re.sub(r'^#+\s*', '', text, flags=re.M)
    text = re.sub(r'[*_`~\[\]{}|<>]', '', text)
    text = re.sub(r'^\s*[-•·]\s*', '', text, flags=re.M)
    text = spoken_punct(text)     # 예전에 받은 해설의 '쉼표', '물음표'도 소리로 읽지 않게
    return re.sub(r'\n{3,}', '\n\n', text).strip()
