"""
말만으로는 전달이 어려운 노드·간선 그림(트리, 자료구조 그래프)을 다룬다.

  - structure_speech : 구조 데이터 → 정해진 틀의 읽기 문장
      이진 트리는 '왼쪽 자식·오른쪽 자식'으로 (화면 위치가 아니라 구조의 뜻이다),
      일반 트리는 자식을 왼쪽부터, 그래프는 노드별 연결 목록으로 읽는다.
      위치 말 대신 구조를 일정한 순서로 주므로 듣고 그대로 옮겨 그릴 수 있다.
  - tactile_image    : 촉각 그래픽용 단순 그림 (굵은 선, 큰 원, 큰 글씨만 남긴 흑백 그림).
      입체 복사기(스웰 용지)나 점자 프린터용 원본으로 쓴다.

구조 데이터 형식 (Gemini 가 장면 해설과 함께 준다)
  structure = {"type": "binary_tree|tree|graph|digraph",
               "root": "1", "nodes": ["1", "2", ...],
               "children": {"1": ["2", "3"], "2": [null, "4"]},   (이진 트리는 [왼쪽, 오른쪽])
               "edges": [["1", "2"], ["1", "3", 5], ...],          (그래프, 세 번째 값은 가중치)
               "pos": {"1": [0.1, 0.3], ...}}                       (판서 속 대략 위치, 그림 배치용)
"""
import os

import numpy as np

FONT_PATHS = ['C:/Windows/Fonts/malgunbd.ttf', 'C:/Windows/Fonts/malgun.ttf',
              '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf']


# ------------------------------------------------------------------
# 구조 읽기 (트리, 자료구조 그래프)
# ------------------------------------------------------------------
# 받침 판정: 0 = 받침 없음, 1 = 받침 있음(ㄹ 제외), 2 = ㄹ 받침. 숫자·영문자는 읽는 소리로 본다
_DIGIT_FINAL = {'0': 1, '1': 2, '2': 0, '3': 1, '4': 0, '5': 0, '6': 1, '7': 2, '8': 2, '9': 0}
_ALPHA_FINAL = {'L': 2, 'M': 1, 'N': 1}


def _final(word):
    ch = str(word).strip()[-1:] if str(word).strip() else ''
    if '가' <= ch <= '힣':
        jong = (ord(ch) - 0xAC00) % 28
        return 0 if jong == 0 else (2 if jong == 8 else 1)
    if ch.isdigit():
        return _DIGIT_FINAL[ch]
    return _ALPHA_FINAL.get(ch.upper(), 0)


def _josa(word, kind):
    """kind: '은는' | '과와' | '으로' | '이가'"""
    f = _final(word)
    if kind == '으로':
        return '으로' if f == 1 else '로'
    a, b = {'은는': ('은', '는'), '과와': ('과', '와'), '이가': ('이', '가')}[kind]
    return a if f else b


def _name(n):
    return f"{n}번" if str(n).isdigit() else str(n)


def normalize_structure(st, board_text=''):
    """
    AI 가 준 구조 데이터를 표준 형식으로 정리한다. 쓸 수 없으면 None.
      - 노드가 {"id": "A", "pos": [..]} 처럼 와도 이름과 위치를 뽑는다
      - 간선이 {"from": .., "to": .., "weight": ..} 처럼 와도 [a, b, w] 로 바꾼다
      - 노드 이름이 'A, B, C…'나 '노드1, 노드2…'처럼 차례로 붙인 이름인데 판서 원문에
        그 글자가 없으면, 판서에 이름이 없어 AI 가 지어낸 것으로 보고 버린다
        (지어낸 이름으로 '노드1은 노드2와 연결' 하고 읽으면 듣는 사람이 판서와 맞출 수 없다)
    """
    if not isinstance(st, dict) or st.get('type') not in ('binary_tree', 'tree', 'graph', 'digraph'):
        return None
    out = dict(st)
    pos = dict(st.get('pos') or {})
    nodes = []
    for n in st.get('nodes') or []:
        if isinstance(n, dict):
            name = n.get('id') or n.get('name') or n.get('label')
            if name is not None and n.get('pos'):
                pos[str(name)] = n['pos']
        else:
            name = n
        if name is not None:
            nodes.append(str(name))
    edges = []
    for e in st.get('edges') or []:
        if isinstance(e, dict):
            a = e.get('from') or e.get('source') or e.get('u')
            b = e.get('to') or e.get('target') or e.get('v')
            w = e.get('weight') or e.get('w')
            e = [a, b] + ([w] if w not in (None, '') else [])
        if isinstance(e, (list, tuple)) and len(e) >= 2 and e[0] is not None and e[1] is not None:
            w = e[2] if len(e) >= 3 and e[2] not in (None, '', '가중치(있을 때)') else None
            edges.append([str(e[0]), str(e[1])] + ([w] if w is not None else []))
    out.update(nodes=nodes, edges=edges, pos=pos)
    names = nodes or sorted({x for e in edges for x in e[:2]})
    if not names:
        return None
    # 지어낸 이름 걸러 내기
    import re
    letters = all(re.fullmatch(r'[A-Z]', n) for n in names) and \
        sorted(names) == [chr(65 + i) for i in range(len(names))]
    generic = all(re.fullmatch(r'(노드|node|정점|vertex)\s*\d+', n, re.I) for n in names)
    # 1, 2, 3 … 처럼 차례 번호인데 판서 글자에 그 숫자가 하나도 없으면 지어낸 번호다
    numbers = all(re.fullmatch(r'\d+', n) for n in names) and \
        sorted(names, key=int) == [str(i + 1) for i in range(len(names))]
    if numbers and not any(re.search(rf'(?<!\d){n}(?!\d)', board_text or '') for n in names if n != '1'):
        return None
    if generic or (letters and not any(re.search(rf'(?<![A-Za-z]){n}(?![A-Za-z])', board_text or '')
                                       for n in names)):
        return None
    return out


_LEVELS = ['맨 위', '둘째 층', '셋째 층', '넷째 층', '다섯째 층', '여섯째 층', '일곱째 층', '여덟째 층']


def _level(d):
    return _LEVELS[d] if d < len(_LEVELS) else f"{d + 1}번째 층"


def _josa_last(names, kind):
    return _josa(names[-1], kind) if names else ''


def _tree_speech(root, children, binary, opening):
    """
    나무 모양을 위에서 아래로 층별로 읽는다 (모양 먼저, 연결은 층 안에서).
    children: {노드: [자식, ...]} — 이진 트리면 [왼쪽, 오른쪽] (없으면 None)
    """
    levels, seen, frontier = [], {root}, [root]
    while frontier:
        groups, nxt = [], []
        for p in frontier:
            kids = list(children.get(p) or [])
            if binary:
                kids = (kids + [None, None])[:2]
                if kids[0] is None and kids[1] is None:
                    continue
                groups.append((p, kids))
            else:
                kids = [k for k in kids if k is not None and str(k) not in seen]
                if kids:
                    groups.append((p, kids))
            for k in kids:
                if k is not None and str(k) not in seen:
                    seen.add(str(k))
                    nxt.append(str(k))
        if groups:
            levels.append(groups)
        frontier = nxt
    out = [f"{opening} {_name(root)}{_josa(_name(root), '이가')} 맨 위에 있고, 모두 {len(levels) + 1}층입니다."]
    for d, groups in enumerate(levels, 1):
        parts, missing, last = [], [], ''
        for p, kids in groups:
            if binary:
                l, r = kids
                if l is not None and r is not None:
                    parts.append(f"{_name(p)}의 왼쪽 자식 {_name(l)}, 오른쪽 자식 {_name(r)}")
                    last = _name(r)
                elif l is not None:
                    parts.append(f"{_name(p)}의 왼쪽 자식 {_name(l)}")
                    missing.append(f"{_name(p)}{_josa(_name(p), '은는')} 오른쪽 자식이 없")
                    last = _name(l)
                else:
                    parts.append(f"{_name(p)}의 오른쪽 자식 {_name(r)}")
                    missing.append(f"{_name(p)}{_josa(_name(p), '은는')} 왼쪽 자식이 없")
                    last = _name(r)
            else:
                names = [_name(k) for k in kids]
                parts.append(f"{_name(p)} 아래에 {', '.join(names)}")
                last = names[-1]
        out.append(f"{_level(d)}에는 {', 그리고 '.join(parts)}{_josa(last, '이가')} 있습니다.")
        if missing:                       # 없는 자식은 따로: "10번은 왼쪽 자식이 없습니다"
            out.append('고, '.join(missing) + '습니다.')
    return out


def _components(nodes, adj):
    comps, seen = [], set()
    for n in nodes:
        if n in seen:
            continue
        comp, queue = [], [n]
        seen.add(n)
        while queue:
            x = queue.pop(0)
            comp.append(x)
            for y in adj.get(x, []):
                if y not in seen:
                    seen.add(y)
                    queue.append(y)
        comps.append(comp)
    return comps


def _shape_speech(comp, adj, edges, root=None):
    """방향 없는 그래프 한 묶음의 모양을 먼저 말한다 (일렬, 고리, 별, 나무, 완전, 그물)"""
    n = len(comp)
    m = sum(1 for e in edges if str(e[0]) in comp)
    deg = {x: len(adj.get(x, [])) for x in comp}
    names = [_name(x) for x in comp]
    if n == 1:
        return [f"{names[0]} 하나만 따로 있습니다."]
    if m == n - 1:                                     # 고리가 없다
        if max(deg.values()) <= 2:                     # 일렬
            start = next(x for x in comp if deg[x] == 1)
            order, prev = [start], None
            while len(order) < n:
                cur = order[-1]
                nxt = [y for y in adj[cur] if y != prev and y not in order]
                prev = cur
                order.append(nxt[0])
            seq = [_name(x) for x in order]
            return [f"일렬로 이어진 모양입니다. {', '.join(seq)} 순서로 한 줄로 이어집니다."]
        center = next((x for x in comp if deg[x] == n - 1), None)
        if center is not None:                         # 별
            others = [_name(x) for x in comp if x != center]
            return [f"별 모양입니다. 가운데 {_name(center)}에 {', '.join(others)}{_josa_last(others, '이가')} "
                    f"모두 하나씩 이어져 있습니다."]
        r = root if root in comp else comp[0]          # 나무
        ch, seen, queue = {}, {r}, [r]
        for x in queue:
            ch[x] = [y for y in adj[x] if y not in seen]
            seen.update(ch[x])
            queue += ch[x]
        return _tree_speech(r, ch, False, '고리가 없는 나무 모양입니다.')
    if m == n and all(d == 2 for d in deg.values()):  # 고리
        order, prev = [comp[0]], None
        while len(order) < n:
            cur = order[-1]
            nxt = [y for y in adj[cur] if y != prev and y not in order]
            prev = cur
            order.append(nxt[0])
        seq = [_name(x) for x in order]
        shape = {3: '세모', 4: '네모'}.get(n, f'{n}개가 둥글게 이어진 고리')
        return [f"{shape} 모양으로 한 바퀴 이어져 있습니다. {', '.join(seq)}, 그리고 다시 {seq[0]}{_josa(seq[0], '으로')} "
                f"돌아옵니다."]
    if m == n * (n - 1) // 2:                          # 완전 연결
        return [f"{', '.join(names)}{_josa_last(names, '이가')} 모두 서로 하나씩 이어진 모양입니다."]
    hub = max(comp, key=lambda x: deg[x])              # 그물
    out = [f"고리가 있는 그물 모양입니다. 가장 많이 이어진 노드는 {_name(hub)}{_josa(_name(hub), '으로')} "
           f"{deg[hub]}개와 연결됩니다."]
    for x in comp:
        nb = [_name(y) for y in adj[x]]
        out.append(f"{_name(x)}{_josa(_name(x), '은는')} {', '.join(nb)}{_josa_last(nb, '과와')} 연결됩니다.")
    return out


def structure_speech(st):
    """
    구조 데이터 → 정해진 틀의 읽기 문장 목록 (모양을 먼저, 연결은 그 안에서). 알 수 없으면 [].
      트리      : "나무 모양 … 8번이 맨 위, 모두 4층. 둘째 층에는 8번의 왼쪽 자식 3번, 오른쪽 자식 10번…"
      그래프    : 일렬·고리(세모·네모)·별·나무·완전 연결·그물 중 모양을 먼저 말하고,
                  나무·일렬·고리는 그 설명에 모든 연결이 들어간다. 그물만 노드별 연결 목록을 덧붙인다.
                  따로 떨어진 묶음이 있으면 묶음마다 말한다.
      방향·가중치 그래프: 방향과 가중치는 모양으로 담기 어려워 노드별로 읽는다.
    """
    if not isinstance(st, dict):
        return []
    kind = st.get('type', '')
    nodes = [str(n) for n in st.get('nodes') or []]
    if kind in ('binary_tree', 'tree'):
        root = str(st.get('root') or (nodes[0] if nodes else ''))
        if not root:
            return []
        ch = {str(k): [None if c is None else str(c) for c in v] for k, v in (st.get('children') or {}).items()}
        n_nodes = len(nodes) or len({root} | {c for v in ch.values() for c in v if c})
        opening = f"{'이진 트리' if kind == 'binary_tree' else '트리'}입니다. 노드 {n_nodes}개가 나무 모양으로 갈라집니다."
        out = _tree_speech(root, ch, kind == 'binary_tree', opening)
        leaves = sorted({c for v in ch.values() for c in v if c} - {k for k, v in ch.items() if any(v)},
                        key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
        if leaves:
            out.append(f"자식이 없는 잎 노드는 {', '.join(_name(x) for x in leaves)}입니다.")
        return out
    if kind not in ('graph', 'digraph'):
        return []
    edges = [e for e in st.get('edges') or [] if isinstance(e, (list, tuple)) and len(e) >= 2]
    if not nodes:
        nodes = sorted({str(x) for e in edges for x in e[:2]},
                       key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    directed = kind == 'digraph'
    weighted = any(len(e) >= 3 and e[2] is not None for e in edges)
    out = [f"{'방향이 있는 ' if directed else ''}그래프입니다. 노드 {len(nodes)}개, 간선 {len(edges)}개입니다."
           + (" 간선마다 가중치가 있습니다." if weighted else '')]
    adj = {n: [] for n in nodes}
    for e in edges:
        a, b = str(e[0]), str(e[1])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if not directed and not weighted:
        comps = _components(nodes, adj)
        if len(comps) > 1:
            out.append(f"서로 떨어진 묶음 {len(comps)}개로 되어 있습니다.")
        for i, comp in enumerate(comps):
            if len(comps) > 1:
                cn = [_name(x) for x in comp]
                out.append(f"{_LEVELS_ORD[i] if i < len(_LEVELS_ORD) else f'{i + 1}번째'} 묶음은 "
                           f"{', '.join(cn)}입니다.")
            out += _shape_speech(comp, adj, edges, str(st.get('root')) if st.get('root') else None)
        return out
    # 방향·가중치가 있으면 노드별로 읽는다
    for n in nodes:
        nb = [(str(e[1]), e[2] if len(e) >= 3 else None) for e in edges if str(e[0]) == n]
        if not directed:
            nb += [(str(e[0]), e[2] if len(e) >= 3 else None) for e in edges if str(e[1]) == n]
        nm = _name(n)
        if not nb:
            out.append(f"{nm}{'에서 나가는 간선은 없습니다' if directed else _josa(nm, '은는') + ' 어느 노드와도 연결되지 않았습니다'}.")
        elif directed and weighted:
            parts = [f"{_name(b)}{_josa(_name(b), '으로')} 가는 간선은 가중치 {w}" for b, w in nb]
            out.append(f"{nm}에서 {', '.join(parts)}입니다.")
        elif directed:
            tgt = [_name(b) for b, _ in nb]
            out.append(f"{nm}에서 {', '.join(tgt)}{_josa(tgt[-1], '으로')} 갑니다.")
        else:
            names = [_name(b) + (f" 가중치 {w}" if w is not None else '') for b, w in nb]
            out.append(f"{nm}{_josa(nm, '은는')} {', '.join(names)}{_josa(names[-1], '과와')} 연결됩니다.")
    return out


_LEVELS_ORD = ['첫째', '둘째', '셋째', '넷째', '다섯째', '여섯째']


# ------------------------------------------------------------------
# 촉각 그래픽용 이미지
# ------------------------------------------------------------------
def _font(size):
    from PIL import ImageFont
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def tactile_image(block, out_png, size=(1400, 1000)):
    """
    장면 해설 결과의 structure(트리·그래프) → 촉각 그래픽용 흑백 그림.
    굵은 선(8px), 큰 원, 큰 글씨만 쓴다. 만들 게 없으면 None.
    """
    from PIL import Image, ImageDraw
    W, H = size
    img = Image.new('L', size, 255)
    d = ImageDraw.Draw(img)
    big, mid = _font(56), _font(44)
    title = (block.get('label') or block.get('title') or '')[:28]
    if title:
        d.text((60, 30), title, font=mid, fill=0)
    st = block.get('structure')
    if isinstance(st, dict) and st.get('type') in ('binary_tree', 'tree', 'graph', 'digraph'):
        pos = _layout(st, W, H)
        if not pos:
            return None
        r = 52
        edges = _edges_of(st)
        for e in edges:
            a, b = pos.get(str(e[0])), pos.get(str(e[1]))
            if a and b:
                d.line([a, b], fill=0, width=8)
                if st.get('type') == 'digraph':          # 화살표 머리
                    v = np.array(b) - np.array(a)
                    u = v / (np.linalg.norm(v) + 1e-6)
                    tip = np.array(b) - u * r
                    side = np.array([-u[1], u[0]]) * 20
                    d.polygon([tuple(tip), tuple(tip - u * 40 + side), tuple(tip - u * 40 - side)], fill=0)
                if len(e) >= 3 and e[2] is not None:
                    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                    d.text((mx + 10, my - 50), str(e[2]), font=mid, fill=0)
        for n, (x, y) in pos.items():
            d.ellipse([x - r, y - r, x + r, y + r], fill=255, outline=0, width=8)
            tw = d.textlength(str(n), font=big)
            d.text((x - tw / 2, y - 34), str(n), font=big, fill=0)
    else:
        return None
    img.save(out_png)
    return out_png


def _edges_of(st):
    if st.get('type') in ('graph', 'digraph'):
        return [e for e in st.get('edges') or [] if isinstance(e, (list, tuple)) and len(e) >= 2]
    out = []
    for p, kids in (st.get('children') or {}).items():
        for k in kids or []:
            if k is not None:
                out.append([str(p), str(k)])
    return out


def _layout(st, W, H):
    """노드 위치. 트리는 층별로(이진 트리는 왼쪽·오른쪽 자리를 지킨다), 그래프는 Gemini 가 준
    대략 위치(pos)가 있으면 그것을, 없으면 원 둘레에 놓는다."""
    if st.get('type') in ('binary_tree', 'tree'):
        root = str(st.get('root') or '')
        ch = {str(k): v for k, v in (st.get('children') or {}).items()}
        if not root:
            return {}
        pos = {}
        def place(n, depth, lo, hi):
            pos[n] = ((lo + hi) / 2, depth)
            kids = ch.get(n) or []
            if st['type'] == 'binary_tree':
                mid = (lo + hi) / 2
                slots = [(lo, mid), (mid, hi)]
                for k, (a, b) in zip(kids[:2], slots):
                    if k is not None:
                        place(str(k), depth + 1, a, b)
            else:
                kids = [str(k) for k in kids if k is not None]
                for i, k in enumerate(kids):
                    w = (hi - lo) / len(kids)
                    place(k, depth + 1, lo + i * w, lo + (i + 1) * w)
        place(root, 0, 0.0, 1.0)
        depth = max(v[1] for v in pos.values()) or 1
        return {n: (80 + x * (W - 160), 180 + y / depth * (H - 300)) for n, (x, y) in pos.items()}
    nodes = [str(n) for n in st.get('nodes') or []] or sorted({str(x) for e in _edges_of(st) for x in e[:2]})
    given = st.get('pos') or {}
    if all(str(n) in given for n in nodes):
        return {n: (120 + float(given[n][0]) * (W - 240), 180 + float(given[n][1]) * (H - 300)) for n in nodes}
    # 위치가 없고 고리 없이 이어진 '나무 모양' 그래프면 첫 노드를 뿌리로 층별 배치한다
    # (원 둘레에 놓으면 선이 많이 엇갈려 손으로 더듬기 어렵다)
    edges = _edges_of(st)
    if nodes and len(edges) == len(nodes) - 1:
        adj = {n: [] for n in nodes}
        for e in edges:
            adj.setdefault(str(e[0]), []).append(str(e[1]))
            adj.setdefault(str(e[1]), []).append(str(e[0]))
        root, seen, ch, queue = nodes[0], {nodes[0]}, {}, [nodes[0]]
        for n in queue:
            ch[n] = [k for k in adj.get(n, []) if k not in seen]
            seen.update(ch[n])
            queue += ch[n]
        if len(seen) == len(nodes):
            return _layout({'type': 'tree', 'root': root, 'children': ch}, W, H)
    k = len(nodes)
    return {n: (W / 2 + (W / 2 - 160) * np.cos(2 * np.pi * i / k - np.pi / 2),
                H / 2 + 40 + (H / 2 - 160) * np.sin(2 * np.pi * i / k - np.pi / 2)) for i, n in enumerate(nodes)}
