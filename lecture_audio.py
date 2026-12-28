"""
4-2단계: 강의 음성에 판서 해설을 끼워 넣은 mp3 (쉼 맞추기, 지시어, TTS, 낭독 대본).

이 모듈은 board_pipeline.py 가 설정을 ctx 에 넘긴 뒤에 불러온다.
"""
# ==========================================
# 4-2단계: 강의 음성 + 판서 해설 mp3
# ==========================================
# 2-3단계의 장면별 해설을 음성으로 만들고, 원본 강의 소리를 장면 시각에서
# 잘라 그 사이에 끼워 넣는다. 자르고 붙이는 일은 ffmpeg가 한다 (media_tools.py).

from ctx import (ALLOW_PARTIAL_AUDIO, COMMENTARY_GAP_SEC, COMMENTARY_INTRO, COMMENTARY_LEVELS,
                 COMMENTARY_OUTRO, DEICTIC_ATTACH_SEC, DEICTIC_NOT_POINTING, DEICTIC_WORDS,
                 KEEP_OLD_MP3, LECTURE_AUDIO_MP3, MP3_CHAPTERS, PAUSE_FLOOR_MARGIN_DB,
                 PAUSE_MIN_SEC, PAUSE_MODE, PAUSE_NOISE_DB, PAUSE_SPEECH_DROP_DB,
                 RUN_LECTURE_AUDIO, SNAP_TO_PAUSE_SEC, SPOKEN_COVERAGE_BRIEF,
                 TTS_ENGINE, TTS_RATE, TTS_VOICE, VIDEO_PATH, clean_for_tts, find_pauses,
                 fmt_time, item_stem, json, media_duration, os, out, re, run_ffmpeg,
                 same_video, snap_to_pause, spoken_ref, strip_unreadable, time)  # noqa: F401
from scene_commentary import (SCENE_COMMENTARY_FILE, ai_text_lines)  # noqa: F401
from ctx import (COMMENTARY_CHIME, INSERT_AFTER_EXPLANATION, MATCH_COMMENTARY_LEVEL,
                 MAX_INSERT_DELAY_SEC, SKIP_FULLY_SPOKEN_BRIEF, SPEECH_CONTEXT_AFTER_SEC,
                 TTS_FALLBACK)  # noqa: F401
from media_tools import find_cut, make_chime, speech_level_db
from speech_text import _josa
from scene_commentary import SCENES_MISSING  # noqa: F401
from transcribe import (load_transcript)  # noqa: F401


_TTS_WARNED = []


def synthesize(text, out_path):
    """해설 글 → mp3. TTS_FALLBACK 이면 첫 엔진이 실패할 때 다른 엔진으로 대신 만든다."""
    engines = [TTS_ENGINE] + ([e for e in ('edge', 'gtts') if e != TTS_ENGINE] if TTS_FALLBACK else [])
    last = None
    for eng in engines:
        try:
            if eng == 'edge':
                import asyncio
                import edge_tts

                async def _run():
                    await edge_tts.Communicate(text, TTS_VOICE, rate=TTS_RATE).save(out_path)

                asyncio.run(_run())
            else:
                from gtts import gTTS
                gTTS(text=text, lang='ko').save(out_path)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
                if eng != TTS_ENGINE and not _TTS_WARNED:
                    print(f"     ⚠️ TTS '{TTS_ENGINE}' 실패 → '{eng}'(으)로 대신 만듭니다 ({last})")
                    _TTS_WARNED.append(eng)
                return eng
        except Exception as e:      # noqa: BLE001  (엔진마다 실패 원인이 다양하다)
            last = e
    raise RuntimeError(f"TTS 실패: {last}")
# 2-3단계의 장면별 해설을 음성으로 만들고, 원본 강의 소리를 장면 시각에서
# 잘라 그 사이에 끼워 넣는다. 자르고 붙이는 일은 ffmpeg가 한다 (media_tools.py).
def commentary_script(body, intro=True):
    """해설 본문 → 소리 내어 읽을 대본 (시작·끝 알림 포함)"""
    parts = ([COMMENTARY_INTRO] if intro else []) + [body] + ([COMMENTARY_OUTRO] if intro else [])
    return clean_for_tts(' '.join(p for p in parts if p))
# ---------- ① 강사 말과 판서 맞춰 보기 ----------
def norm_ko(s):
    """
    비교용 정규화: 한글·영문·숫자만 남기고 소문자로.
    숫자 뒤의 년·월·일은 지운다. 판서 '2020.11.17'과 말 '2020년 11월 17일'을
    같은 것으로 보기 위해서다.
    """
    s = re.sub(r'(?<=\d)\s*[년월일]', '', (s or '').lower())
    return re.sub(r'[^0-9a-z가-힣]', '', s)
def spoken_coverage(block, words, since):
    """
    블록의 판서 줄 중 강사가 말로 읽은 줄의 비율.
    직전 해설 시각(since)부터 이 블록 완성 3초 뒤까지 강사가 한 말과 줄마다 대조한다.
    (블록의 '드러난 시각'을 기준으로 하면 안 된다. 강사는 판서를 가린 채 쓰면서
     말하므로, 말은 블록이 드러나기 전에 나온다.)
    선행연구에서 글자를 그대로 다시 읽어 주는 해설은 효과가 없었으므로,
    강사가 이미 읽은 판서는 짧은 해설로 대신한다.
    """
    import difflib
    said = norm_ko(''.join(w['word'] for w in words
                           if since <= w['start'] <= block['time_s'] + 3))
    lines = [L['text'] for L in block.get('lines', []) if L.get('text')] \
        or ai_text_lines(block.get('ocr') or block.get('structured'))
    lines = [ln for ln in lines if len(norm_ko(ln)) >= 2]
    if not said or not lines:
        return 0.0, []

    def variants(ln):
        # '카리나 (KARINA)' → 통째로, 한글만, 영문·숫자만 따로도 비교한다
        full = norm_ko(ln)
        ko = norm_ko(re.sub(r'[^가-힣\s]', ' ', ln))
        en = norm_ko(re.sub(r'[가-힣]', ' ', ln))
        return [v for v in (full, ko, en) if len(v) >= 2]

    hit = []
    for ln in lines:
        for v in variants(ln):
            m = difflib.SequenceMatcher(None, v, said).find_longest_match(0, len(v), 0, len(said))
            if m.size >= 0.7 * len(v):
                hit.append(ln)
                break
    return len(hit) / len(lines), hit
def matched_span(block, segments, since):
    """
    Gemini 가 설명 구간을 표시하지 않았을 때(옛 해설 재사용 등)의 대신 방법:
    직전 장면부터 이 장면 완성 SPEECH_CONTEXT_AFTER_SEC 뒤까지의 강사 문장 중
    이 블록의 판서 줄을 말한 문장들의 (처음 시작, 마지막 끝). 없으면 None.
    """
    import difflib
    lines = [L['text'] for L in block.get('lines', []) if L.get('text')] \
        or ai_text_lines(block.get('ocr') or block.get('structured'))
    keys = [norm_ko(ln) for ln in lines]
    keys = [k for k in keys if len(k) >= 3]
    hits = []
    for sg in segments:
        if not (since <= sg['start'] <= block['time_s'] + SPEECH_CONTEXT_AFTER_SEC):
            continue
        said = norm_ko(sg.get('text', ''))
        for k in keys:
            m = difflib.SequenceMatcher(None, k, said).find_longest_match(0, len(k), 0, len(said))
            if m.size >= 0.7 * len(k):
                hits.append(sg)
                break
    if not hits:
        return None
    return min(h['start'] for h in hits), max(h['end'] for h in hits)
def resolve_deictic(words, blocks):
    """
    강사가 '이거·여기' 같은 지시어를 말한 순간, 가리킨 판서 줄을 찾는다.

    사람 영역을 세로 띠째 가리므로, 강사가 그 순간 쓰고 있는 줄은 강사가 비킨
    뒤에야 '드러난다'. 그래서
      1) 말한 뒤 10초 안에 드러난 줄 중 가장 먼저 드러난 줄(같으면 맨 위 줄)
         = 가린 채 쓰고 있던 줄
      2) 없으면 말하기 전 10초 안에 드러난 줄 중 가장 최근 줄
    순서로 고른다. 한계: 강사가 이미 보이는 옛 판서를 다시 가리키면 1)이 틀린다.
    """
    notes = []
    for i, w in enumerate(words):
        token = w['word'].replace(' ', '')
        pair = token + (words[i + 1]['word'].replace(' ', '') if i + 1 < len(words) else '')
        hit = next((d for d in DEICTIC_WORDS
                    if (d.replace(' ', '') in token) or (' ' in d and d.replace(' ', '') in pair)),
                   None)
        if not hit:
            continue
        # '여기서(는)'는 손으로 가리키는 말이 아니라 '이 경우에는'이라는 뜻으로 쓰인다
        if hit == '여기' and token.startswith(DEICTIC_NOT_POINTING):
            continue
        t0 = w['start']
        all_lines = [(L, b) for b in blocks for L in b.get('lines', []) if L.get('t') is not None]
        after = [(L, b) for L, b in all_lines if t0 - 1 <= L['t'] <= t0 + 10]
        before = [(L, b) for L, b in all_lines if t0 - 10 <= L['t'] < t0 - 1]
        if after:
            L, b = min(after, key=lambda c: (c[0]['t'], c[1]['bbox'][1] + c[0]['y1']))
        elif before:
            L, b = max(before, key=lambda c: c[0]['t'])
        else:
            continue
        # 줄의 글자를 모르면 '몇 번째 줄'·'화면 오른쪽 위' 대신 적힌 글자로 말한다.
        # 화면을 볼 수 없는 사람에게 순서·위치 말은 뜻이 없다
        what = L.get('text') or spoken_ref(b)
        notes.append({'time_s': w['start'], 'word': hit, 'target': strip_unreadable(what),
                      'scene': b['index']})
    return notes
def find_parent(name, earlier):
    """AI 가 적은 '덧붙인 대상' 이름 → 앞 장면 블록 (이름이 가장 비슷한 것, 비슷도 0.6 이상). 없으면 None"""
    import difflib
    key = norm_ko(name)
    if len(key) < 2:
        return None
    best, score = None, 0.0
    for o in earlier:
        for cand in (o.get('label'), o.get('title')):
            c = norm_ko(cand)
            if not c:
                continue
            r = 1.0 if (key in c or c in key) else difflib.SequenceMatcher(None, key, c).ratio()
            if r > score:
                best, score = o, r
    return best if score >= 0.6 else None


def build_items(blocks, emphases, level, transcript):
    """
    mp3에 끼워 넣을 해설 목록 [{t, label, body, intro}] 을 만든다.
      - 장면 해설: level 이 'brief'면 짧은 해설. 'detailed'라도 강사가 이미
        판서를 말로 읽었으면 짧은 해설로 대신한다 (①)
      - 강조 표시 (②)
      - 지시어 설명은 그 뒤 처음 나오는 해설에 붙인다 (①)
    """
    segments = (transcript or {}).get('segments', [])
    words = [w for s in segments for w in s.get('words', [])]
    items, since, seen, prev_scene, prev_parent = [], 0.0, [], None, None
    for b in sorted(blocks, key=lambda b: b['time_s']):
        body, note = b.get('speech', ''), '자세히'
        prev_since, since = since, b['time_s']
        # 강사가 이 판서를 설명한 구간: Gemini 표시 → 없으면 글자 대조
        span = b.get('explained') or (matched_span(b, segments, prev_since) if segments else None)
        full = b.get('spoken') == 'full' and not b.get('structure_speech')
        name = b.get('label') or b.get('title', '')
        if full and level == 'brief' and SKIP_FULLY_SPOKEN_BRIEF:
            print(f"     ⏭️ [짧게] 장면 {b['index']} '{name}'은 강사 말로 다 전달되어 해설을 뺍니다")
            seen.append(b)
            prev_scene, prev_parent = b, find_parent(b.get('adds_to'), seen[:-1])
            continue
        if level == 'brief' and b.get('brief'):
            body, note = b['brief'], '짧게'
        elif full and b.get('brief'):
            body, note = b['brief'], 'AI 판단: 강사 말로 다 전달되어 짧게'
        elif words:
            cov, _ = spoken_coverage(b, words, prev_since)
            if cov >= SPOKEN_COVERAGE_BRIEF:
                if b.get('brief'):
                    body, note = b['brief'], f"강사가 판서 {cov:.0%}를 읽어서 짧게"
                else:
                    note = f"강사가 판서 {cov:.0%}를 읽음 (짧은 해설이 없어 자세히)"
            else:
                note = f"자세히 (강사가 읽은 판서 {cov:.0%})"
        # 앞에서 해설한 판서에 덧붙인 메모인데 바로 앞 해설이 그 판서(또는 그 판서의 다른 메모)가
        # 아니면 무엇에 덧붙인 것인지 밝힌다. AI 가 적은 이름은 실제 앞 장면 이름과 맞춰 본다
        parent = find_parent(b.get('adds_to'), seen)
        if parent is not None and parent is not prev_scene and parent is not prev_parent:
            pname = parent.get('label') or parent.get('title', '')
            body = f"{pname}에 덧붙여, {body}"
        seen.append(b)
        prev_scene, prev_parent = b, parent
        items.append({'t': b['time_s'], 'label': f"판서 해설 {b['index']}: {b.get('title', '')}",
                      'body': body, 'intro': True, 'note': note, 'extra': [],
                      'scene': True, 'explained': span, 'index': b['index']})
    # 강조 표시는 강사의 행동("밑줄을 그었습니다")을 따로 말하지 않고, 그 판서 해설 끝에
    # "핵심은 ○○입니다"로 내용만 붙인다. 강조한 글자를 모르면 말할 내용이 없으니 뺀다.
    # 해설을 뺀 장면(짧게·강사가 다 설명)이면 강사가 이미 말한 내용이라 붙이지 않는다.
    by_scene = {it['index']: it for it in items}
    keys = {}
    for em in emphases:
        target = strip_unreadable(em.get('target') or '').strip()
        it = by_scene.get(em.get('scene'))
        if target and it is not None and target not in keys.setdefault(it['index'], []):
            keys[it['index']].append(target)
    for idx, targets in keys.items():
        joined = ', '.join(targets)
        by_scene[idx]['extra'].append(f"이 판서의 핵심은 {joined}입니다.")
    items.sort(key=lambda it: it['t'])

    # 지시어 설명은 그 뒤 처음 나오는 해설에 붙인다. 같은 대상을 가리킨 지시어는 한 문장으로.
    groups = {}
    for n in (resolve_deictic(words, blocks) if words else []):
        nxt = next((it for it in items if it['t'] >= n['time_s']), None)
        # 다음 해설이 한참 뒤면 거기 붙이지 않고 그 말을 한 시점에 따로 넣는다.
        if nxt is not None and nxt['t'] - n['time_s'] > DEICTIC_ATTACH_SEC:
            nxt = None
        key = (id(nxt), n['target'])
        groups.setdefault(key, {'nxt': nxt, 'target': n['target'], 'words': [],
                                't': n['time_s']})
        if n['word'] not in groups[key]['words']:
            groups[key]['words'].append(n['word'])
    for g in groups.values():
        said = ', '.join(f"'{w}'" for w in g['words'])
        # 강사의 행동("강사가 ~라고 한 것은")이 아니라 그 말이 가리키는 내용을 말한다
        last, tgt = g['words'][-1], g['target']
        sentence = (f"{said}{_josa(last, '은', '는')} {tgt}{_josa(tgt, '을', '를')} 가리킵니다.")
        if g['nxt']:
            g['nxt']['extra'].append(sentence)
        else:
            items.append({'t': g['t'], 'label': f"지시어 {said}",
                          'body': '참고. ' + sentence, 'intro': False, 'note': '지시어',
                          'extra': []})
    items.sort(key=lambda it: it['t'])
    return items
def ffmeta_escape(s):
    return re.sub(r'([=;#\\\n])', r'\\\1', s)
def place_items(items, pauses, segments, total):
    """
    해설마다 넣을 자리(cut)와 그 근거(basis)를 정한다.

    장면 해설 (INSERT_AFTER_EXPLANATION):
      기준 시각 = 강사가 이 판서 설명을 마친 시각 (장면 완성보다 이르면 장면 완성 시각)
                  설명이 없는 판서는 장면 완성 시각. 그때 강사가 다른 판서를 설명하는
                  중이면 그 설명이 끝난 뒤로 미룬다.
      마감     = 다른 판서의 설명이 시작되는 시각 (없으면 기준 + MAX_INSERT_DELAY_SEC)
      기준~마감 사이에서 문장 끝 쉼 → 쉼 → 문장 끝 순으로 가장 이른 곳 (find_cut)
    강조 표시·지시어: 예전처럼 그 시각 근처의 쉼. 다만 같은 장면 해설보다 앞서지 않게 한다.
    """
    ends = [sg['end'] for sg in segments]
    spans = [(it, it['explained']) for it in items if it.get('explained')]
    last_scene_cut = 0.0
    for it in sorted(items, key=lambda x: x['t']):
        t = it['t']
        if it.get('scene') and INSERT_AFTER_EXPLANATION and segments:
            limit = t + MAX_INSERT_DELAY_SEC
            sp = it.get('explained')
            if sp and sp[1] > t:
                target, basis = min(sp[1], limit), '강사가 이 판서 설명을 마친 뒤'
            elif sp:
                target, basis = t, '판서 완성 시각 (설명은 완성 전에 끝남)'
            else:
                target, basis = t, '판서 완성 시각 (강사 설명 없음)'
                for _ in range(5):
                    inside = [e for o, (a, e) in spans if o is not it and a < target < e - 0.2]
                    if not inside:
                        break
                    target, basis = min(max(inside), limit), '다른 판서 설명이 끝난 뒤'
            nexts = [a for o, (a, e) in spans if o is not it and a > target + 0.05]
            deadline = min([target + MAX_INSERT_DELAY_SEC] + nexts)
            cut, kind = find_cut(target, deadline, pauses, ends, total, SNAP_TO_PAUSE_SEC)
            # 앞 장면 해설보다 먼저 나오면 순서가 뒤바뀌므로 앞 해설 자리에 붙인다
            if cut < last_scene_cut:
                cut, kind = last_scene_cut, '앞 해설에 이어서'
            last_scene_cut = cut
            it['snapped'] = kind not in ('쉼 없음', '앞 해설에 이어서')
            it['basis'] = f"{basis} · {kind}" + (f" · 설명 {fmt_time(sp[0])}~{fmt_time(sp[1])}"
                                                 if sp else '')
        else:
            cut, it['snapped'] = snap_to_pause(t, pauses, SNAP_TO_PAUSE_SEC)
            it['basis'] = '그 시각 근처 쉼' if it['snapped'] else '그 시각'
            if cut < last_scene_cut:
                cut, it['basis'] = last_scene_cut, '앞 해설에 이어서'
        it['cut'] = min(max(cut, 0.0), total)
    return items


def render_lecture_audio(items, total, pauses, level, audio_dir, segments=None, lecture_db=None):
    """해설 목록 → [강의][해설][강의]... mp3 (+ 챕터, 위치 목록)"""
    # 1) 넣을 위치를 정하고 (place_items), 1초 안에 몰린 해설은 하나로 합친다
    place_items(items, pauses, segments or [], total)
    merged = []
    for it in sorted(items, key=lambda x: x['cut']):
        if merged and it['cut'] - merged[-1]['cut'] < 1.0:
            m = merged[-1]
            m['body'] += ' ' + (COMMENTARY_INTRO + ' ' if it['intro'] and not m['intro'] else '') \
                + it['body']
            m['extra'] += it['extra']
            m['label'] += ' + ' + it['label']
            m['intro'] = m['intro'] or it['intro']
        else:
            merged.append(dict(it))

    # 2) 해설 음성
    clips = []
    fmt = 'aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo'
    chime = None
    if COMMENTARY_CHIME:
        chime = make_chime(os.path.join(audio_dir, 'chime.wav'),
                           lecture_db if lecture_db is not None else -20.0)
    for i, it in enumerate(merged, 1):
        body = ' '.join([it['body']] + it['extra'])
        raw = os.path.join(audio_dir, f"{level}_{i:03d}_tts.mp3")
        path = os.path.join(audio_dir, f"{level}_{i:03d}.mp3")
        it['script'] = commentary_script(body, intro=it['intro'])   # TTS 가 실제로 읽는 문장
        synthesize(it['script'], raw)
        # 해설 크기를 강의 말소리에 맞추고(±12dB까지), 앞에 알림음을 붙인다
        gain = 0.0
        if MATCH_COMMENTARY_LEVEL and lecture_db is not None:
            clip_db = speech_level_db(raw)
            if clip_db is not None:
                gain = max(-12.0, min(12.0, lecture_db - 1 - clip_db))
        if chime:
            graph = (f"[0:a]{fmt},volume={gain:.1f}dB[v];[1:a]{fmt}[c];"
                     f"[c][v]concat=n=2:v=0:a=1[o]")
            run_ffmpeg(['-i', raw, '-i', chime, '-filter_complex', graph, '-map', '[o]',
                        '-c:a', 'libmp3lame', '-b:a', '128k', path])
        else:
            run_ffmpeg(['-i', raw, '-af', f"{fmt},volume={gain:.1f}dB",
                        '-c:a', 'libmp3lame', '-b:a', '128k', path])
        clips.append(path)

    # 3) 강의 조각과 해설을 번갈아 잇는다 (해설 앞뒤로 쉼)
    gap_ms = int(COMMENTARY_GAP_SEC * 1000)
    args = ['-i', VIDEO_PATH] + [x for c in clips for x in ('-i', c)]
    filters, labels = [], []
    bounds = [0.0] + [it['cut'] for it in merged] + [total]
    chapters, pos = [], 0.0
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        if b - a > 0.05:
            filters.append(f"[0:a]atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS,{fmt}[L{i}]")
            labels.append(f"[L{i}]")
            chapters.append((pos, pos + (b - a), f"강의 (원본 {fmt_time(a)}~{fmt_time(b)})"))
            pos += b - a
        if i < len(clips):
            filters.append(f"[{i + 1}:a]{fmt},adelay={gap_ms}|{gap_ms},"
                           f"apad=pad_dur={COMMENTARY_GAP_SEC}[C{i}]")
            labels.append(f"[C{i}]")
            dur = media_duration(clips[i]) + 2 * COMMENTARY_GAP_SEC
            chapters.append((pos, pos + dur, merged[i]['label']))
            merged[i]['at'] = pos
            pos += dur
    filters.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1[out]")

    stem = os.path.splitext(LECTURE_AUDIO_MP3)[0]
    name = LECTURE_AUDIO_MP3 if level == 'detailed' else f"{stem}_{level}.mp3"
    final_mp3 = out(name)
    extra = []
    if MP3_CHAPTERS:
        meta = os.path.join(audio_dir, f"{level}_chapters.txt")
        with open(meta, 'w', encoding='utf-8') as f:
            f.write(";FFMETADATA1\n")
            f.write(f"title={ffmeta_escape(item_stem(VIDEO_PATH) + ' 판서 해설')}\n")
            for a, b, title in chapters:
                f.write(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\n"
                        f"END={int(b * 1000)}\ntitle={ffmeta_escape(title)}\n")
        args += ['-f', 'ffmetadata', '-i', meta]
        extra = ['-map_metadata', str(len(clips) + 1), '-map_chapters', str(len(clips) + 1),
                 '-id3v2_version', '3']
    # 예전 mp3 는 덮어쓰지 않고 mp3_history/ 에 만든 시각을 붙여 남긴다 (전후 비교용)
    if KEEP_OLD_MP3 and os.path.exists(final_mp3):
        hist = out('mp3_history')
        os.makedirs(hist, exist_ok=True)
        stamp = time.strftime('%Y%m%d-%H%M', time.localtime(os.path.getmtime(final_mp3)))
        stem_old, ext_old = os.path.splitext(os.path.basename(final_mp3))
        os.replace(final_mp3, os.path.join(hist, f"{stem_old}_{stamp}{ext_old}"))
    run_ffmpeg(args + ['-filter_complex', ';'.join(filters), '-map', '[out]'] + extra
               + ['-c:a', 'libmp3lame', '-b:a', '128k', final_mp3])

    # 4) 위치 목록
    cue_path = out(os.path.splitext(name)[0] + '_cues.txt')
    with open(cue_path, 'w', encoding='utf-8') as f:
        f.write("결과mp3 위치\t내용\t원본 강의 시각\t해설 방식\t넣은 자리 근거\n")
        for it in merged:
            f.write(f"{fmt_time(it['at'])}\t{it['label']}\t{fmt_time(it['cut'])}"
                    f"\t{it['note']}{' + 지시어 ' + ' / '.join(it['extra']) if it['extra'] else ''}"
                    f"\t{it.get('basis', '')}\n")
    # 같은 내용을 정밀한 시각과 낭독문까지 담아 JSON 으로도 남긴다 (평가 도구 eval_report.py 용)
    with open(os.path.splitext(cue_path)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump([{'at_s': round(it['at'], 2), 'cut_s': round(it['cut'], 2),
                    'scene_s': round(it['t'], 2), 'snapped': bool(it.get('snapped')),
                    'label': it['label'], 'note': it['note'], 'basis': it.get('basis', ''),
                    'text': ' '.join([it.get('body', '')] + list(it.get('extra', []))).strip(),
                    'script': it.get('script', '')}
                   for it in merged], f, ensure_ascii=False, indent=2)

    # 5) 낭독 대본: TTS 가 실제로 읽은 문장 그대로 (시작·끝 알림, 기호 정리 포함)
    script_name = 'narration_script.txt' if level == 'detailed' else f'narration_script_{level}.txt'
    with open(out(script_name), 'w', encoding='utf-8') as f:
        f.write(f"판서 해설 낭독 대본 ({'자세히' if level == 'detailed' else '짧게'})\n")
        f.write(f"영상: {VIDEO_PATH} (원본 {fmt_time(total)}) → {os.path.basename(final_mp3)} "
                f"({fmt_time(pos)})\n")
        f.write(f"해설 {len(merged)}개. [결과 mp3 시각 / 원본 강의 시각] 내용 (해설 방식)\n")
        for i, it in enumerate(merged, 1):
            f.write(f"\n{i}. [{fmt_time(it.get('at', 0))} / {fmt_time(it['cut'])}] "
                    f"{it['label']} ({it['note']})\n   넣은 자리: {it.get('basis', '')}\n"
                    f"{it.get('script', '')}\n")
    print(f"     📝 낭독 대본: {out(script_name)}")
    return final_mp3, cue_path, merged


def run():
    """이 단계를 실행한다 (board_pipeline.py 가 부른다)"""
    if RUN_LECTURE_AUDIO:
        print("\n🎧 [4-2단계] 강의 음성에 판서 해설을 끼워 넣습니다...")

        if not os.path.exists(SCENE_COMMENTARY_FILE):
            print(f"❌ 장면 해설이 없습니다: {SCENE_COMMENTARY_FILE}")
            print("   2-3단계(RUN_SCENES)를 먼저 실행하세요.")
        elif SCENES_MISSING and not ALLOW_PARTIAL_AUDIO:
            print(f"⏸️ 해설이 빠진 장면이 {len(SCENES_MISSING)}개 있어 mp3를 만들지 않습니다.")
            print("   빠진 채로 만든 mp3를 모르고 쓰는 일을 막기 위해서입니다.")
        elif not os.path.exists(VIDEO_PATH):
            print(f"❌ 강의 영상을 찾을 수 없습니다: {VIDEO_PATH}")
        else:
            try:
                with open(SCENE_COMMENTARY_FILE, encoding='utf-8') as f:
                    sc = json.load(f)
                blocks = [b for b in sc['scenes'] if b.get('speech')]
                emphases = sc.get('emphasis', [])
                transcript = load_transcript()
                n_words = sum(len(s.get('words', [])) for s in (transcript or {}).get('segments', []))
                print(f"  📄 장면 해설 {len(blocks)}개, 강조 표시 {len(emphases)}개, "
                      f"강사 말 {n_words}어절")
                audio_dir = out('audio')
                os.makedirs(audio_dir, exist_ok=True)
                total = media_duration(VIDEO_PATH)
                pauses = find_pauses(VIDEO_PATH, mode=PAUSE_MODE, min_sec=PAUSE_MIN_SEC,
                                     noise_db=PAUSE_NOISE_DB, speech_drop_db=PAUSE_SPEECH_DROP_DB,
                                     floor_margin_db=PAUSE_FLOOR_MARGIN_DB)
                print(f"  🔇 강사 음성의 쉼 구간 {len(pauses)}곳")

                segments = (transcript or {}).get('segments', []) \
                    if transcript and same_video(transcript.get('video'), VIDEO_PATH) else []
                lecture_db = speech_level_db(VIDEO_PATH) if MATCH_COMMENTARY_LEVEL or COMMENTARY_CHIME else None
                if INSERT_AFTER_EXPLANATION and segments:
                    n_ai = sum(1 for b in blocks if b.get('explained'))
                    print(f"  🧭 해설 자리: 강사 설명이 끝난 뒤 (AI가 설명 구간을 표시한 장면 "
                          f"{n_ai}/{len(blocks)}개, 나머지는 판서 글자와 강사 말 대조)")
                for level in COMMENTARY_LEVELS:
                    items = build_items(blocks, emphases, level, transcript)
                    mp3, cues, merged = render_lecture_audio(items, total, pauses, level, audio_dir,
                                                             segments, lecture_db)
                    dur = media_duration(mp3)
                    print(f"\n  ✅ [{'자세히' if level == 'detailed' else '짧게'}] 원본 "
                          f"{fmt_time(total)} → {fmt_time(dur)} (원본의 {dur / total:.1f}배): {mp3}")
                    for it in merged:
                        snap = '(쉼에 맞춤)' if it['snapped'] else ''
                        print(f"     {fmt_time(it['at'])}  {it['label']}  ← 원본 "
                              f"{fmt_time(it['cut'])}{snap}  [{it['note']}]")
                        print(f"        넣은 자리: {it.get('basis', '')}")
                        for x in it['extra']:
                            print(f"        + {x}")
                    print(f"     위치 목록: {cues}")
            except ImportError:
                print("❌ TTS 라이브러리가 없습니다: pip install edge-tts")
            except Exception as e:
                print(f"❌ 4-2단계 실패: {e}")
