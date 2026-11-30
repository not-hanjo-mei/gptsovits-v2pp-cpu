#!/usr/bin/env python3
"""Export the runtime-extraction assets from a Genie-TTS environment.

Subcommands (each is one of the former standalone exporters, moved
verbatim; its imports run inside the subcommand, so this file imports
cleanly without the Genie environment):

  chn   SITE_PACKAGES GENIE_DATA_DIR OUTDIR   Chinese G2P assets
  eng   GENIE_DATA_DIR OUTDIR                 English G2P assets
  g2pm  SITE_PACKAGES OUTDIR [--emotions F]   g2pM model asset

See REFEXTRACT_ASSETS.md for the full asset layout and build order.
"""
import sys


# ==================================================================
# chn  (from export_chn_g2p.py)
# ==================================================================
def main_chn():
    """Export the Chinese G2P data assets for the C++ port
    (engine/src/chn_g2p.h and friends): jieba posseg/finalseg
    HMM tables, the tone-sandhi/erhua word sets, the polyphonic
    correction dict, the traditional->simplified map,
    symbols_v2, and pypinyin's dictionaries. All outputs are
    plain data files; pickle is read only here, at build time.

    Usage:
      export_chn_g2p.py SITE_PACKAGES GENIE_DATA_DIR OUTDIR

    SITE_PACKAGES is the site-packages dir of a Python env with
    genie_tts, jieba_fast and pypinyin installed (Genie-TTS's
    venv works). GENIE_DATA_DIR is Genie's data directory (it
    holds G2P/ChineseG2P/polyphonic.pickle). Outputs:
      jieba_posseg.bin (JPS1), finalseg.bin (FSG1),
      sandhi.bin (SHD1), polyphonic.bin (PPD1), t2s.bin (T2S1),
      symbols_v2.txt, pypinyin.bin (PYP1)
    Formats are documented by their loaders in engine/src/.
    """
    __doc__ = main_chn.__doc__
    import os
    import pickle
    import struct
    import sys

    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    VENV = sys.argv[1]
    GENIE_DATA = sys.argv[2]
    OUT = sys.argv[3]
    os.environ.setdefault("GENIE_DATA_DIR", GENIE_DATA)
    sys.path.insert(0, VENV)


    def w_str(buf, s):
        b = s.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b
        return buf


    # ---------- jieba posseg tables ----------
    from jieba_fast.posseg.char_state_tab import P as char_state_tab
    from jieba_fast.posseg.prob_start import P as start_p
    from jieba_fast.posseg.prob_trans import P as trans_p
    from jieba_fast.posseg.prob_emit import P as emit_p

    states = []
    state_id = {}


    def sid(st):
        if st not in state_id:
            state_id[st] = len(states)
            states.append(st)
        return state_id[st]


    for v in char_state_tab.values():
        for st in v:
            sid(st)
    for st in start_p:
        sid(st)
    for st, m in trans_p.items():
        sid(st)
        for t in m:
            sid(t)
    for st in emit_p:
        sid(st)
    print("posseg states:", len(states))

    buf = bytearray(b"JPS1")
    buf += struct.pack("<I", len(states))
    for pos, tag in states:
        buf += struct.pack("<B", ord(pos))
        buf = w_str(buf, tag)
    buf += struct.pack("<I", len(char_state_tab))
    for ch, sts in char_state_tab.items():
        assert len(ch) == 1
        buf += struct.pack("<IH", ord(ch), len(sts))
        for st in sts:
            buf += struct.pack("<I", state_id[st])
    buf += struct.pack("<I", len(states))
    for st in states:
        if st in start_p:
            buf += struct.pack("<Bd", 1, start_p[st])
        else:
            buf += struct.pack("<Bd", 0, 0.0)
    buf += struct.pack("<I", len(states))
    for st in states:
        m = trans_p.get(st, {})
        buf += struct.pack("<I", len(m))
        for t, v in m.items():
            buf += struct.pack("<Id", state_id[t], v)
    buf += struct.pack("<I", len(trans_p))
    for st in trans_p:
        buf += struct.pack("<I", state_id[st])
    buf += struct.pack("<I", len(states))
    for st in states:
        m = emit_p.get(st, {})
        buf += struct.pack("<I", len(m))
        for ch, v in m.items():
            assert len(ch) == 1
            buf += struct.pack("<Id", ord(ch), v)
    open(f"{OUT}/jieba_posseg.bin", "wb").write(buf)
    print("jieba_posseg.bin:", len(buf))

    # ---------- jieba finalseg tables (for cut_for_search) ----------
    from jieba_fast.finalseg.prob_start import P as fs_start
    from jieba_fast.finalseg.prob_trans import P as fs_trans
    from jieba_fast.finalseg.prob_emit import P as fs_emit

    BMES = "BMES"
    buf = bytearray(b"FSG1")
    for s in BMES:
        buf += struct.pack("<Bd", 1 if s in fs_start else 0, fs_start.get(s, 0.0))
    for a in BMES:
        for b in BMES:
            v = fs_trans.get(a, {}).get(b)
            buf += struct.pack("<Bd", 1 if v is not None else 0, v if v is not None else 0.0)
    for s in BMES:
        m = fs_emit.get(s, {})
        buf += struct.pack("<I", len(m))
        for ch, v in m.items():
            assert len(ch) == 1
            buf += struct.pack("<Id", ord(ch), v)
    open(f"{OUT}/finalseg.bin", "wb").write(buf)
    print("finalseg.bin:", len(buf))

    # ---------- ToneSandhi / Erhua word sets ----------
    from genie_tts.G2P.Chinese.ToneSandhi import ToneSandhi
    from genie_tts.G2P.Chinese.Erhua import ErhuaProcessor

    ts = ToneSandhi()
    ep = ErhuaProcessor()
    buf = bytearray(b"SHD1")
    for s in (sorted(ts.must_neural_tone_words), sorted(ts.must_not_neural_tone_words),
              sorted(ep.must_erhua), sorted(ep.not_erhua)):
        buf += struct.pack("<I", len(s))
        for w in s:
            buf = w_str(buf, w)
    open(f"{OUT}/sandhi.bin", "wb").write(buf)
    print("sandhi.bin:", len(buf))

    # ---------- polyphonic correction dict ----------
    with open(f"{GENIE_DATA}/G2P/ChineseG2P/polyphonic.pickle", "rb") as f:
        pp = pickle.load(f)
    print("polyphonic entries:", len(pp))
    buf = bytearray(b"PPD1")
    buf += struct.pack("<I", len(pp))
    for word, prons in pp.items():
        buf = w_str(buf, word)
        buf += struct.pack("<B", len(prons))
        for p in prons:
            buf = w_str(buf, p)
    open(f"{OUT}/polyphonic.bin", "wb").write(buf)
    print("polyphonic.bin:", len(buf))

    # ---------- traditional -> simplified ----------
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "char_convert", f"{VENV}/genie_tts/G2P/Chinese/Normalization/char_convert.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    simp = cc.simplified_charcters
    trad = None
    for name in dir(cc):
        if "traditional" in name:
            trad = getattr(cc, name)
    assert trad is not None and len(trad) == len(simp)
    buf = bytearray(b"T2S1")
    buf += struct.pack("<I", len(simp))
    for t, s in zip(trad, simp):
        buf += struct.pack("<II", ord(t), ord(s))
    open(f"{OUT}/t2s.bin", "wb").write(buf)
    print("t2s.bin:", len(buf))

    # ---------- symbols_v2 ----------
    from genie_tts.G2P.SymbolsV2 import symbols_v2

    with open(f"{OUT}/symbols_v2.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(symbols_v2) + "\n")
    print("symbols_v2:", len(symbols_v2))

    # ---------- pypinyin ----------
    from pypinyin.constants import PHRASES_DICT, PINYIN_DICT
    from pypinyin.phonetic_symbol import phonetic_symbol

    print("pinyin_dict:", len(PINYIN_DICT), "phrases:", len(PHRASES_DICT),
          "phonetic symbols:", len(phonetic_symbol))
    buf = bytearray(b"PYP1")
    buf += struct.pack("<I", len(PINYIN_DICT))
    for cp, v in PINYIN_DICT.items():
        prons = v.split(",")
        buf += struct.pack("<IB", cp, len(prons))
        for p in prons:
            buf = w_str(buf, p)
    buf += struct.pack("<I", len(PHRASES_DICT))
    for word, per_char in PHRASES_DICT.items():
        buf = w_str(buf, word)
        buf += struct.pack("<B", len(per_char))
        for prons in per_char:
            buf += struct.pack("<B", len(prons))
            for p in prons:
                buf = w_str(buf, p)
    buf += struct.pack("<I", len(phonetic_symbol))
    for sym, rep in phonetic_symbol.items():
        buf = w_str(buf, sym)
        buf = w_str(buf, rep)
    open(f"{OUT}/pypinyin.bin", "wb").write(buf)
    print("pypinyin.bin:", len(buf))


# ==================================================================
# eng  (from export_eng_g2p.py)
# ==================================================================
def main_eng():
    """Export the English G2P data assets for the C++ port
    (engine/src/eng_g2p.h): the merged CMU dictionary (cache
    pickle updated by the hot dict, minus the six removals in
    EnglishG2P.py), the name dictionary, and the OOV GRU
    weights from checkpoint20.npz. Pickle/npz are read only
    here, at build time; the engine loads the plain ENG1
    binary. Only each word's first pronunciation is stored --
    that is all EnglishG2P ever uses.

    Also writes tagger.bin: the averaged-perceptron tagger's
    classes/tagdict/weights flattened from its JSON files
    (loading the 5.5 MB weights JSON in the engine costs more
    memory than the model itself). The wordsegment tables are
    already plain text: copy them verbatim (see
    tools/REFEXTRACT_ASSETS.md).

    Usage:
      export_eng_g2p.py GENIE_DATA_DIR OUTDIR

    eng.bin layout (little-endian):
      magic 'ENG1'
      cmu:      u32 n; per entry u16 word_len + word,
                u8 n_ph, per phone u16 len + phone
      namedict: same again
      weights:  u32 n; per entry u16 name_len + name,
                u8 dtype (0=f32, 1=f64), u8 ndim,
                ndim * u32 dims, raw data

    tagger.bin layout (little-endian):
      magic 'PTG1'
      classes:  u32 n; per entry u16 len + string
      tagdict:  u32 n; per entry u16 len + word, u16 len + tag
      weights:  u32 n_features; per feature u16 len + string,
                u32 n; per entry u16 class_index, f64 weight
    """
    __doc__ = main_eng.__doc__
    import os
    import pickle
    import re
    import struct
    import sys

    import numpy as np

    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    D = os.path.join(sys.argv[1], "G2P", "EnglishG2P")
    OUT = sys.argv[2]


    def read_cmu_dict(path):
        g2p_dict = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(";;;"):
                    continue
                parts = re.split(r"\s+", line, maxsplit=1)
                if len(parts) < 2:
                    continue
                word, pron_str = parts[0].lower(), parts[1]
                pron = pron_str.split(" ")
                word = re.sub(r"\(\d+\)$", "", word)
                if word not in g2p_dict:
                    g2p_dict[word] = [pron]
        return g2p_dict


    with open(os.path.join(D, "engdict_cache.pickle"), "rb") as f:
        cmu = pickle.load(f)
    hot = read_cmu_dict(os.path.join(D, "engdict-hot.rep"))
    if hot:
        cmu.update(hot)
    for word in ["ae", "ai", "ar", "ios", "hud", "os"]:
        cmu.pop(word, None)
    with open(os.path.join(D, "namedict_cache.pickle"), "rb") as f:
        namedict = pickle.load(f)
    print("cmu:", len(cmu), "namedict:", len(namedict))

    buf = bytearray(b"ENG1")


    def w_dict(d):
        nonlocal buf
        buf += struct.pack("<I", len(d))
        for word, prons in d.items():
            pron = prons[0]
            b = word.encode("utf-8")
            buf += struct.pack("<H", len(b)) + b
            buf += struct.pack("<B", len(pron))
            for ph in pron:
                pb = ph.encode("utf-8")
                buf += struct.pack("<H", len(pb)) + pb


    w_dict(cmu)
    w_dict(namedict)

    variables = np.load(os.path.join(D, "checkpoint20.npz"))
    names = sorted(variables.files)
    print("weights:", [(n, variables[n].shape, str(variables[n].dtype)) for n in names])
    buf += struct.pack("<I", len(names))
    for name in names:
        arr = np.ascontiguousarray(variables[name])
        dt = 0 if arr.dtype == np.float32 else 1 if arr.dtype == np.float64 else None
        assert dt is not None, (name, arr.dtype)
        b = name.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b + struct.pack("<BB", dt, arr.ndim)
        for dim in arr.shape:
            buf += struct.pack("<I", dim)
        buf += arr.tobytes()
    with open(os.path.join(OUT, "eng.bin"), "wb") as f:
        f.write(buf)
    print("eng.bin bytes:", len(buf))

    # ---------- perceptron tagger (JSON -> flat binary) ----------
    import json

    TD = os.path.join(D, "taggers", "averaged_perceptron_tagger_eng")
    base = "averaged_perceptron_tagger_eng"
    with open(os.path.join(TD, f"{base}.classes.json")) as f:
        classes = json.load(f)
    with open(os.path.join(TD, f"{base}.tagdict.json")) as f:
        tagdict = json.load(f)
    with open(os.path.join(TD, f"{base}.weights.json")) as f:
        weights = json.load(f)
    print("tagger classes:", len(classes), "tagdict:", len(tagdict), "features:", len(weights))
    cls_id = {c: i for i, c in enumerate(classes)}
    buf = bytearray(b"PTG1")


    def w_str2(b, s):
        e = s.encode("utf-8")
        b += struct.pack("<H", len(e)) + e
        return b


    buf += struct.pack("<I", len(classes))
    for c in classes:
        buf = w_str2(buf, c)
    buf += struct.pack("<I", len(tagdict))
    for w, t in tagdict.items():
        buf = w_str2(buf, w)
        buf = w_str2(buf, t)
    buf += struct.pack("<I", len(weights))
    for feat, tw in weights.items():
        buf = w_str2(buf, feat)
        buf += struct.pack("<I", len(tw))
        for t, v in tw.items():
            buf += struct.pack("<Hd", cls_id[t], v)
    with open(os.path.join(OUT, "tagger.bin"), "wb") as f:
        f.write(buf)
    print("tagger.bin bytes:", len(buf))


# ==================================================================
# g2pm  (from export_g2pm.py)
# ==================================================================
def main_g2pm():
    """Export g2pM's pickle data to the plain binary asset the
    C++ Chinese G2P loads (engine/src/g2pm.h), plus an optional
    pinyin oracle for the port check.

    The g2pM package ships its model as pickles; unpickling is a
    build-time-only step here -- the engine never sees pickle.

    Usage:
      export_g2pm.py SITE_PACKAGES OUTDIR [--emotions EMOTIONS.json]

    SITE_PACKAGES is the site-packages dir of a Python env with
    g2pM installed (Genie-TTS's venv works). OUTDIR receives
    g2pm.bin (and g2pm_oracle.jsonl when --emotions is given).

    g2pm.bin layout (all little-endian):
      magic 'G2PM', u32 version=1
      cedict: u32 n; per entry: u32 codepoint, u8 n_prons,
              per pron: u16 len + utf8
      char2idx: u32 n; per entry: u16 key_len + key utf8, i32 idx
      idx2class: u32 n; per entry: u16 len + utf8 (index = position)
      weights: u32 n; per entry: u16 name_len + name, u8 dtype
              (0=f32, 1=f64), u8 ndim, ndim * u32 dims, raw data
    """
    __doc__ = main_g2pm.__doc__
    import json
    import pickle
    import struct
    import sys

    import numpy as np

    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    SITE = sys.argv[1]
    OUT = sys.argv[2]
    PKG = f"{SITE}/g2pM"
    EMOTIONS = None
    if "--emotions" in sys.argv:
        EMOTIONS = sys.argv[sys.argv.index("--emotions") + 1]


    def load(name):
        with open(f"{PKG}/{name}", "rb") as f:
            return pickle.load(f)


    cedict = load("digest_cedict.pkl")
    char2idx = load("char2idx.pkl")
    class2idx = load("class2idx.pkl")
    ckpt = load("np_ckpt.pkl")

    print("cedict chars:", len(cedict))
    print("char2idx:", len(char2idx), "classes:", len(class2idx))
    for k, v in ckpt.items():
        print("weight", k, v.shape, v.dtype)

    idx2class = [None] * len(class2idx)
    for pron, idx in class2idx.items():
        idx2class[idx] = pron

    buf = bytearray()
    buf += b"G2PM" + struct.pack("<I", 1)
    buf += struct.pack("<I", len(cedict))
    for ch, prons in cedict.items():
        assert len(ch) == 1
        buf += struct.pack("<IB", ord(ch), len(prons))
        for p in prons:
            b = p.encode("utf-8")
            buf += struct.pack("<H", len(b)) + b
    buf += struct.pack("<I", len(char2idx))
    for k, v in char2idx.items():
        b = k.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b + struct.pack("<i", v)
    buf += struct.pack("<I", len(idx2class))
    for p in idx2class:
        b = p.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b
    buf += struct.pack("<I", len(ckpt))
    for name, arr in ckpt.items():
        arr = np.ascontiguousarray(arr)
        dt = 0 if arr.dtype == np.float32 else 1 if arr.dtype == np.float64 else None
        assert dt is not None, (name, arr.dtype)
        b = name.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b + struct.pack("<BB", dt, arr.ndim)
        for d in arr.shape:
            buf += struct.pack("<I", d)
        buf += arr.tobytes()
    with open(f"{OUT}/g2pm.bin", "wb") as f:
        f.write(buf)
    print("g2pm.bin bytes:", len(buf))

    if EMOTIONS:
        sys.path.insert(0, SITE)
        from g2pM import G2pM

        g = G2pM()
        texts = []
        emo = json.load(open(EMOTIONS))
        for k, v in emo.items():
            if not k.startswith("_"):
                texts.append(v["text"])
        texts += [
            "欢迎来到梦神之城,我是这边的引路人,小樱.",
            "他还行了吗?银行行长不行了.",
            "重庆市长江大桥的重量很重要.",
            "音乐快乐,长大成长,长短长短.",
            "得到的东西,觉得很好,觉悟.",
            "我看著你,你看著我.",
            "嗯,啊,哦.",
        ]
        with open(f"{OUT}/g2pm_oracle.jsonl", "w", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps({"text": t, "pinyins": g(t, char_split=True)}, ensure_ascii=False) + "\n")
        print("oracle cases:", len(texts))




# ====================================================================
# dispatcher
# ====================================================================

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    cmd, rest = sys.argv[1], sys.argv[2:]
    fns = {"chn": main_chn, "eng": main_eng, "g2pm": main_g2pm}
    if cmd not in fns:
        print(__doc__)
        sys.exit(f"unknown subcommand {cmd!r}")
    old = sys.argv
    sys.argv = [f"export_{cmd}_g2p.py" if cmd != "g2pm" else "export_g2pm.py"] + rest
    try:
        fns[cmd]()
    finally:
        sys.argv = old


if __name__ == "__main__":
    main()
