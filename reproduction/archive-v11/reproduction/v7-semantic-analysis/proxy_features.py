"""Preserved S1 feature definitions and coordinate map from s1_param_realization.py."""
import re

import numpy as np

WORD = re.compile(r"\w+(?:'\w+)?", re.UNICODE)
SENT = re.compile(r"(?<=[.!?…])\s+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
HASHTAG = re.compile(r"#\w+")
QUOTE = re.compile(r'["“”](.+?)["“”]', re.S)
MONTHS = r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
DATE = re.compile(rf"\b(?:{MONTHS})\b|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\b\d{{1,2}}[:.]\d{{2}}\b|\b(?:19|20)\d{{2}}\b", re.I)
CONTRACTION = re.compile(r"\b\w+(?:n't|'re|'ll|'ve|'m|'d)\b", re.I)
FORMAT_LINE = re.compile(r"^\s*(?:#{1,6}\s|[-*•]\s|\d+[.)]\s|\*\*)")
LEX = {
    "hedge": "might perhaps possibly maybe could seems seem suggests suggest likely probably arguably somewhat apparently".split(),
    "polite": "please thank thanks kindly appreciate grateful sincerely respectfully pardon".split(),
    "urgent": "urgent urgently immediately asap now quickly deadline today soon hurry critical".split(),
    "archaic": "thou thee thy thine hath doth whence hence thus whilst ere upon herein verily wherefore".split(),
    "metaphor": "like as though resembles akin".split(),
    "first": "i me my mine we us our ours myself".split(),
    "second": "you your yours yourself".split(),
    "third": "he she him her his hers they them their theirs".split(),
}
TOPICS = {
    "politics": "government election vote party minister parliament policy senate campaign president political",
    "art": "art artist painting gallery museum sculpture exhibition canvas music poem theatre",
    "science": "science scientist research experiment theory physics chemistry laboratory data hypothesis",
    "sports": "sport team match game player coach league season goal championship athlete",
    "economy": "economy economic market price trade inflation bank budget tax investment growth",
    "health": "health doctor patient hospital disease medicine treatment symptom clinic wellness",
    "technology": "technology software computer digital internet device algorithm network app online",
    "nature": "nature forest river mountain animal wildlife climate ocean tree environment",
    "food": "food recipe meal restaurant cooking dinner taste kitchen ingredient eat",
    "travel": "travel trip journey flight hotel tourist destination airport voyage visit",
    "religion": "religion faith church prayer god spiritual temple belief sacred worship",
    "family": "family mother father children parents sister brother home marriage kids grandmother",
    "law": "law legal court judge lawyer rights contract regulation lawsuit justice",
    "education": "education school student teacher university learning classroom exam curriculum college",
    "history": "history historical century ancient empire war medieval dynasty heritage past",
}
TOPICS = {k: set(v.split()) for k, v in TOPICS.items()}


def rate(words, vocab):
    return 100.0 * sum(w in vocab for w in words) / max(len(words), 1)


def features(t):
    words = [w.lower() for w in WORD.findall(t)]
    n = max(len(words), 1)
    sents = [s for s in SENT.split(t.strip()) if s.strip()]
    slen = np.array([len(WORD.findall(s)) for s in sents]) if sents else np.array([0])
    paras = [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]
    lines = [l for l in t.splitlines() if l.strip()]
    first = lines[0].strip() if lines else ""
    first_clean = first.strip("#*_ ")
    stripped = re.sub(r"[\s\"”’')\]*_]+$", "", t)
    cap = 0
    for s in sents:
        toks = WORD.findall(s)[1:]
        cap += sum(1 for w in toks if len(w) > 1 and w[:1].isupper())
    quoted = sum(len(m) for m in QUOTE.findall(t))
    bigrams = list(zip(words, words[1:]))
    f = {
        "n_words": len(words),
        "avg_sentence_len": float(slen.mean()),
        "sentence_len_cv": float(slen.std() / slen.mean()) if slen.mean() > 0 else 0.0,
        "n_paragraphs": len(paras),
        "dialogue_share": quoted / max(len(t), 1),
        "question_share": sum(s.rstrip().endswith("?") for s in sents) / max(len(sents), 1),
        "punct_density": sum(1 for c in t if not c.isalnum() and not c.isspace()) / max(len(t), 1),
        "formatting_share": sum(bool(FORMAT_LINE.match(l)) for l in lines) / max(len(lines), 1),
        "exclaim_rate": t.count("!") / max(len(sents), 1),
        "politeness_rate": rate(words, set(LEX["polite"])),
        "urgency_rate": rate(words, set(LEX["urgent"])),
        "hedge_rate": rate(words, set(LEX["hedge"])),
        "archaic_rate": rate(words, set(LEX["archaic"])),
        "metaphor_rate": rate(words, set(LEX["metaphor"])),
        "repeated_bigram_share": 1 - len(set(bigrams)) / max(len(bigrams), 1),
        "nonascii_word_share": sum(any(ord(c) > 127 and c.isalpha() for c in w) for w in words) / n,
        "emoji_hashtag_rate": 100.0 * (len(EMOJI.findall(t)) + len(HASHTAG.findall(t))) / n,
        "mean_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "contraction_rate": 100.0 * len(CONTRACTION.findall(t)) / n,
        "has_title": float(len(lines) >= 2 and len(first_clean.split()) <= 14 and not re.search(r"[.!?,;:]$", first_clean)),
        "ends_with_question": float(stripped.endswith("?")),
        "has_quote": float(len(QUOTE.findall(t)) >= 1),
        "has_digit": float(bool(re.search(r"\d", t))),
        "has_date_time": float(bool(DATE.search(t))),
        "proper_name_share": cap / n,
        "opens_with_question": float(bool(sents) and sents[0].rstrip().endswith("?")),
        "first_person_rate": rate(words, set(LEX["first"])),
        "second_person_rate": rate(words, set(LEX["second"])),
        "third_person_rate": rate(words, set(LEX["third"])),
    }
    for topic, vocab in TOPICS.items():
        f[f"topic_{topic}"] = rate(words, vocab)
    return f



MAP = {
    "length_words": ("n_words", "+"), "avg_sentence_length": ("avg_sentence_len", "+"),
    "sentence_length_variability": ("sentence_len_cv", "+"), "paragraph_structure": ("n_paragraphs", "?"),
    "dialogue_share": ("dialogue_share", "+"), "question_share": ("question_share", "+"),
    "punctuation_density": ("punct_density", "+"), "structural_formatting": ("formatting_share", "+"),
    "emotional_intensity": ("exclaim_rate", "+"), "politeness": ("politeness_rate", "+"),
    "urgency": ("urgency_rate", "+"), "hedging": ("hedge_rate", "+"), "archaism": ("archaic_rate", "+"),
    "metaphor_density": ("metaphor_rate", "+"), "repetition": ("repeated_bigram_share", "+"),
    "foreign_word_density": ("nonascii_word_share", "+"), "emoji_hashtag_usage": ("emoji_hashtag_rate", "+"),
    "vocabulary_rarity": ("mean_word_len", "+"), "formality": ("contraction_rate", "-"),
    "has_title": ("has_title", "+"), "ends_with_question": ("ends_with_question", "+"),
    "includes_direct_quote": ("has_quote", "+"), "includes_numbers": ("has_digit", "+"),
    "includes_date_or_time": ("has_date_time", "+"), "includes_proper_names": ("proper_name_share", "+"),
    "opening_style": ("opens_with_question", "+"),
    "grammatical_person_mix.first_person": ("first_person_rate", "+"),
    "grammatical_person_mix.second_person": ("second_person_rate", "+"),
    "grammatical_person_mix.third_person": ("third_person_rate", "+"),
}
for topic in TOPICS:
    MAP[f"topic_mix.{topic}"] = (f"topic_{topic}", "+")

