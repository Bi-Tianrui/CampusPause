"""Explicitly dated local diary drafts. No provider calls or implicit persistence."""

from datetime import timedelta
import re
import unicodedata

from .runtime import day_value

RATINGS = {
    "q4": r"身体精力|体力|(?<!情绪)(?<!认知)(?<!心理)精力",
    "q2": r"睡眠质量|睡眠|睡得",
    "q3": r"专注(?:力|程度)?|认知精力|注意力",
    "q5": r"情绪(?:精力)?|心情",
}
DURATIONS = {"q6_7": "运动|身体活动|锻炼|步行", "q6_6": "社交|和朋友聊天"}
SCORE = r"(?:是|为|给|打|有|打了|评分|:)*([1-5一二两三四五])分(?!钟)"
LENGTH = (
    r"(?:时长|了|共|有|为|:)*"
    r"(?:([0-9]{1,2})个?小时(?:([0-9]{1,2})分(?:钟)?|(半))?|"
    r"([0-9]{1,3})分钟|(半)个?小时|(无|没有))"
)
DIGITS = str.maketrans("一二两三四五", "122345")


def duration_bin(match):
    h, extra, half, m, short, _ = match.groups()
    n = int(h or 0) * 60 + int(extra or 0) + int(m or 0) + 30 * int(bool(half or short))
    if n > 1440 or int(extra or 0) > 59:
        return None
    return 1 if n == 0 else 2 if n < 60 else 3 if n < 120 else 4 if n < 240 else 5 if n <= 480 else 6


def extract_draft(text, day):
    """None means unrelated, an empty dict means an ambiguous or missing day."""
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    requested = re.search("记日记|填日记|记.{0,6}日记|补记|记一下|记录.{0,15}(?:身体|精力|睡眠|日记)", s)
    scores = {}
    for k, pattern in RATINGS.items():
        options = {int(m[1].translate(DIGITS)) for m in re.finditer("(?:" + pattern + ")" + SCORE, s)}
        if options:
            scores[k] = options
    if not scores and (not requested or re.search("不想填|不要填|不填|不想记", s)):
        return None
    yesterday = bool(re.search("昨天|昨晚|昨日", s))
    today = bool(re.search("今天|今日|今晚", s))
    if yesterday == today or re.search("明天|明日|前天|上周|下周|后天", s):
        return {}
    row = {"day": str(day_value(day) - timedelta(days=int(yesterday)))}
    for k, pattern in DURATIONS.items():
        matches = re.finditer("(?:" + pattern + ")" + LENGTH, s.translate(DIGITS))
        scores[k] = {duration_bin(m) for m in matches}
    for k, options in scores.items():
        if len(options) == 1 and None not in options:
            row[k] = next(iter(options))
    return row
