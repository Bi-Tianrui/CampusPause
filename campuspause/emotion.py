"""Subjective diary fields extracted from conversation, kept separate from the questionnaire."""

from datetime import timedelta

from .runtime import FIELDS, day_value

OBJECTIVE = ("q4", "q2", "q6_7", "q6_6")
SUBJECTIVE = ("q3", "q5")
FEELINGS = ("good", "tired", "unknown")
MOODS = ("down", "up", None)


def complete(row):
    return bool(row) and all(k in row for k in FIELDS)


def missing_subjective(row):
    return [k for k in SUBJECTIVE if not row or k not in row]


def validate_score(value):
    if not isinstance(value, dict):
        raise ValueError("情绪评分格式不正确")
    allowed = {"emotion", "focus", "feeling", "mood", "about", "note"}
    if set(value) - allowed:
        raise ValueError("情绪评分含有未知字段")
    emotion, focus = value.get("emotion"), value.get("focus")
    if emotion is None and focus is None:
        return None
    if type(emotion) is not int or not 1 <= emotion <= 5:
        raise ValueError("情绪精力需为 1 到 5 分")
    if type(focus) is not int or not 1 <= focus <= 5:
        raise ValueError("专注程度需为 1 到 5 分")
    feeling = value.get("feeling", "unknown")
    if feeling not in FEELINGS:
        raise ValueError("当下体感无法识别")
    mood = value.get("mood")
    if mood not in MOODS:
        raise ValueError("心情标记无法识别")
    about = value.get("about", "today")
    if about not in ("today", "yesterday"):
        raise ValueError("评分日期只能是今天或昨天")
    note = value.get("note", "")
    if not isinstance(note, str):
        raise ValueError("评分说明格式不正确")
    return dict(emotion=emotion, focus=focus, feeling=feeling, mood=mood, about=about, note=note)


def target_day(ctx, about):
    if about == "yesterday":
        return str(day_value(ctx["day"]) - timedelta(days=1))
    return ctx["day"]


def apply_score(ctx, score):
    """Write extracted subjective scores into the diary loop and the current plan facts."""
    score = validate_score(score)
    day = target_day(ctx, score["about"])
    pending = ctx.setdefault("pending", {})
    rows = {r["day"]: dict(r) for r in ctx["diary"]}
    row = rows.get(day, dict(day=day))
    row["q5"] = score["emotion"]
    row["q3"] = score["focus"]
    if "q4" in row:
        rows[day] = row
        pending.pop(day, None)
        ctx["diary"] = [rows[k] for k in sorted(rows, reverse=True)]
        # Dialogue scores collected before planning stay available for the target day.
        ctx.setdefault("entered", {}).setdefault(day, day)
    else:
        pending[day] = dict(q3=score["focus"], q5=score["emotion"])
    if score["about"] == "today" or score["feeling"] != "unknown":
        if score["feeling"] != "unknown":
            ctx["facts"]["feeling"] = score["feeling"]
        if score["mood"]:
            ctx["facts"]["mood"] = score["mood"]
        elif score["mood"] is None and ctx["facts"].get("mood") == "down" and score["emotion"] >= 4:
            ctx["facts"].pop("mood", None)
    ctx["emotion"] = dict(score, day=day)
    return score


def merge_pending(ctx, row):
    pending = ctx.get("pending", {}).get(row["day"])
    if not pending:
        return row
    merged = dict(row)
    for key in SUBJECTIVE:
        merged.setdefault(key, pending[key])
    ctx["pending"].pop(row["day"], None)
    return merged
