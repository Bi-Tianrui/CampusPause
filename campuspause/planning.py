"""Enumerate feasible alternatives first. Only then rank comparable options."""

from dataclasses import dataclass

from .clock import clock, minutes


@dataclass(frozen=True)
class Activity:
    title: str
    duration: int
    travel: int = 0
    prep: int = 0
    outside: bool = False
    group: bool = False
    short: bool = False


CATALOG = {
    "rest": Activity("安静休息", 15),
    "pause": Activity("原地歇一会儿", 5, short=True),
    "stretch": Activity("室内舒展", 10, short=True),
    "read": Activity("读几页书", 20),
    "study": Activity("专注自习", 25),
    "review": Activity("整理笔记", 10, short=True),
    "chat": Activity("找朋友聊聊", 15, group=True),
    "meal": Activity("去食堂吃饭", 25, 10),
    "coffee": Activity("去喝杯咖啡", 15, 10),
    "run": Activity("操场慢跑", 20, 10, 10, outside=True),
    "cycle": Activity("校园骑行", 25, 10, 5, outside=True),
    "basketball": Activity("和同学打篮球", 30, 10, 10, outside=True, group=True),
    "badminton": Activity("打羽毛球", 30, 10, 10, group=True),
    "gym": Activity("去健身房", 30, 10, 15),
    "music": Activity("听一会儿音乐", 10, short=True),
    "custom": Activity("自定活动", 25),
    "swim": Activity("去泳池游泳", 40, 20, 30),
    "walk_fixed": Activity("在校园散步", 15, 10, outside=True),
    "long_walk": Activity("走校园大圈", 20, 10, outside=True),
    "short_walk": Activity("走校园小圈", 10, 10, outside=True, short=True),
}


def _schedule(kind, facts, begin, available):
    item = CATALOG[kind]
    requested = facts.get("activity")
    targeted = requested == kind or (
        requested == "walk" and (kind.endswith("_walk") or kind == "walk_fixed")
    )

    def value(key):
        return facts[key] if targeted and facts.get(key) is not None else getattr(item, key)

    travel, prep, duration = value("travel"), value("prep"), value("duration")
    title = facts.get("custom_title", "自定活动") if kind == "custom" else item.title
    conditions = []
    estimated = [k for k in ("travel", "prep", "duration") if not targeted or facts.get(k) is None]
    if item.outside and facts.get("wet_now") is False:
        conditions.append("以你刚才的现场观察为参考，出发前请再确认天气")
    if kind == "swim" and facts.get("pool") != "open":
        conditions.append("请先确认泳池开放")
    if kind in ("badminton", "gym"):
        conditions.append("请先确认场地可用")
    if item.group:
        conditions.append("需先确认同伴有空")
    if travel and (not targeted or facts.get("travel") is None):
        conditions.append(f"往返按 {travel} 分钟估算")
    if prep and (not targeted or facts.get("prep") is None):
        conditions.append(f"准备和收尾按 {prep} 分钟估算")
    total = travel + prep + duration
    base = dict(kind=kind, title=title, total=total, outside=item.outside, group=item.group)
    if total > available:
        missing = total - available
        return None, dict(base, shortage=missing, reason=f"需要 {total} 分钟，还差 {missing} 分钟")
    timeline = []
    cursor = begin
    for tag, n in [
        ("去程", travel // 2),
        ("准备", prep // 2),
        (title, duration),
        ("收尾", prep - prep // 2),
        ("返程", travel - travel // 2),
    ]:
        if n:
            timeline.append(dict(label=tag, minutes=n, start=clock(cursor), end=clock(cursor + n)))
            cursor += n
    return dict(
        base,
        travel=travel,
        prep=prep,
        duration=duration,
        spare=available - total,
        conditions=conditions,
        estimated=estimated,
        return_at=clock(cursor),
        timeline=timeline,
    ), None


ACTIVITIES = tuple(k for k in CATALOG if k not in ("long_walk", "short_walk", "walk_fixed")) + (
    "walk",
    "auto",
)
INSIDE = ("read", "study", "review", "rest", "pause", "music", "stretch", "chat", "custom")


def _choices(facts):
    activity = facts.get("activity", "auto")
    if activity not in ACTIVITIES:
        raise ValueError("未知活动")
    options = []
    if activity not in ("auto", "walk"):
        options.append(activity)
    alt = facts.get("alternative")
    if alt == "walk" and facts.get("place") != "inside":
        options += ["long_walk", "short_walk"]
    elif alt in CATALOG:
        options.append(alt)
    if activity == "study":
        options += ["review", "read"]
    elif activity == "rest":
        options += ["music", "pause"]
    elif activity == "read":
        options += ["review", "music"]
    elif activity == "chat":
        options += ["music"]
    if activity not in INSIDE and facts.get("place") != "inside":
        options += ["long_walk", "short_walk"]
    if facts.get("company") == "together":
        options += ["chat"]
    if facts.get("feeling") == "tired" or facts.get("mood") == "down":
        options += ["rest", "music"]
    options += ["stretch", "read", "rest", "pause"]
    if activity == "walk" and facts.get("duration"):
        # One walking time means one route, even if two defaults are available.
        options = ["walk_fixed" if k.endswith("_walk") else k for k in options]
    return list(dict.fromkeys(options))


def _exclude(kind, facts, weather):
    avoid = facts.get("avoid", [])
    if kind in avoid or ((kind.endswith("_walk") or kind == "walk_fixed") and "walk" in avoid):
        return "本次已排除"
    if kind == "swim" and facts.get("pool") == "closed":
        return "泳池暂不可用"
    item = CATALOG[kind]
    if item.group and facts.get("company") == "solo":
        return "希望独处"
    if item.outside:
        if facts.get("place") == "inside":
            return "只考虑室内"
        if facts.get("wet_now"):
            return "根据你说的现场降雨，先选室内"
        if not weather or weather.get("wet") is None:
            if facts.get("wet_now") is not False or weather is not None:
                return "天气未确认，先选室内"
        elif weather["wet"]:
            return "时段内有降水可能，先选室内"
    return None


def plan(facts, energy, weather):
    begin, limit = minutes(facts["start"]), minutes(facts["end"])
    buffer = facts.get("buffer", 0)
    available = limit - begin - buffer
    options = []
    excluded = []
    if limit <= begin:
        raise ValueError("同日出发时间必须早于截止时间")
    for k in ("buffer", "travel", "prep", "duration"):
        n = facts.get(k)
        if n is not None and (type(n) is not int or not int(k == "duration") <= n <= 720):
            raise ValueError("请检查时间开销")
    candidates = _choices(facts)
    for kind in candidates:
        skip = _exclude(kind, facts, weather)
        if skip:
            excluded.append(dict(kind=kind, title=CATALOG[kind].title, reason=skip))
            continue
        option, failure = _schedule(kind, facts, begin, available)
        if option:
            options.append(option)
        else:
            excluded.append(failure)
    initial = [v["kind"] for v in options[:2]]
    preferred = candidates[0] if candidates else None
    preference = facts.get("preference", "auto")
    feeling = facts.get("feeling", "unknown")
    reason = "standard"
    if preference in ("short", "long"):
        reason = "preference"
        short = preference == "short"
    elif feeling in ("tired", "good"):
        reason = "feeling"
        short = feeling == "tired"
    elif facts.get("day_review") in ("low", "other"):
        reason = "diary"
        short = facts["day_review"] == "low"
    elif energy and energy.get("short_first"):
        reason = "forecast"
        short = True
    else:
        short = False
    if short:
        kinds = [o["kind"] for o in options]
        for longer, briefer in [("long_walk", "short_walk")]:
            if longer in kinds and briefer in kinds and kinds.index(longer) < kinds.index(briefer):
                i, j = kinds.index(longer), kinds.index(briefer)
                if options[i]["total"] > options[j]["total"]:
                    options[i], options[j] = options[j], options[i]
    changed = initial != [v["kind"] for v in options[:2]]
    return dict(
        available=available,
        start=facts["start"],
        end=facts["end"],
        buffer=buffer,
        changed_by_model=changed and reason == "forecast",
        reason=reason,
        requested=preferred,
        standard_order=initial,
        options=options,
        excluded=excluded,
        first=options[0] if options else None,
        backup=options[1] if len(options) > 1 else None,
    )
