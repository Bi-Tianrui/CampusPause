"""Local timing constraints. No model is allowed to guess a missing leg."""

from copy import deepcopy

from .clock import clock, minutes

PAIRS = {"travel": ("outbound", "inbound"), "prep": ("before", "after")}
WALKS = ("long_walk", "short_walk")
COST_FIELDS = (
    "duration",
    "travel",
    "prep",
    "legs",
    "shorter",
    "walk_choices",
    "walk_minutes",
    "library",
)
EXTRAS = (
    "latest",
    "pool_hours",
    "pending_event",
    "legs",
    "shorter",
    "walk_minutes",
    "walk_choices",
)


def merge_costs(old, updates):
    """An explicit new total supersedes old legs. A leg edit preserves its sibling."""
    merged = {**old, **updates}
    legs = dict(old.get("legs", {}))
    details = updates.get("legs", {})
    for total, keys in PAIRS.items():
        if total in updates and not any(k in details for k in keys):
            for k in keys:
                legs.pop(k, None)
        elif any(k in details for k in keys):
            legs.update({k: details[k] for k in keys if k in details})
            if all(k in legs for k in keys):
                merged[total] = sum(legs[k] for k in keys)
            else:
                merged.pop(total, None)
    if legs:
        merged["legs"] = legs
    else:
        merged.pop("legs", None)
    if updates.get("walk_minutes"):
        merged["walk_minutes"] = {**old.get("walk_minutes", {}), **updates["walk_minutes"]}
    if "duration" in updates and "shorter" not in updates:
        if updates["duration"] != old.get("duration"):
            merged.pop("shorter", None)
    return merged


def question(facts):
    """When exact timing is requested, ask for minutes, never for identifiers."""
    if facts.get("pending_event"):
        return f"还不知道{facts['pending_event']}占用哪段时间，暂时不能确认能否连续安排。请告诉我几点开始、几点结束。"
    if (
        facts.get("check_visit")
        and facts.get("activity") == "swim"
        and facts.get("pool") != "closed"
    ):
        missing = [
            label
            for key, label in (("travel", "往返"), ("prep", "更衣和收尾"))
            if facts.get(key) is None and not any(k in facts.get("legs", {}) for k in PAIRS[key])
        ]
        if missing:
            return (
                "水中时间不含往返和更衣，暂时不能确认能否排下。请补充"
                + "、".join(missing)
                + "各用几分钟，并确认泳池是否开放。"
            )
    for prefix, costs in (("", facts), ("备选的", facts.get("alternative_costs", {}))):
        legs = costs.get("legs", {})
        exact = not prefix and facts.get("latest")
        if (exact and costs.get("travel") is None) or (("outbound" in legs) != ("inbound" in legs)):
            missing = "和".join(
                label for k, label in zip(PAIRS["travel"], ("去程", "返程")) if k not in legs
            )
            return f"还缺{prefix}{missing}用时，暂时不能确定最晚时间。请只补充各段分钟数，在原地可说“不用赶路”。"
        if ("before" in legs) != ("after" in legs):
            missing = "准备" if "before" not in legs else "收尾"
            return f"还缺{prefix}{missing}用时，需要几分钟？如果不需要，可以说“{missing} 0 分钟”。"
        if (
            exact
            and costs.get("travel")
            and "inbound" not in legs
            and (exact == "leave" or (costs.get("activity") == "swim" and costs.get("pool_hours")))
        ):
            return "要按返程和开放时段倒推最晚时间，还需要知道去程和返程各几分钟。"
    return None


def validate_costs(costs, *, allow_partial=False):
    for key in ("buffer", "travel", "prep", "duration"):
        n = costs.get(key)
        if n is not None and not (type(n) is int and int(key == "duration") <= n <= 720):
            raise ValueError(
                "请核对时间。活动需 1 到 720 分钟，往返、准备和预留各为 0 到 720 分钟。"
            )
    legs = costs.get("legs", {})
    if not isinstance(legs, dict) or legs.keys() - {"outbound", "inbound", "before", "after"}:
        raise ValueError("请检查分段耗时")
    for key, keys in PAIRS.items():
        if not any(k in legs for k in keys):
            continue
        if (
            allow_partial
            and len(set(keys) & legs.keys()) == 1
            and all(type(legs[k]) is int and 0 <= legs[k] <= 720 for k in keys if k in legs)
        ):
            continue
        if not all(type(legs.get(k)) is int and 0 <= legs[k] <= 720 for k in keys):
            raise ValueError("请分别给出两段有效耗时")
        if sum(legs[k] for k in keys) != costs.get(key):
            raise ValueError("分段耗时与合计不一致")
    if "shorter" in costs and not (
        type(costs["shorter"]) is int
        and 1 <= costs["shorter"] < (costs.get("duration") or 0) <= 720
    ):
        raise ValueError("替代时长必须短于原时长")
    sizes = costs.get("walk_minutes", {})
    choices = costs.get("walk_choices", [])
    if (
        not isinstance(sizes, dict)
        or not isinstance(choices, list)
        or len(choices) > 2
        or any(k not in WALKS or type(v) is not int or not 1 <= v <= 720 for k, v in sizes.items())
        or any(k not in WALKS for k in choices)
    ):
        raise ValueError("请检查散步圈数和时长")
    hours = costs.get("pool_hours")
    if hours is not None and (
        not isinstance(hours, dict)
        or set(hours) != {"start", "end"}
        or minutes(hours["start"]) >= minutes(hours["end"])
    ):
        raise ValueError("请检查泳池的同日开放时间")


FORM_TIMING = (
    "latest",
    "shorter",
    "walk_loop",
    "pool_hours",
    "legs",
    "no_backup",
    "clear_shorter",
    "exclusive",
)


def check_form(u):
    """Check client detail and derive missing totals, never overwrite a conflict."""
    if "clear_shorter" in u and (u["clear_shorter"] is not True or "shorter" in u):
        raise ValueError("请重新核对替代时长")
    if "latest" in u and u["latest"] not in ("depart", "leave", "none"):
        raise ValueError("请选择需要倒推的时间")
    if any(k in u and type(u[k]) is not bool for k in ("no_backup", "exclusive")):
        raise ValueError("请检查备选设置")
    if u.get("no_backup") and u.get("alternative"):
        raise ValueError("请取消指定的备选或允许提供备选")
    if u.get("no_backup") and u["activity"] != "auto":
        u["exclusive"] = True
    if "walk_loop" in u and (u["activity"] != "walk" or u["walk_loop"] not in (*WALKS, "any")):
        raise ValueError("请选择有效的散步路线")
    if u.get("pool_hours") is not None and "swim" not in (u["activity"], u.get("alternative")):
        raise ValueError("开放时间仅适用于泳池")
    legs = u.get("legs", {})
    if isinstance(legs, dict):
        for total, pair in PAIRS.items():
            if all(type(legs.get(k)) is int for k in pair):
                u.setdefault(total, sum(legs[k] for k in pair))
    validate_costs(u)


def form_timing(prior, submitted, same_scope):
    """Preserve the cost breakdown for a time-only edit; an explicit empty
    detail object asks to clear the split. No arbitrary nested state is merged."""
    u = deepcopy(submitted)
    same = prior.get("activity") == u["activity"] and same_scope
    if same and "legs" not in u:
        legs = prior.get("legs", {})
        kept = {}
        for total, pair in PAIRS.items():
            if u.get(total) == prior.get(total):
                kept.update({k: legs[k] for k in pair if k in legs})
        if kept:
            u["legs"] = kept
    if same and "latest" not in u and prior.get("latest"):
        u["latest"] = prior["latest"]
    if u.get("latest") == "none":
        del u["latest"]
    # Allow a blank value in the editor to cancel a previously authorised
    # short version without inventing one in the chat interpretation.
    clear = u.pop("clear_shorter", False)
    if (
        same
        and u.get("duration") == prior.get("duration")
        and "shorter" not in u
        and not clear
        and prior.get("shorter")
    ):
        u["shorter"] = prior["shorter"]
    loop = u.pop("walk_loop", None)
    if loop in WALKS:
        u["walk_choices"] = [loop]
        known = {**prior.get("walk_history", {}), **prior.get("walk_minutes", {})} if same else {}
        if u.get("duration"):
            known[loop] = u["duration"]
        else:
            known.pop(loop, None)
        if known:
            u["walk_minutes"] = known
            u["walk_history"] = known.copy()
        u["preference"] = "short" if loop == "short_walk" else "long"
    elif loop is None and same and u.get("duration") == prior.get("duration"):
        for key in ("walk_choices", "walk_minutes", "walk_history"):
            if key in prior:
                u[key] = deepcopy(prior[key])
    if (
        same_scope
        and "swim" in (u["activity"], u.get("alternative"))
        and "pool_hours" not in u
        and prior.get("pool_hours")
    ):
        u["pool_hours"] = prior["pool_hours"].copy()
    if not u.get("pool_hours"):
        u.pop("pool_hours", None)
    return u


def bounds(start, end, outbound, inbound, on_site, hours):
    """Inclusive possible departure interval. The gate covers changing as well."""
    first, last = start, end - outbound - on_site - inbound
    if hours:
        first = max(first, minutes(hours["start"]) - outbound)
        last = min(last, minutes(hours["end"]) - outbound - on_site)
    return first, last


def select_gap(free, facts):
    """Try a compatible pool interval before falling back to the longest gap."""
    hours = facts.get("pool_hours")
    if (
        hours
        and facts.get("activity") == "swim"
        and facts.get("pool") != "closed"
        and "swim" not in facts.get("avoid", ())
        and facts.get("place") != "outside_only"
    ):
        travel = facts.get("travel") if facts.get("travel") is not None else 20
        prep = facts.get("prep") if facts.get("prep") is not None else 30
        out = facts.get("legs", {}).get("outbound", travel // 2)
        for d in (facts.get("duration") or 40, facts.get("shorter")):
            if d is None:
                continue

            def fits(gap):
                first, last = bounds(*gap, out, travel - out, d + prep, hours)
                return first <= last

            possible = list(filter(fits, free))
            if possible:
                free = possible
                break
    return max(free, key=lambda p: p[1] - p[0])


def build(kind, title, costs, travel, prep, duration, begin, available, hours):
    """Return a continuous visit and both latest feasible endpoints."""
    legs = costs.get("legs", {})
    outbound = legs.get("outbound", travel // 2)
    before = legs.get("before", prep // 2)
    inbound = travel - outbound
    start, latest = bounds(begin, begin + available, outbound, inbound, prep + duration, hours)
    if start > latest:
        return None
    cursor = start
    timeline = []
    for label, n in (
        ("去程", outbound),
        ("准备", before),
        (title, duration),
        ("收尾", prep - before),
        ("返程", inbound),
    ):
        if n:
            timeline.append(
                dict(label=label, minutes=n, start=clock(cursor), end=clock(cursor + n))
            )
            cursor += n
    return dict(
        travel=travel,
        prep=prep,
        duration=duration,
        spare=begin + available - cursor,
        wait=start - begin,
        return_at=clock(cursor),
        timeline=timeline,
        activity_start=clock(start + outbound + before),
        activity_end=clock(start + outbound + before + duration),
        latest_depart=clock(latest),
        latest_leave=clock(latest + outbound + prep + duration),
        split_travel=bool(travel and "outbound" not in legs),
        split_prep=bool(prep and "before" not in legs),
    )
