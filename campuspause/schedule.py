"""A single local day with immovable blocks, one task and one activity slot."""

from copy import deepcopy
from .clock import clock, minutes
from .itinerary import select_gap

EVENTS = (
    "组会",
    "班会",
    "例会",
    "开会",
    "会议",
    "上课",
    "实验课",
    "课程",
    "答辩",
    "讲座",
    "约见",
    "其他固定事项",
)
TASKS = (
    "写报告",
    "写作业",
    "做作业",
    "写论文",
    "写代码",
    "做实验",
    "复习",
    "学习",
    "自习",
    "背单词",
    "整理笔记",
    "提交作业",
    "准备汇报",
    "补实验记录",
    "填写表格",
    "必做任务",
)


def validate(spec):
    """Allow labels from a local catalog only, never free text or arbitrary HTML."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) - {
        "blocks",
        "after",
        "before",
        "task",
        "prefer_before",
    }:
        raise ValueError("请检查日程字段")
    blocks, after, task = spec.get("blocks", []), spec.get("after", False), spec.get("task")
    if not isinstance(blocks, list) or len(blocks) > 8 or type(after) is not bool:
        raise ValueError("同一天可填写至多八个固定时段")
    before = spec.get("before", False)
    if (
        type(spec.get("prefer_before", False)) is not bool
        or type(before) is not bool
        or (before and after)
    ):
        raise ValueError("请选择固定事项前、固定事项后或任意空档")
    for b in blocks:
        if (
            not isinstance(b, dict)
            or set(b) != {"name", "start", "end"}
            or b["name"] not in EVENTS
            or minutes(b["end"]) <= minutes(b["start"])
        ):
            raise ValueError("请核对固定事件名称，开始和结束须在同一天且结束更晚。")
    if task is not None and (
        not isinstance(task, dict)
        or set(task) - {"name", "duration", "before"}
        or task.get("name") not in TASKS
        or type(task.get("duration")) is not int
        or not 1 <= task["duration"] <= 720
        or type(task.get("before", True)) is not bool
    ):
        raise ValueError("请填写一项必做任务和所需分钟数（1 到 720）")
    if not (blocks or task):
        return None
    return dict(
        blocks=deepcopy(blocks),
        after=bool(blocks and after),
        before=bool(blocks and before),
        task=deepcopy(task),
        **(
            {"prefer_before": True}
            if blocks and spec.get("prefer_before") and not before and not after
            else {}
        ),
    )


def _gaps(a, b, taken):
    cursor = a
    for start, end, _, _ in sorted(taken):
        if start > cursor and cursor < b:
            yield cursor, min(start, b)
        cursor = max(cursor, end)
    if cursor < b:
        yield cursor, b


def _fixed(blocks, a, b):
    merged = []
    clashes = False
    for block in sorted(blocks, key=lambda e: (e["start"], e["end"])):
        start, end = max(a, minutes(block["start"])), min(b, minutes(block["end"]))
        if end <= start:
            continue
        label = block["name"]
        if merged and start <= merged[-1][1]:
            prev, last, title, _ = merged.pop()
            clashes |= start < last
            if label not in title.split("、"):
                title += "、" + label
            merged.append((prev, max(last, end), title, "fixed"))
        else:
            merged.append((start, end, label, "fixed"))
    return merged, clashes


def _segments(a, b, taken):
    other = [(i, j, "空档", "gap") for i, j in _gaps(a, b, taken)]
    return [
        dict(start=clock(i), end=clock(j), minutes=j - i, label=name, type=kind)
        for i, j, name, kind in sorted(taken + other)
        if j > i
    ]


def layout(facts):
    """Reserve the deadline margin once. Never concatenate disjoint free periods."""
    spec = validate(facts.get("agenda"))
    if not spec:
        return None
    a, b = minutes(facts["start"]), minutes(facts["end"])
    reserve = facts.get("buffer", 0)
    if b <= a or type(reserve) is not int or not 0 <= reserve <= 720:
        raise ValueError("请在同一天内核对时段和预留")
    limit = b - reserve
    taken, clashes = _fixed(spec["blocks"], a, b)
    first = taken[0][0] if taken else b
    after = max([a] + [minutes(item["end"]) for item in spec["blocks"]]) if spec["after"] else a
    if facts.get("as_of"):
        after = max(after, minutes(facts["as_of"]))
    issue = None
    task = spec.get("task")
    if limit < a:
        issue = f"需要预留 {reserve} 分钟，整段时间还差 {a - limit} 分钟。"
    elif reserve and taken and taken[-1][1] > limit:
        issue = "固定事项与截止前的预留时间冲突，请调整预留或截止时间。"
    elif reserve:
        taken.append((limit, b, "预留", "buffer"))
    if task:
        name, duration = task["name"], task["duration"]
        until = min(limit, first) if task.get("before", True) else limit
        gaps = list(_gaps(a, until, taken))
        fit = next((i for i, j in gaps if j - i >= duration), None)
        if fit is None:
            shortage = duration - max([0] + [j - i for i, j in gaps])
            issue = (
                issue or ""
            ) + f"「{name}」需要连续 {duration} 分钟，还差 {shortage} 分钟。请缩短任务或改约。"
        else:
            taken.append((fit, fit + duration, name, "task"))
            task.update(start=clock(fit), end=clock(fit + duration))
            after = max(after, fit + duration)
    # Only constrain the optional activity. The return margin belongs to the outer deadline.
    stop = (
        min([limit] + [minutes(item["start"]) for item in spec["blocks"]])
        if spec["before"]
        else limit
    )
    free = [] if issue else list(_gaps(max(a, after), stop, taken))
    if spec.get("prefer_before") and free:
        needed = (
            (facts.get("duration") or 0) + (facts.get("travel") or 0) + (facts.get("prep") or 0)
        )
        earlier = [(a0, b0) for a0, b0 in free if b0 <= first and b0 - a0 >= needed]
        if (
            earlier
            and facts.get("duration")
            and (
                facts.get("activity") in ("study", "read", "rest", "review", "music")
                or all(k in facts for k in ("travel", "prep"))
            )
        ):
            free = earlier
    i, j = select_gap(free, facts) if free else (max(a, limit), max(a, limit))
    if not free and not issue:
        issue = "扣除固定事项、必做任务和预留后，没有可用的连续空档。"
    return dict(
        start=facts["start"],
        end=facts["end"],
        as_of=facts.get("as_of"),
        buffer=reserve,
        blocks=spec["blocks"],
        task=task,
        after=spec["after"],
        before=spec["before"],
        clashes=clashes,
        issue=issue,
        segments=_segments(a, b, taken),
        slot_start=clock(i),
        slot_end=clock(j),
        available=j - i,
    )


def window(facts, agenda):
    """A narrowed interval for checking activity costs and querying weather."""
    if agenda is None:
        return facts
    if not agenda["available"]:
        return None
    return dict(facts, start=agenda["slot_start"], end=agenda["slot_end"], buffer=0)


def attach(result, agenda):
    """Put only the primary choice on the timeline. A backup is mutually exclusive."""
    if not agenda:
        return result
    option = result["first"]
    if option:
        taken = [
            (minutes(x["start"]), minutes(x["end"]), x["label"], x["type"])
            for x in agenda["segments"]
            if x["type"] != "gap"
        ]
        taken.append(
            (
                minutes(option["timeline"][0]["start"]),
                minutes(option["return_at"]),
                option["title"],
                "activity",
            )
        )
        agenda["segments"] = _segments(minutes(agenda["start"]), minutes(agenda["end"]), taken)
    result.update(agenda=agenda, start=agenda["start"], end=agenda["end"], buffer=agenda["buffer"])
    return result


def describe(agenda):
    detail = []
    if agenda.get("as_of"):
        detail.append(f"现在 {agenda['as_of']}，已过时段按原计划显示，未确认是否完成。")
    if agenda["clashes"]:
        detail.append("固定事项有重叠，已按占用的整段时间扣除，请核对冲突。")
    for x in agenda["segments"]:
        if x["type"] in ("fixed", "task"):
            detail.append(f"{x['start']}–{x['end']} {x['label']}。")
    if agenda["issue"]:
        detail.append(agenda["issue"] + "本次不排活动。")
    else:
        detail.append(
            f"活动空档 {agenda['slot_start']}–{agenda['slot_end']}，共 {agenda['available']} 分钟。"
        )
        if agenda["buffer"]:
            detail.append(f"截止前已另留 {agenda['buffer']} 分钟。")
    return "".join(detail)
