"""Extract local agenda constraints before interpreting time, duration and venue."""

from copy import deepcopy
import re

from .clock import clock, minutes
from .schedule import EVENTS, TASKS, validate

_HOUR = r"(?:(?:上午|下午|中午|晚上|早上|傍晚|凌晨)?(?<!\d)\d{1,2}(?::\d{1,2}|[点时](?:半|\d{1,2})?分?))"
_RANGE = rf"{_HOUR}(?:到|开到|至|[-~—–]){_HOUR}"
_EVENT = "(?:" + "|".join(EVENTS) + ")"
_PERIOD = re.compile(
    rf"(?P<left>{_EVENT})(?:时间)?(?:是|从|改为|改成|改到|在|:)?(?P<first>{_RANGE})"
    rf"|(?P<second>{_RANGE})(?:有个?|要开|开个?|是|参加|有一场|的)?(?P<right>{_EVENT})"
)
_SPAN = r"(?:半|\d{1,3})(?:个?小时|分钟|分|刻钟)(?:半)?"
_EXPLICIT = r"(?:会前(?:要|得|必须)?|先|必须先?|务必|还要|然后要|需要先?|必做|还有|得先|得|要先)"
_WORK = "(?:" + "|".join(TASKS) + ")"
_TASK = re.compile(
    rf"{_EXPLICIT}(?:花|留出|用|连续|完成|安排|要|把|一个|:)*"
    rf"(?:(?P<verb>写|做|准备|提交|整理)(?P<inside>{_SPAN})(?:的)?(?P<object>报告|代码|论文|作业|实验|汇报|笔记)"
    rf"|(?P<before>{_SPAN})(?:来|用来|的)?(?P<task>{_WORK}|报告|作业|论文|实验|笔记)"
    rf"|(?P<label>{_WORK})(?:,?需要|要|至少|用时|需|用|花|大概|约|共|:)*(?P<after>{_SPAN}))"
)
_MOVE = re.compile(
    rf"(?P<name>{_EVENT})(?:又|再|要|临时|现在)?(?P<verb>延长|延后|推迟|缩短|提前|改|延)"
    rf"(?:了|至|到|成|为)?(?P<time>{_HOUR}|{_SPAN})"
)
_DROP = re.compile(rf"(?:取消(?:了)?(?P<a>{_EVENT})|(?P<b>{_EVENT})(?:临时)?(?:取消了?|不开了))")
_AFTER = re.compile(
    r"散会后|散会再|(?:会议|组会|班会|例会|课|会)(?:结束)?(?:之|以)?后|最后(?:再)?想"
)
_RESTORE = re.compile(
    r"^(?:请)?(?:撤销|取消)(?:上次|本次|上一次|刚刚|刚才|这次)?的?(?:调整|改约|修改|改动)[。!]*$"
)


def task_name(match):
    name = match["label"] or match["task"] or match["verb"] + match["object"]
    return {
        "报告": "写报告",
        "论文": "写论文",
        "作业": "写作业",
        "实验": "做实验",
        "笔记": "整理笔记",
    }.get(name, name)


def undo(text):
    return bool(_RESTORE.fullmatch(text.strip()))


_MEETINGS = ("组会", "班会", "例会", "会议", "开会")
_UNTIMED = re.compile(
    r"(?:还有|中间有|得参加|要参加|要开|还要开|还得开|必须参加|有个|有场|有一[个场次]|有1[个场次]|夹着)"
    r"(?:1|一|次|个|场|线上|线下|临时|小|部门|课题组){0,5}(组会|会议|例会|班会|讲座|答辩)"
    r"(?=[,。!?;]|$)"
)


def _event_text(s, spec, pending, partial, read_clocks):
    """Reuse a generic 'meeting' reference only when there is a single referent."""
    names = [b["name"] for b in spec["blocks"] if b["name"] in _MEETINGS]
    if pending:
        names.append(pending)
        declined = rf"(?:别|不|不用|不要|请勿|不必|不要再)(?:把)?(?:取消{pending}|{pending}取消)"
        if re.search(declined, s) and not re.sub(declined, "", s).strip(",。!?;"):
            return "", {"pending_event": pending}
        s = re.sub(declined, ",", s)
        cancelled = rf"(?:取消{pending}|{pending}取消)了?"
        if len(names) == 1:
            cancelled += r"|(?:不用开会|(?<![组班例约开])会取消了)"
        if re.search(cancelled, s):
            return re.sub(cancelled, ",", s), {"pending_event": None}
        s = re.sub(rf"({_HOUR})(?:开始|开会|开),?({_HOUR})(?:结束|散会|散)", r"\1到\2", s)
        m = re.match(
            rf"(?:(?:时间|是|从|改成|定在|在|:))*({_RANGE})(?:开会|有个?会议)?(?=[,。!?;]|$)", s
        )
        if m:
            s = pending + m[1] + s[m.end() :]
        else:
            single = re.match(rf"(?:{_EVENT})?({_HOUR})(开始|开会|结束|散会)?(?=[,。!?;]|$)", s)
            if single:
                point = read_clocks(single[1])[0][0]
                if partial and single[2] not in ("开始", "开会"):
                    s = pending + partial + "到" + point + s[single.end() :]
                elif single[2] not in ("结束", "散会"):
                    return "", {"pending_begin": point, "pending_event": pending}
                else:
                    return "", {"pending_event": pending}
    s = re.sub(
        rf"({_RANGE})(?:得|要|需要|必须)?(?:在座位上|在原地)?(?:参加|开)个?(?:线上|线下)(会(?:议)?|例会|班会|组会)",
        lambda m: m[1] + ("会议" if m[2] == "会" else m[2]),
        s,
    )
    s = re.sub(r"(?:线上|线下)会议", "会议", s)
    s = re.sub(
        r"((?:还有|有|得开|要开|还得开|还得参加|要参加)(?:1|一|个|次|线上|线下|场){0,4})会(?=[,。!?;]|$)",
        r"\1会议",
        s,
    )
    s = re.sub(
        rf"({_RANGE})(?:得|要|需要|必须)?(?:参加|开|有)(?:一|1)?(?:个|次|场)?(组会|会议|班会|例会|讲座|答辩)",
        r"\1\2",
        s,
    )
    s = re.sub(r"((?:组会|会议|班会|例会|开会|会)(?:又|再)?)(?:顺延|推后)", r"\1推迟", s)
    s = re.sub(rf"({_EVENT})(改成|改为|改到)从(?={_RANGE})", r"\1\2", s)
    s = re.sub(rf"({_RANGE})(?:需要|得|要|必须)?开会(?=[,。!?;]|$)", r"\1会议", s)
    generic = r"(?<![组例班开散约])会(?=(?:又|再|临时)?(?:改成|改到|改为|推迟|延长|提前|缩短|延后|定在|取消))"
    if re.search(generic, s):
        if len(names) != 1:
            raise ValueError("请说明改的是哪一场会议，并给出会议的起止时间。")
        s = re.sub(generic, names[0], s)
    s = re.sub(
        rf"({_EVENT})(?:又|再|临时)?(?:提前到|推迟到|改成|改到|定在)({_HOUR})(?:开|开始|开会)?,({_HOUR})(?:散会?|结束)",
        r"\1改成\2到\3",
        s,
    )
    s = re.sub(rf"({_EVENT})(?:时间)?(?:定在|安排在|定为|确定为|是从)(?={_RANGE})", r"\1在", s)
    s = re.sub(rf"({_EVENT})(?:改到|改成|改为)({_HOUR})(?:结束|散会)", r"\1延长到\2", s)
    unknown = _UNTIMED.search(_PERIOD.sub(",", s))
    if unknown and ("还" in unknown[0] or not any(b["name"] == unknown[1] for b in spec["blocks"])):
        position = (
            "after"
            if _AFTER.search(s)
            else ("before" if re.search("会前|会议前|答辩前|讲座前", s) else None)
        )
        return s, {"pending_event": unknown[1], "pending_position": position}
    return s, {}


def task_text(s, spec):
    """Canonicalize a compulsory block before matching optional activities."""
    s = re.sub(
        rf"(?:得|要|必须)?先(?:把)?(?:今天的|这份|我的)?实验记录(?:补完|写完|补齐|完成)?[,。]?(?:需要|必须|得|要|连续|写|用|花)*({_SPAN})",
        r"先补实验记录\1",
        s,
    )
    s = re.sub(
        rf"(?:还得|必须|要|得先|先)(?:用|花|留出)({_SPAN})(?:把|来)?(?:申请|报名|调查|登记)?表(?:格)?(?:填完|填好|填上|填写完)(?:,?(?:开会|会)前(?:就)?(?:要|得)?(?:交|提交))?",
        r"先填写表格\1",
        s,
    )
    s = re.sub(
        rf"先(?:做完|写完|完成)(?:一份|这份|要交的|必须交的|今天的)*(作业|论文|报告)[,。]?(?:估计|大约|需要|大概|要|得|花|用|写|做)*({_SPAN})",
        r"先写\1\2",
        s,
    )
    task = spec.get("task")
    if task:
        label = task["name"]
        obj = {"填写表格": "(?:表格|申请表|报名表|登记表)", "补实验记录": "实验记录"}.get(
            label, label[1:] if label.startswith(("写", "做", "提交")) else label
        )
        name = rf"(?:{obj}|{label}|必做任务)"
        # "完成一半" is a progress update. It may revise the remaining time,
        # but it cannot silently delete a required task.
        progress = rf"{name}(?:已经|已)?(?:完成|写完|做完|写|做)(?:了)?(?:一半|半个?|大半|一部分|\d+%)[,。]?(?:还需(?:要)?|还要|还剩|还有)({_SPAN})"
        s = re.sub(progress, label + r"改为\1", s)
        completed = rf"{name}(?:比想象中简单[,。])?(?:我)?(?:已(?:经)?|刚刚?|刚才|提前|都|全部|才)*(?:提交|写完|补完|填完|交|完成|做完)(?:了|啦|完毕)?(?=[,。;!?]|$)"

        def stated(m):
            if re.search(
                r"(?:要|必须|先|得|会|需要|等|想|把|直到|如果|还没|没)(?:把|先|等|将)*$",
                m.string[: m.start()],
            ):
                if not re.search(
                    "已经|刚刚|刚才|刚把|提前", m.string[max(0, m.start() - 5) : m.end()]
                ):
                    return m[0]
            return "取消" + label

        s = re.sub(completed, stated, s)
        s = re.sub(
            rf"(?:已经|已|刚刚|刚才|提前)(?:完成|写完|做完|提交){name}了?(?=[,。;!?]|$)",
            "取消" + label,
            s,
        )
    return s


def parse(
    text, prior, read_clocks, duration, pending_event=None, pending_position=None, partial=None
):
    """Return residual request, local-only patches and an optional clarification."""
    spec = deepcopy(prior or {"blocks": [], "task": None, "after": False})

    # A named start plus duration is just another way to specify a fixed range.
    def complete(m):
        start = read_clocks(m[2])[0][0]
        return m[1] + start + "到" + clock(minutes(start) + duration(m[3]))

    text = re.sub(
        rf"({_EVENT})(?:在|从)?({_HOUR})(?:开|开始|开会),?(?:持续|开|要开|时间为|时长)({_SPAN})",
        complete,
        text,
    )
    s, edits = _event_text(text, spec, pending_event, partial, read_clocks)
    s = task_text(s, spec)
    changed = False
    # Retain a completed task as context only. Conflicting requests require clarification.
    if re.search(r"跨天|跨日|次日|第二天|后天|明后天|明晚.*(?:次日|凌晨)|今天.*明天|今晚.*明早", s):
        return s, {}, "这次只能安排同一天。请给出今天或明天的完整起止时间。"
    s = re.sub(
        rf"({_HOUR})(?:有个?|开|参加)?(组会|班会|例会|会议),({_HOUR})(?:散会|结束)",
        lambda m: m[1] + "到" + m[3] + m[2],
        s,
    )
    s = re.sub(
        rf"({_RANGE})(?:我)?(?:有(?:1|一)?(?:节|堂)?课|得上课|要上课|在上课|正在上课)(?!程)",
        r"\1上课",
        s,
    )
    s = re.sub(rf"(?:我)?(?:有课|有(?:1|一)节课)(?:时间是|是|从|在|:)?({_RANGE})", r"上课\1", s)
    # Suppress negated edits before interpreting a duration as a new deadline.
    declined = r"(?:别|不|不要|不用|不需要|请勿|不必)(?:再|给我|把)?"
    if spec["blocks"]:
        s = re.sub(declined + rf"(?:取消{_EVENT}|{_EVENT}取消)", ",", s)
        s = re.sub(
            rf"(?:{_EVENT}{declined}|{declined}{_EVENT})(?:延长|提前|推迟|缩短|延后)(?:到|了)?(?:{_SPAN}|{_HOUR})?",
            ",",
            s,
        )
    periods = list(_PERIOD.finditer(s))
    if periods:
        new = []
        for m in periods:
            dates = read_clocks(s[: m.end()])[-2:]
            if len(dates) != 2 or dates[0][0] >= dates[1][0]:
                return s, {}, "固定事项需要同一天内的开始和结束时间。"
            new.append(dict(name=m["left"] or m["right"], start=dates[0][0], end=dates[1][0]))
        if pending_event and any(item["name"] == pending_event for item in new):
            edits["pending_event"] = None
            if pending_position:
                spec.update(after=pending_position == "after", before=pending_position == "before")
        # Repeated full statements replace the previous list. A user can also add a block.
        if (pending_event and "pending_event" in edits and not edits["pending_event"]) or (
            re.search("新增|加个|加上|还有|另外|再加|多了|以及|还得|还要|除此之外", s)
            and not any("改" in m[0] for m in periods)
        ):
            spec["blocks"].extend(b for b in new if b not in spec["blocks"])
        elif (
            prior
            and len(new) == 1
            and ("改" in periods[0][0] or any(b["name"] == new[0]["name"] for b in spec["blocks"]))
        ):
            same = [i for i, b in enumerate(spec["blocks"]) if b["name"] == new[0]["name"]]
            if len(same) != 1:
                return s, {}, "请在活动条件里选定要改的固定时段。"
            spec["blocks"][same[0]] = new[0]
        else:
            spec["blocks"] = new
        changed = True
        s = _PERIOD.sub(",", s)
    if spec["blocks"]:
        for pattern in (_MOVE, _DROP):
            matches = list(pattern.finditer(s))
            for m in matches:
                key = m["name"] if pattern is _MOVE else m["a"] or m["b"]
                same = [b for b in spec["blocks"] if b["name"] == key]
                if len(same) != 1:
                    return s, {}, "请在活动条件里核对要改的固定事项和时间。"
                block = same[0]
                if pattern is _DROP:
                    spec["blocks"].remove(block)
                else:
                    verb = m["verb"]
                    span = m["time"]
                    i, j = minutes(block["start"]), minutes(block["end"])
                    if re.fullmatch(_SPAN, span):
                        size = duration(span)
                        if verb in ("提前", "延后", "推迟"):
                            delta = -size if verb == "提前" else size
                            i, j = i + delta, j + delta
                        elif verb in ("延长", "延", "缩短"):
                            j += -size if verb == "缩短" else size
                        else:
                            j = i + size
                    else:
                        t = minutes(read_clocks(span)[0][0])
                        if verb in ("延长", "延", "缩短"):
                            j = t
                        else:
                            i, j = t, t + j - i
                    if not 0 <= i < j < 1440:
                        return s, {}, "调整后固定时段无效，请核对同日的开始与结束时间。"
                    block.update(start=clock(i), end=clock(j))
                changed = True
            s = pattern.sub(",", s)
    # Remove an explicitly declined requirement before extracting tasks and activity time.
    for match in reversed(list(_TASK.finditer(s))):
        neg = re.search(r"(?:不要|别|不用|不需要|不想|无需|不)(?:再)?$", s[: match.start()])
        if neg:
            s = s[: neg.start()] + "," + s[match.end() :]
            if spec.get("task") and spec["task"]["name"] == task_name(match):
                spec["task"] = None
                changed = True
    tasks = list(_TASK.finditer(s))
    extra = rf"(?:再|然后|另外|还|接着)(?:要|得|再)?(?:{_WORK}|(?:写|做|准备|整理){_SPAN}(?:的)?(?:作业|报告|论文|实验|代码|汇报|笔记))"
    if len(tasks) > 1 or (tasks and re.search(extra, s[tasks[0].end() :])):
        return s, {}, "目前每次保留一项必做任务。请先选哪一项优先，并告诉我需要几分钟。"
    if tasks:
        m = tasks[0]
        label = task_name(m)
        if label not in TASKS:
            return s, {}, "请在活动条件里核对必做任务。"
        size = duration(m["inside"] or m["before"] or m["after"])
        spec["task"] = dict(
            name=label, duration=size, before=not bool(re.search("任意空档|不限会前", text))
        )
        changed = True
        s = _TASK.sub(",", s)
    elif spec.get("task"):
        label = spec["task"]["name"]
        obj = label[1:] if label.startswith(("写", "做")) else label
        edit = re.search(
            rf"(?:{label}|{obj}|必做任务)(?:时间)?(?:改成|改为|缩短到|只要|需要|得做|要做|得写|要写|还需(?:要)?|还要|只需要|剩下|还剩|改为用)({_SPAN})",
            s,
        )
        drop = re.search(
            rf"(?:取消|先别|不要|不用|不需要|无需|不必)(?:再|先)?(?:{label}|{obj}|必做任务)"
            rf"|(?:{label}|{obj}|必做任务)(?:先)?(?:取消|不用|无需|不必|不需要|不做|不写)(?:写|做|准备)?了?",
            s,
        )
        if edit:
            spec["task"]["duration"] = duration(edit[1])
            s = s[: edit.start()] + "," + s[edit.end() :]
            changed = True
        elif drop:
            spec["task"] = None
            s = s[: drop.start()] + "," + s[drop.end() :]
            changed = True
    missing = re.search(rf"{_EXPLICIT}(?:完成|做|要)*{_WORK}", s)
    if missing and (
        spec.get("blocks")
        or re.search("写报告|写论文|做实验|写代码|必须|必做|还要|然后|再去|再想", s)
    ):
        return (
            s,
            {"missing_task": missing[0]},
            "必做任务需要连续几分钟？可以直接回答时长，或打开活动条件填写。",
        )
    if spec["blocks"]:
        timing = None
        if re.search("任意空档|不要求会[前后]|不限会[前后]|随时都行", s):
            timing = "any"
        elif re.search(r"(?:放不下|排不下|不够|来不及)(?:的话)?(?:就)?(?:排|改|放|挪)?到?会后", s):
            timing = "prefer_before"
        elif re.search(
            r"(?:固定事项|班会|例会|组会|会议|课|会)(?:开始)?(?:之|以)?前(?!.{0,3}(?:写报告|写作业))",
            s,
        ):
            timing = "before"
        elif _AFTER.search(s):
            timing = "after"
        if timing:
            spec.update(after=timing == "after", before=timing == "before")
            if timing == "prefer_before" or spec.get("prefer_before"):
                spec["prefer_before"] = timing == "prefer_before"
            changed = True
    if len(read_clocks(s)) > 2 and (changed or not re.search("查询|天气|温度", s)):
        return s, {}, "这里有多个时段。请标明哪一段是固定事项，以及最早开始和最晚返回时间。"
    if changed:
        edits["agenda"] = validate(spec)
    return s, edits, None
