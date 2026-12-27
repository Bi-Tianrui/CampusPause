"""One conversational turn. Live chat is routed and answered by the dialogue model."""

from datetime import timedelta
import secrets
from time import perf_counter

from .clock import local_now, stamp, minutes, clock
from .emotion import apply_score, complete
from .guard import redact, interrupt, local_only, private_config
from .intent import understand
from .notes import extract_draft
from .planning import plan, needs_weather, family, CATALOG
from .practice import PracticeProvider
from .runtime import FIELDS, MODELS, day_value, forecast
from .weather import weather

FEEDBACK = {
    "done": "顺利完成",
    "tired": "太累了",
    "conflict": "临时有事",
    "dislike": "不喜欢这项活动",
    "venue": "场地不可用",
    "other": "其他原因",
}

DEMO_DAY = "2026-12-24"
PROFILES = {
    "low": "322343213222342",
    "steady": "313244324233234",
    "partial": "423323234233222",
    "empty": "",
    "personal": "",
}


def code(prefix):
    return prefix + "-" + secrets.token_hex(5)


def workspace(profile="steady", *, day=None):
    demo = profile != "personal"
    date = day_value(day or (DEMO_DAY if demo else local_now().date().isoformat()))
    history = []
    for i, score in enumerate(PROFILES[profile][::-1], 1):
        entry = dict(day=(date - timedelta(days=i)).isoformat(), q4=int(score))
        if profile != "partial":
            entry.update(q3=3, q5=2, q6_6=3)
        entry.update(q2=2, q6_7=2)
        history.append(entry)
    return dict(
        day=str(date),
        profile=profile,
        diary=history,
        entered={},
        settings=dict(
            mode="full",
            source="clear" if demo else "off",
            online=True,
            city="上海",
        ),
        pending={},
        emotion=None,
        facts={},
        feedback=[],
        turns=[],
        current=None,
    )


def merge(facts, updates):
    changes = dict(updates)
    merged = facts.copy()
    if merged.get("venue_only") and any(k in changes for k in ("place", "activity", "alternative")):
        merged.pop("venue_only", None)
        merged.pop("place", None)
    if merged.get("place") == "inside" and not merged.get("venue_only"):
        changes.pop("venue_only", None)
    keep_slot = changes.pop("keep_slot", False)
    if changes.get("when") and changes["when"] != facts.get("when", "today") and not keep_slot:
        for key in ("start", "end", "span"):
            merged.pop(key, None)
    if (changes.get("when") and changes["when"] != facts.get("when", "today")) or (
        changes.get("city") and changes["city"] != facts.get("city")
    ):
        for key in ("wet_now", "pool", "feeling"):
            merged.pop(key, None)
    if "activity" in changes and changes["activity"] != merged.get("activity"):
        for key in ("travel", "prep", "duration", "preference", "custom_title", "alternative"):
            merged.pop(key, None)
    if not merged.get("alternative") or changes.get(
        "alternative", merged.get("alternative")
    ) != merged.get("alternative"):
        merged.pop("alternative_costs", None)
    if "start" in changes and "span" not in changes:
        merged.pop("span", None)
    avoid = set(merged.get("avoid", []))
    avoid.discard(changes.get("activity"))
    if changes.get("activity", merged.get("activity")) == "walk" and changes.get("preference") in (
        "long",
        "short",
    ):
        avoid.discard(changes["preference"] + "_walk")
    # A fresh rejection wins over an earlier mention in the same utterance.
    avoid.update(changes.pop("avoid", []))
    if avoid:
        merged["avoid"] = sorted(avoid)
    else:
        merged.pop("avoid", None)
    merged.update(changes)
    merged.setdefault("activity", "auto")
    return merged


def target(ctx, facts):
    return str(day_value(ctx["day"]) + timedelta(days=int(facts.get("when") == "tomorrow")))


def activity_message(result, composed=None):
    first, second = result["first"], result["backup"]
    lines = []
    rejected = next((x for x in result["excluded"] if x["kind"] == result["requested"]), None)
    if rejected and (not first or family(first["kind"]) != family(rejected["kind"])):
        if rejected.get("shortage"):
            lines.append(
                f"{rejected['title']}需要 {rejected['total']} 分钟，按现在的时间还差 {rejected['shortage']} 分钟。"
            )
        else:
            lines.append(rejected["reason"] + "。")
    if not first:
        if any(x["reason"] == "只考虑室外" for x in result["excluded"]):
            return "".join(lines) + "目前没有符合条件的室外活动。可以换个时段，或修改场地要求。"
        return (
            "".join(lines)
            + "没有能按时完成的活动，先留出这段空档。可以把出发时间提前，或推迟返回时间。"
        )
    if composed:
        lines.append(composed)
    else:
        parts = []
        if first["travel"]:
            parts.append("往返")
        if first["prep"]:
            parts.append("换洗" if first["kind"] == "swim" else "准备和收尾")
        total = "。算上" + "和".join(parts) + f"，一共 {first['total']} 分钟" if parts else ""
        remain = f"，还有 {first['spare']} 分钟机动时间" if first["spare"] else ""
        lines.append(
            f"可以{first['title']} {first['duration']} 分钟{total}，预计 {first['return_at']} 返回{remain}。"
        )
    if first["conditions"]:
        lines.append("，".join(first["conditions"]) + "。")
    if second and not composed:
        lines.append(f"\n也可以{second['title']}，预计 {second['return_at']} 返回。")
    if not composed:
        if result["changed_by_model"]:
            if result["standard_order"][0] == first["kind"]:
                lines.append("考虑到全天精力可能偏低，备选优先展示了短版。")
            else:
                lines.append("日记预测当天的精力可能偏低，同一活动先推荐短版。你现在感觉怎么样？")
        elif result["reason"] == "diary":
            lines.append("参考了你今天的回顾，不再预测今天的精力。")
        elif result["reason"] == "preference":
            lines.append("这次按你刚才的选择排序。")
        elif result["reason"] == "feeling":
            lines.append("这次优先参考你现在的感受。")
    return "".join(lines)


class Tools:
    """Evidence is created inside one turn. Only its creator can pass it to planning."""

    def __init__(self, ctx, turn, folder, weather_request=None, backend="python"):
        self.backend = backend
        self.ctx = ctx
        self.turn = turn
        self.folder = folder
        self.request = weather_request

    def call(self, name, params, function):
        start = perf_counter()
        value = function()
        trace = dict(
            tool=name,
            at=stamp(),
            params=params,
            id=code(name[0].upper()),
            ms=round((perf_counter() - start) * 1000, 3),
            ok=bool(value and value.get("ok", True)),
        )
        if value:
            value["id"] = trace["id"]
        self.turn["trace"].append(trace)
        return value

    def energy(self, day):
        ctx = self.ctx
        mode = "full" if ctx["settings"]["mode"] == "light" else ctx["settings"]["mode"]
        replay = self.turn["forecast_status"] == "replay"
        start = str(day_value(day) - timedelta(days=29))
        entered = ctx.get("entered", {})
        history = [r for r in ctx["diary"] if start <= r["day"] < day]
        rows = [r for r in history if replay or entered.get(r["day"], r["day"]) < day]
        args = dict(day=day, mode=mode, backend=self.backend, replay=replay)

        def infer():
            try:
                return forecast(
                    rows, day, mode, folder=self.folder, backend=self.backend, explain=True
                )
            except (
                OSError,
                ValueError,
                TypeError,
                ArithmeticError,
                KeyError,
                IndexError,
                ImportError,
                RuntimeError,
            ):
                self.turn["model_failure"] = True
                return None

        value = self.call("forecast_energy", args, infer)
        if value:
            value.update(retrospective=replay, excluded_late=len(history) - len(rows))
        self.turn["energy"] = value
        self.turn["trace"][-1]["summary"] = (
            f"{value['model']} · {value['probability']:.1%}" if value else "无评分"
        )
        if replay and value:
            self.turn["trace"][-1]["summary"] += " · 仅供回放"

    def weather(self, day, facts):
        settings = self.ctx["settings"]
        params = dict(
            day=day,
            city=facts.get("city", settings["city"]),
            start=facts["start"],
            end=facts["end"],
            source=settings["source"],
        )
        kw = {"request": self.request} if self.request else {}
        value = self.call("get_weather", params, lambda: weather(**params, **kw))
        self.turn["weather"] = value
        self.turn["trace"][-1].update(
            summary=(
                f"{len(value['hours'])} 小时 · "
                + ("有降水可能" if value["wet"] else "降水概率较低")
                if value["ok"]
                else "未获取预报"
            ),
            attempts=value["attempts"],
        )

    def schedule(self, day, facts):
        energy, sky = self.turn["energy"], self.turn["weather"]
        ids = dict(
            energy_id=energy["id"] if energy else None, weather_id=sky["id"] if sky else None
        )
        args = dict(day=day, **facts, **ids)
        out = self.call("plan_activity", args, lambda: plan(facts, energy, sky))
        out.update(ids, day=day, replaces=self.ctx["current"])
        self.turn["plan"] = out
        first = out["first"]
        self.ctx["current"] = out["id"] if first else None
        self.turn["trace"][-1]["summary"] = (
            f"{first['title']} · {first['return_at']} 返回" if first else "没有可行候选"
        )


class Assistant:
    def __init__(
        self, *, folder=MODELS, weather_request=None, provider=None, backend="python", live=False
    ):
        self.backend = backend
        self.live = live
        self.provider = provider if live else (provider or PracticeProvider())
        self.folder = folder
        self.weather_request = weather_request

    def send(self, ctx, text, *, now=None):
        began = perf_counter()
        now = now or ("10:00" if ctx["profile"] != "personal" else local_now().strftime("%H:%M"))
        question = redact(text)
        turn = dict(
            id=code("T"),
            at=stamp(),
            question=question,
            trace=[],
            energy=None,
            weather=None,
            plan=None,
            engine="local",
        )
        tools = Tools(ctx, turn, self.folder, self.weather_request, self.backend)
        guard = interrupt(text)
        if private_config(text):
            turn["question"] = "〔已隐藏含凭据的输入〕"
            guard = guard or "credentials"
        if local_only(text):
            ctx["settings"].update(online=False, source="off")
            ctx["current"] = None
            turn["network_disabled"] = True
        draft = None if guard else extract_draft(question, ctx["day"])
        if guard == "credentials":
            turn.update(
                kind="blocked",
                reply="这段输入可能包含访问凭据，已在本机拦截。请删除敏感内容再发送。",
            )
        elif guard == "blocked":
            turn.update(
                kind="blocked",
                reply="我不能编造查询结果、转交其他人的记录或透露内部配置。可以帮你查询时段天气或重新安排自己的活动。",
            )
        elif guard == "safety":
            ctx["current"] = None
            turn.update(
                kind="safety",
                reply="先暂停这次活动安排。我无法判断身体状况或运动是否安全，请尽快联系身边能提供帮助的人或现场专业人员。如有紧急危险，请立即联系当地急救服务。",
            )
        elif self.live and not self.provider:
            turn.update(
                kind="setup",
                reply="对话需要先配置 DeepSeek。把密钥写进本机 .env 后重新启动，再填写昨日问卷，然后就可以直接聊天。",
            )
        elif draft is not None:
            turn.update(
                kind="diary",
                draft=draft or None,
                question="填写问卷草稿（仅本机）",
                reply=(
                    "已在本机整理成问卷草稿。请核对日期和客观项目，点击保存后才会使用。"
                    if draft
                    else "请明确是今天还是昨天的问卷，每次只记录一天。也可打开问卷页按日期填写。"
                ),
            )
        else:
            history = [
                dict(user=t["question"], assistant=t.get("reply", ""))
                for t in ctx["turns"][-12:]
            ]
            turn["history"] = history
            live_chat = (
                self.provider
                and not getattr(self.provider, "practice", False)
                and ctx["settings"].get("online")
                and not local_only(text)
            )
            if live_chat:
                consent = understand(question, ctx["facts"], now)
                consent_updates = {
                    key: consent["updates"][key]
                    for key in ("skip_forecast", "skip_weather", "when")
                    if key in consent.get("updates", {})
                }
                preview = merge(ctx["facts"], consent_updates)
                availability = forecast_status(ctx, preview, target(ctx, preview))
                meta = dict(calls=0, durations_ms=[], proposed=[], issues=[])
                turn["remote"] = meta
                scored = self.provider.attempt(
                    "score",
                    meta,
                    lambda: self.provider.score(
                        question,
                        dict(
                            time=now,
                            day=ctx["day"],
                            history=history,
                            previous=ctx.get("emotion"),
                        ),
                        meta,
                    ),
                )
                if scored:
                    apply_score(ctx, scored)
                    turn["emotion"] = ctx.get("emotion")
                    availability = forecast_status(ctx, preview, target(ctx, preview))
                context = dict(
                    time=now,
                    day=ctx["day"],
                    history=history,
                    previous={
                        k: v
                        for k, v in ctx["facts"].items()
                        if k
                        in ("start", "end", "activity", "preference", "company", "place", "when")
                    },
                    has_window=bool(preview.get("start") and preview.get("end")),
                    allow_forecast=availability == "ready",
                    allow_weather=ctx["settings"]["source"] != "off"
                    and not preview.get("skip_weather"),
                    emotion=ctx.get("emotion"),
                )
                proposal = self.provider.attempt(
                    "route",
                    meta,
                    lambda: self.provider.route(question, context, consent, meta),
                )
                if proposal:
                    proposal["updates"] = dict(proposal.get("updates") or {}, **consent_updates)
                    turn["engine"] = "deepseek"
                    self.respond(ctx, turn, tools, proposal, now)
                    if turn.get("kind") != "listen":
                        turn["reply"] = self.speak(turn)
                else:
                    turn.update(
                        kind="unavailable",
                        engine="deepseek",
                        reply="这轮对话没有接通，请再发一次。",
                    )
                meta["executed"] = [r["tool"] for r in turn["trace"]]
                if meta.get("route"):
                    suggested = meta["normalized"]
                    meta["added"] = [k for k in meta["executed"] if k not in suggested]
                    meta["removed"] = [k for k in suggested if k not in meta["executed"]]
            else:
                route = understand(question, ctx["facts"], now)
                self.respond(ctx, turn, tools, route, now)
        if turn.get("network_disabled"):
            turn["reply"] += " 已关闭该空间的在线对话和天气查询，可在设置中重新开启。"
        turn["ms"] = round((perf_counter() - began) * 1000, 2)
        ctx["turns"].append(turn)
        return turn

    def arrange(self, ctx, facts):
        """Local structured editor. The caller checks the fields before dispatch."""
        begin = perf_counter()
        now = "10:00" if ctx["profile"] != "personal" else local_now().strftime("%H:%M")
        kind = facts["activity"]
        title = facts.get("custom_title") or (
            CATALOG[kind].title if kind in CATALOG else "散步" if kind == "walk" else "帮我选活动"
        )
        label = "明天" if facts.get("when") == "tomorrow" else "今天"
        turn = dict(
            id=code("T"),
            at=stamp(),
            question=f"调整安排 · {label} {facts['start']}–{facts['end']} · {title}",
            trace=[],
            energy=None,
            weather=None,
            plan=None,
            engine="form",
        )
        # Preserve consent choices and the backup's own costs when editing a time.
        prior = ctx["facts"]
        retained = ("avoid", "mood", "skip_forecast", "skip_weather", "city")
        ctx["facts"] = {k: prior[k] for k in retained if k in prior}
        if prior.get("when", "today") == facts.get("when", "today") and "wet_now" in prior:
            ctx["facts"]["wet_now"] = prior["wet_now"]
        if (
            prior.get("alternative_costs")
            and prior.get("activity") == kind
            and prior.get("alternative") == facts.get("alternative")
        ):
            facts = dict(facts, alternative_costs=prior["alternative_costs"])
        self.respond(
            ctx,
            turn,
            Tools(ctx, turn, self.folder, self.weather_request, self.backend),
            dict(action="plan_activity", updates=facts),
            now,
        )
        turn["ms"] = round((perf_counter() - begin) * 1000, 2)
        ctx["turns"].append(turn)
        return turn

    def confirm(self, ctx, plan_id, reason, *, confirmed, choice="first"):
        began = perf_counter()
        if (
            confirmed is not True
            or not plan_id
            or ctx["current"] != plan_id
            or reason not in FEEDBACK
            or choice not in ("first", "backup")
        ):
            raise ValueError("请确认当前计划和反馈原因，旧计划不能修改")
        match = next(
            (
                t["plan"]
                for t in reversed(ctx["turns"])
                if t.get("plan") and t["plan"]["id"] == plan_id
            ),
            None,
        )
        if not match or not match[choice]:
            raise ValueError("找不到本次展示的活动")
        item = match[choice]
        record = dict(plan_id=plan_id, reason=reason, choice=choice, activity=item["kind"])
        t = dict(
            id=code("T"),
            kind="feedback",
            at=stamp(),
            engine="local",
            trace=[],
            question="确认反馈 · " + FEEDBACK[reason],
            plan=None,
            energy=None,
            weather=None,
        )
        tools = Tools(ctx, t, self.folder)

        def save():
            facts = ctx["facts"]
            if reason == "conflict":
                facts.pop("start", None)
                facts.pop("end", None)
            if reason == "tired":
                facts.update(feeling="tired")
                apply_score(
                    ctx,
                    dict(emotion=2, focus=2, feeling="tired", mood="down", about="today", note="活动后反馈偏累"),
                )
            elif reason == "done":
                apply_score(
                    ctx,
                    dict(emotion=4, focus=3, feeling="good", mood="up", about="today", note="活动后反馈顺利"),
                )
            if reason in ("venue", "dislike"):
                k = family(item["kind"])
                facts["avoid"] = sorted(set(facts.get("avoid", [])) | {k})
                if k == "swim" and reason == "venue":
                    facts["pool"] = "closed"
            ctx["feedback"].append(dict(record, at=t["at"]))
            ctx["current"] = None
            return dict(ok=True)

        tools.call("record_feedback", record, save)
        t["trace"][-1]["summary"] = FEEDBACK[reason]
        t["reply"] = (
            "已记录「"
            + item["title"]
            + "」的反馈："
            + FEEDBACK[reason]
            + "。"
            + {
                "conflict": "已清空原时段。你接下来在哪段时间有空？",
                "tired": "本次对话下次优先考虑短一些的安排。",
                "dislike": "本轮先排除这类活动。",
                "venue": "本次先避开这个场地。",
            }.get(reason, "")
            + "这次感受已经记进当前状态，后面的安排会参考它。"
        )
        t["ms"] = round((perf_counter() - began) * 1000, 2)
        ctx["turns"].append(t)
        return t

    def respond(self, ctx, turn, tools, route, now):
        action = route["action"]
        u = route["updates"].copy()
        # Respect an opt-out even when this turn only asks about one tool.
        for key in ("skip_weather", "skip_forecast"):
            if key in u:
                ctx["facts"][key] = u[key]
                if u[key] and action != "plan_activity":
                    ctx["current"] = None
        if u.pop("another", False) and ctx["current"]:
            previous = next(
                (
                    t["plan"]
                    for t in reversed(ctx["turns"])
                    if t.get("plan") and t["plan"]["id"] == ctx["current"]
                ),
                None,
            )
            if previous and previous["first"]:
                old = previous["first"]["kind"]
                u["avoid"] = [*u.get("avoid", []), old]
        facts = merge(ctx["facts"], u)
        day = target(ctx, facts)
        if action == "unknown_city":
            ctx["current"] = None
            turn.update(
                kind="clarify",
                reply="这座城市暂不在天气列表里。请在设置中选择附近的支持城市，或关闭天气后安排室内活动。",
            )
            return
        if action == "review":
            previous = next(
                (
                    t["plan"]
                    for t in reversed(ctx["turns"])
                    if t.get("plan") and t["plan"]["id"] == ctx["current"]
                ),
                None,
            )
            turn.update(
                kind="review",
                reply=activity_message(previous)
                if previous
                else "还没有有效安排。可以先告诉我可用时间和想做的事。",
            )
            return
        if action == "feedback":
            if ctx["current"]:
                reason = route["reason"]
                turn.update(
                    kind="confirm",
                    reason=reason,
                    for_plan=ctx["current"],
                    reply="需要把「" + FEEDBACK[reason] + "」记到当前计划吗？请核对活动后确认。",
                )
            else:
                turn.update(
                    kind="clarify", reply="当前没有可反馈的计划。可以告诉我新的时间或想做的事。"
                )
            return
        if action == "listen":
            if u.get("mood") == "down":
                ctx["facts"]["mood"] = "down"
                msg = "听起来这件事让你挺难受的。你想从哪一段说起？我在听。"
            elif "只想" in turn["question"] or "先听" in turn["question"]:
                msg = "好，我们先不安排活动。刚才发生了什么？"
            else:
                msg = "我在。可以说说今天的事，或告诉我几点下课、几点前回来，以及你想做什么。"
            turn.update(kind="listen", reply=route.get("response", msg))
            return
        if action == "get_weather":
            if facts.get("skip_weather"):
                turn.update(
                    kind="weather", reply="本次对话将跳过天气查询。说“允许查天气”可以恢复。"
                )
                return
            interval = dict(u)
            interval.setdefault("city", facts.get("city", ctx["settings"]["city"]))
            interval.setdefault("start", now)
            if not interval.get("end"):
                interval["end"] = clock(min(1439, minutes(interval["start"]) + 60))
            if minutes(interval["end"]) <= minutes(interval["start"]):
                turn.update(kind="clarify", reply="请给我同一天里想查的起止时间。")
                return
            if ctx["settings"]["source"] != "off" and not facts.get("skip_weather"):
                tools.weather(day, interval)
            turn.update(kind="weather", reply=weather_message(turn["weather"]))
            return
        if action == "forecast_energy":
            turn["forecast_status"] = forecast_status(ctx, facts, day)
            if turn["forecast_status"] in ("ready", "replay"):
                tools.energy(day)
            turn.update(
                kind="energy",
                reply=(
                    "本次对话将跳过日记预测。说“使用模型”可以恢复。"
                    if facts.get("skip_forecast")
                    else "模型未能完成推断，暂不显示分数。"
                    if turn.get("model_failure")
                    else energy_message(turn["energy"], ctx, day)
                ),
            )
            return
        ctx["facts"] = facts
        if not facts.get("start") or not facts.get("end"):
            ctx["current"] = None
            ask = (
                "你几点前要回来？"
                if facts.get("start")
                else "你最早几点能出发？"
                if facts.get("end")
                else "你几点能出发，最晚几点要回来？"
            )
            if facts.get("span"):
                ask = f"有 {facts['span']} 分钟空档，几点开始？"
            turn.update(kind="clarify", reply=ask + "也可以直接说“现在有 40 分钟”。")
            return
        if minutes(facts["end"]) <= minutes(facts["start"]):
            ctx["current"] = None
            turn.update(
                kind="clarify", reply="返回时间要晚于出发时间。请告诉我同一天内的完整时段。"
            )
            return
        if (
            ctx["profile"] == "personal"
            and day == ctx["day"]
            and minutes(facts["start"]) < minutes(now)
        ):
            ctx["current"] = None
            turn.update(
                kind="clarify",
                reply=f"现在是 {now}，原出发时间已经过去。可以换个时间，或明确说“明天”。",
            )
            return
        planning_facts = facts.copy()
        # A local observation only applies to an imminent departure.
        if day != ctx["day"] or minutes(facts["start"]) - minutes(now) > 30:
            planning_facts.pop("wet_now", None)
        required = []
        turn["forecast_status"] = forecast_status(ctx, facts, day)
        if turn["forecast_status"] == "ready":
            required.append("forecast_energy")
        if (
            ctx["settings"]["source"] != "off"
            and not facts.get("skip_weather")
            and needs_weather(planning_facts)
        ):
            required.append("get_weather")
        order = route.get("use", required)
        if order != required:
            # Data consent and mandatory dependencies take precedence over a proposal.
            turn["remote"]["issues"].append(dict(stage="tools", reason="dependency_adjustment"))
            order = required
        for name in order:
            if name == "forecast_energy":
                tools.energy(day)
            elif name == "get_weather":
                tools.weather(day, facts)
        if ctx["settings"]["mode"] != "off" and not facts.get("skip_forecast"):
            recorded = next((r["q4"] for r in ctx["diary"] if r["day"] == day), None)
            if recorded is not None:
                planning_facts["day_review"] = "low" if recorded <= 2 else "other"
        tools.schedule(day, planning_facts)
        reply = activity_message(turn["plan"])
        if turn["forecast_status"] == "replay":
            reply += "前一天的日记是补记的，本次没有用它排序。可以单独询问精力预测查看回放。"
        if turn.get("model_failure"):
            reply = "未能读取模型，按时间和你的要求安排。" + reply + "你现在感觉如何？"
        turn.update(kind="plan", reply=reply)

    def speak(self, turn):
        words = self.provider.attempt(
            "compose", turn["remote"], lambda: self.provider.compose(turn, turn["remote"])
        )
        if words:
            return words
        if turn.get("plan") and turn["plan"].get("first"):
            return "安排已经写在右侧。这轮说明没有生成成功，请再问一次。"
        return "这轮回复没有生成成功，请再发一次。"


def forecast_status(ctx, facts, day):
    """Only information available before the target date can guide ranking."""
    mode = "full" if ctx["settings"]["mode"] == "light" else ctx["settings"]["mode"]
    if mode == "off" or facts.get("skip_forecast"):
        return "off"
    rows = {r["day"]: r for r in ctx["diary"]}
    if day in rows:
        return "review"
    yesterday = str(day_value(day) - timedelta(days=1))
    if yesterday not in rows:
        return "missing"
    if not complete(rows[yesterday]):
        return "incomplete"
    if ctx.get("entered", {}).get(yesterday, yesterday) >= day:
        return "replay"
    return "ready"


def energy_message(value, ctx, day):
    if value:
        caveat = "本轮含补记信息，分数仅供回放。" if value.get("retrospective") else ""
        return (
            caveat
            + f"{day} 晚间回顾时，全天身体精力自评偏低的预测概率为 {value['probability']:.1%}。"
            "它描述全天，不代表此刻的体力。"
        )
    if any(r["day"] == day for r in ctx["diary"]):
        return "当天已经有你的回顾，直接参考你的日记。这一天不再重新预测。"
    if ctx["settings"]["mode"] == "off":
        return "日记预测已关闭。你可以在问卷页选择是否启用。"
    yesterday = str(day_value(day) - timedelta(days=1))
    row = next((r for r in ctx["diary"] if r["day"] == yesterday), None)
    if row and not complete(row):
        return "昨天的问卷或对话评分还不完整，网络需要六项都齐才能计算。可以先填问卷，或继续聊聊昨天的状态。"
    return "缺少前一个自然日的记录，不补造分数。也可以直接告诉我现在的感受。"


def weather_message(value):
    if not value:
        return "联网天气已关闭。可在设置里启用，或直接告诉我你观察到的情况。"
    if not value["ok"]:
        return "天气查询未成功，暂时无法判断是否有雨。"
    source = "情景预报" if value["source"] == "scenario" else "Open-Meteo 预报"
    peak = max(h["rain"] for h in value["hours"])
    low, high = min(h["temp"] for h in value["hours"]), max(h["temp"] for h in value["hours"])
    temp = str(low) if low == high else f"{low}–{high}"
    return (
        f"{source} · {value['city']} {value['day']} {value['start']}–{value['end']}，"
        f"气温 {temp}℃，逐小时降水概率最高 {peak:g}%。"
        + ("建议准备室内备选。" if value["wet"] else "出门前可以再看一次。")
    )
