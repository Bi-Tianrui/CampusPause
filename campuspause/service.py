"""Session isolation and application commands for the local browser interface."""

from copy import deepcopy
from datetime import timedelta
from threading import RLock
from time import monotonic

from . import itinerary
from .agent import Assistant, FEEDBACK, code, workspace
from .clock import local_now, minutes
from .guard import interrupt, redact
from .planning import ACTIVITIES
from .runtime import day_value, validate_diary
from .schedule import validate as validate_agenda
from .storage import Records
from .weather import CITIES


EXAMPLES = {
    "agenda": (
        "low",
        "off",
        "clear",
        "17 点下课，先写 30 分钟报告。17:40 到 18:00 组会，散会后想走走，下雨就看书。18:40 前回来，留 10 分钟。",
    ),
    "pool": (
        "low",
        "light",
        "clear",
        "17:00 下课，18:40 前要回来。想去游泳，泳池确认开放，往返 20 分钟，换洗 30 分钟，至少游 40 分钟。来不及就散步。",
    ),
    "walk": ("low", "full", "clear", "下午五点到六点有空，想去校园走一圈，帮我选条路线。"),
    "reading": ("low", "full", "clear", "17:00 到 18:00 想在图书馆阅读，预留 10 分钟。"),
    "rain": ("steady", "light", "rain", "16:00 到 17:00，想去操场走走，不想淋雨。"),
    "study": (
        "steady",
        "light",
        "clear",
        "15:10 到 16:00，有点心烦，想一个人在图书馆自习，预留十分钟。",
    ),
    "empty": ("empty", "light", "clear", "17:00 到 18:00，没有历史日记，想和朋友出去走走。"),
    "partial": ("partial", "full", "clear", "下午四点到五点，想去校园散步。"),
}
OPTIONS = {
    "mode": ("off", "light", "full"),
    "source": ("clear", "rain", "live", "off"),
    "city": tuple(CITIES),
}
CHOICES = {
    "activity": ACTIVITIES,
    "company": ("any", "solo", "together"),
    "place": ("any", "inside", "outside", "outside_only"),
    "preference": ("auto", "short", "long"),
    "pool": ("unknown", "open", "closed"),
    "feeling": ("unknown", "good", "tired"),
    "when": ("today", "tomorrow"),
    "city": tuple(CITIES),
    "alternative": tuple(k for k in ACTIVITIES if k not in ("auto", "custom")),
}
NUMERIC = ("travel", "duration", "prep", "buffer")


class Conflict(ValueError):
    """Another tab has already committed the previous revision."""


def read_form(args):
    if (
        not isinstance(args, dict)
        or set(args)
        - {*CHOICES, *NUMERIC, *itinerary.FORM_TIMING, "start", "end", "custom_title", "agenda"}
        or not {"start", "end", "activity"} <= set(args)
    ):
        raise ValueError("请核对活动和起止时间")
    if minutes(args["start"]) >= minutes(args["end"]):
        raise ValueError("返回时间要晚于出发时间")
    for key, allowed in CHOICES.items():
        if key in args and args[key] not in allowed:
            raise ValueError("请选择有效选项")
    for k in NUMERIC:
        if k in args and (type(args[k]) is not int or not int(k == "duration") <= args[k] <= 720):
            raise ValueError("请检查活动和往返的分钟数")
    u = deepcopy(args)
    itinerary.check_form(u)
    if "agenda" in u:
        u["agenda"] = validate_agenda(u["agenda"])
    if args["activity"] == "custom":
        title = redact(u.get("custom_title"))
        if not title or len(title) > 24 or interrupt(title) or any(t in title for t in "{}<>"):
            raise ValueError("请用 1 到 24 个字填写活动名")
        u["custom_title"] = title
    else:
        u.pop("custom_title", None)
    return u


def change_settings(ctx, values, available):
    if not isinstance(values, dict) or not values or set(values) - {*OPTIONS, "online"}:
        raise ValueError("无法识别的设置")
    for key, choices in OPTIONS.items():
        if key in values and values[key] not in choices:
            raise ValueError("请核对设置选项")
    if "online" in values:
        if type(values["online"]) is not bool or (values["online"] and not available):
            raise ValueError("本机还没有配置对话服务")
    if ctx["profile"] == "personal" and values.get("source") in ("clear", "rain"):
        raise ValueError("情景天气仅供示例使用")
    if ctx["profile"] != "personal" and values.get("source") == "live":
        raise ValueError("请在个人空间用实际日期查询预报")
    if any(k != "online" and ctx["settings"][k] != v for k, v in values.items()):
        if ctx["current"] and ctx["facts"].get("agenda"):
            ctx["superseded"] = ctx["current"]
        ctx["current"] = None
    if "city" in values:
        if values["city"] != ctx["facts"].get("city", ctx["settings"]["city"]):
            for key in ("wet_now", "pool", "pool_hours", "track_here"):
                ctx["facts"].pop(key, None)
            ctx.pop("observed_at", None)
        ctx["facts"].pop("city", None)
    ctx["settings"].update(values)


class Service:
    def __init__(self, root, *, assistant=None, offline=False):
        self.offline = offline
        self.bot = assistant or Assistant()
        self.records = Records(root)
        self.cache = {}
        self.lock = RLock()

    def example(self, name):
        if not isinstance(name, str) or name not in EXAMPLES:
            raise ValueError("找不到这个示例")
        profile, mode, source, question = EXAMPLES[name]
        ctx = workspace(profile)
        if name == "reading":
            # Deliberately near the display threshold so both outcomes can be inspected.
            ctx["diary"][0].update(q4=3, q5=3)
        ctx.update(example=name, remember=False)
        ctx["settings"].update(mode=mode, source=source)
        self.bot.send(ctx, question)
        return ctx

    def _load(self, owner, space):
        if space not in ("demo", "personal"):
            raise ValueError("请选择有效空间")
        ident = (owner, space)
        t = monotonic()
        for k in [k for k, (at, _) in self.cache.items() if t - at > 8 * 3600]:
            del self.cache[k]
        if ident not in self.cache:
            if len(self.cache) >= 64:
                del self.cache[min(self.cache, key=lambda k: self.cache[k][0])]
            if space == "demo":
                ctx = self.example("pool")
            else:
                ctx = workspace("personal")
                saved = self.records.read(owner)
                ctx["remember"] = bool(saved)
                if saved:
                    ctx.update(
                        diary=saved["diary"],
                        feedback=saved["feedback"],
                        entered=saved.get("entered", {}),
                    )
            ctx["revision"] = code("R")
        else:
            ctx = self.cache[ident][1]
        if space == "personal" and ctx["day"] != str(local_now().date()):
            ctx.pop("superseded", None)
            ctx.update(current=None, day=str(local_now().date()), facts={}, revision=code("R"))
        self.cache[ident] = (t, ctx)
        return ctx

    def _view(self, ctx, space):
        day = day_value(ctx["day"])
        out = deepcopy(ctx)
        out.update(
            space=space,
            yesterday=str(day - timedelta(days=1)),
            tomorrow=str(day + timedelta(days=1)),
            now="10:00" if space == "demo" else local_now().strftime("%H:%M"),
            offline=self.offline,
            remote_available=bool(self.bot.provider) and not self.offline,
            cities=list(CITIES),
        )
        return out

    def read(self, owner, space):
        with self.lock:
            return self._view(self._load(owner, space), space)

    def change(self, owner, body):
        if not isinstance(body, dict) or not isinstance(body.get("op"), str):
            raise ValueError("请求格式不完整")
        space = body.get("space")
        with self.lock:
            old = self._load(owner, space)
            if body.get("revision") != old["revision"]:
                raise Conflict("另一窗口已更改记录，已为你刷新。请核对后再试。")
            ctx = deepcopy(old)
        op = body["op"]
        if op == "chat":
            self.bot.send(ctx, body.get("text"))
        elif op == "apply_preview":
            self.bot.apply_preview(ctx, body.get("trial_id"), confirmed=body.get("confirmed"))
        elif op == "arrange":
            self.bot.arrange(ctx, read_form(body.get("facts")))
        elif op == "feedback":
            reason = body.get("reason")
            if not isinstance(reason, str) or reason not in FEEDBACK:
                raise ValueError("请核对反馈原因")
            self.bot.confirm(
                ctx,
                body.get("plan_id"),
                reason,
                confirmed=body.get("confirmed"),
                choice=body.get("choice", "first"),
            )
        elif op == "new":
            ctx.update(facts={}, turns=[], current=None)
            ctx.pop("superseded", None)
        elif op == "settings":
            if (
                self.offline
                and isinstance(body.get("values"), dict)
                and body["values"].get("source") == "live"
            ):
                raise ValueError("当前以离线模式运行，无法请求天气")
            change_settings(ctx, body.get("values"), bool(self.bot.provider) and not self.offline)
        elif op in ("entry", "delete_entry"):
            row = body.get("row")
            if op == "entry":
                validate_diary([row])
                d = row["day"]
            else:
                d = str(day_value(body.get("day")))
            if d > ctx["day"] or d < "1900-01-01":
                raise ValueError("只能填写今天或更早的日记")
            dates = {r["day"]: r for r in ctx["diary"]}
            if op == "entry":
                dates[d] = row.copy()
                ctx["entered"][d] = ctx["day"]
            elif d in dates:
                del dates[d]
                ctx["entered"].pop(d, None)
            else:
                raise ValueError("没有这一天的记录")
            rows = [dates[k] for k in sorted(dates, reverse=True)]
            validate_diary(rows)
            ctx.update(diary=rows, current=None)
            for past in ctx["turns"]:
                if (past.get("draft") or {}).get("day") == d:
                    past.pop("draft", None)
                    past["reply"] = "这份日记草稿已关闭。可在精力日记页核对当前记录。"
        elif op == "example" and space == "demo":
            ctx = self.example(body.get("name"))
        elif op == "remember" and space == "personal" and type(body.get("enabled")) is bool:
            ctx["remember"] = body["enabled"]
        elif op == "erase" and space == "personal" and body.get("confirmed") is True:
            ctx = workspace("personal")
            ctx["remember"] = False
        else:
            raise ValueError("操作无效或尚未确认")
        history = ctx["turns"]
        ctx["turns"] = history[-60:]
        # Pin the active plan until it is replaced, even in a long thread of
        # read-only questions. The total memory budget remains 60 turns.
        if ctx["current"] and len(history) > 60:
            anchor = next(
                (t for t in history[:-60] if (t.get("plan") or {}).get("id") == ctx["current"]),
                None,
            )
            if anchor:
                ctx["turns"][0] = anchor
        ctx["feedback"] = ctx["feedback"][-100:]
        if ctx["current"] and not any(
            (t["plan"] or {}).get("id") == ctx["current"] for t in ctx["turns"]
        ):
            ctx["current"] = None
        ctx["revision"] = code("R")
        with self.lock:
            if self._load(owner, space)["revision"] != body["revision"]:
                raise Conflict("处理期间记录已更新。请核对后再试。")
            if space == "personal":
                if ctx["remember"] and op in ("entry", "delete_entry", "remember", "feedback"):
                    self.records.save(owner, ctx)
                elif not ctx["remember"] and (old["remember"] or op == "erase"):
                    self.records.remove(owner)
            self.cache[(owner, space)] = (monotonic(), ctx)
            return self._view(ctx, space)
