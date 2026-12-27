"""A deterministic Chinese route for offline use and explicit constraint checks."""

import re
import unicodedata

from .clock import minutes, clock
from .weather import CITIES

_DIGITS = "零一二三四五六七八九"
_NUM = r"[零〇一二两三四五六七八九十百]+"
_TIME = re.compile(
    r"(凌晨|早上|上午|中午|下午|傍晚|晚上|今晚|明早)?(?<!\d)(\d{1,2})(?:[:](\d{1,2})|[点时](半|\d{1,2})?分?)"
)
_SPAN = r"(半|\d{1,3})(个?小时|分钟|分|刻钟)(半)?"
_NO = r"(?:不想|不愿意?|不要|不考虑|拒绝|别|不)"
_OUTDOORS = r"(?:露天|室外|户外|外面|操场|出门|出去)"
_DECLINE_ACTIVITY = re.compile(
    r"(?:不喜欢|排除|取消|" + _NO + r")(?:再)?(?:给我)?(?:推荐|安排)?"
    r"(?:再)?(?:去做|去打|去外面|到外面|去操场|去校园|去)?$"
)
_IF_CLOSED = r"(?:若是?|如果|要是|万一)(?:泳池|游泳馆|泳馆)?(?:不开|没开|关门|闭馆|没票)"
_ACTS = [
    ("swim", r"游泳|游个泳|泳池|游几圈"),
    ("walk", r"散步|散个步|走走|走一[走圈]|走[大小]圈|[大小]圈|遛弯|逛逛|溜达"),
    ("basketball", r"篮球|打球"),
    ("badminton", r"羽毛球"),
    ("run", r"跑步|慢跑|跑几圈|夜跑"),
    ("cycle", r"骑车|骑行|骑单车"),
    ("study", r"自习|学习|复习|写作业|赶作业|背单词|写论文"),
    ("review", r"整理(?:一下)?笔记|复盘笔记"),
    ("pause", r"原地歇会|原地歇一会"),
    ("read", r"读书|看书|读几页|阅读"),
    ("gym", r"健身|撸铁"),
    ("stretch", r"舒展|拉伸"),
    ("music", r"听歌|听音乐"),
    ("rest", r"休息|小憩|歇[一会下]|发呆|冥想|午睡|打盹"),
    ("meal", r"吃[饭午早晚]|就餐|食堂"),
    ("coffee", r"咖啡"),
    ("chat", r"和朋友聊|找朋友|聊聊天|找人聊"),
]


def _number(m):
    s = m[0].replace("两", "二").replace("〇", "零")
    n = 0
    for k, v in [("百", 100), ("十", 10)]:
        if k in s:
            a, s = s.split(k, 1)
            n += (int("".join(str(_DIGITS.index(t)) for t in a if t in _DIGITS) or "1")) * v
    return str(n + int("".join(str(_DIGITS.index(t)) for t in s if t in _DIGITS) or "0"))


def _length(m):
    val, unit, half = m.groups()[-3:]
    return (
        30
        if val == "半"
        else int(val) * (60 if "小时" in unit else 15 if unit == "刻钟" else 1)
        + (30 if half else 0)
    )


def _costs(s):
    u = {}
    for key, words in [
        ("travel", "来回|往返|路上|路程|通勤"),
        ("prep", "换洗|换衣服|换衣|洗澡|准备和收尾|准备|冲洗"),
        ("buffer", "预留|留出|留|缓冲|提前留"),
        (
            "duration",
            "至少游|至少走|至少跑|游泳|游|走路|跑步|活动时长|至少|游够|运动|自习|散步|阅读|读书|休息|打球|打篮球|骑行|锻炼|看书|学习|跑|走",
        ),
    ]:
        m = re.search(
            "(?:"
            + words
            + r")(?:时间|合计|一共|大概|需要|要|约|共|最少|至少|算|为|是|就|想|留|出|上|满|个|改为|改成|:)*"
            + _SPAN,
            s,
        )
        if m:
            u[key] = _length(m)
    m = re.search(r"(?:来回|往返|来去)(?:各|分别|各要)" + _SPAN, s)
    if m:
        u["travel"] = 2 * _length(m)
    m = re.search(r"单程(?:要|约)?" + _SPAN, s)
    if m:
        u["travel"] = 2 * _length(m)
    return u


def _times(s, facts, now):
    u = {}
    when = []
    period = ""
    for m in _TIME.finditer(s):
        period = m[1] or period
        h = int(m[2])
        v = m[3] or m[4] or "0"
        minute = 30 if v == "半" else int(v)
        if h > 23 or minute > 59:
            raise ValueError("时刻无效，请检查小时和分钟")
        if period in ("凌晨", "早上", "上午", "明早"):
            if h == 12 and period == "凌晨":
                h = 0
        elif 1 <= h <= 11 and (
            period in ("中午", "下午", "傍晚", "晚上", "今晚")
            or (not period and h < 8 and not m[3])
        ):
            h += 12
        when.append((clock(60 * h + minute), m))
    if len(when) >= 2:
        u.update(start=when[0][0], end=when[1][0])
        if len(when) > 2:
            u["end"] = (
                min(v for v, _ in when[1:] if v > u["start"])
                if any(v > u["start"] for v, _ in when[1:])
                else u["end"]
            )
    elif when:
        val, m = when[0]
        suffix = s[m.end() : m.end() + 8]
        prefix = s[max(m.start() - 8, 0) : m.start()]
        is_begin = bool(
            re.search("现在是|出发|下课", prefix) or re.match("出发|开始|下课|离开", suffix)
        )
        is_end = re.match(
            r"前|之前|回来|返回|回到|结束|要回|开会|有课|上课|.{0,5}(?:组会|得去开会|要开会)",
            suffix,
        ) or re.search(r"最晚|截止|回来|返回|要到|回去|组会|改到|提前到|延到", prefix)
        u["end" if is_end and not is_begin else "start"] = val
    u.update(_costs(s))
    m = re.search(r"(提前|推迟|延后|推后)(?:了)?" + _SPAN, s)
    if m and facts.get("end") and "end" not in u:
        key = "start" if re.search("出发|下课", s) else "end"
        if facts.get(key):
            u[key] = clock(minutes(facts[key]) + (-1 if m[1] == "提前" else 1) * _length(m))
    m = re.search(_SPAN + "(?:之)?后(?:再)?(?:开始|出门|出发)", s)
    if m and "start" not in u:
        u["start"] = clock(minutes(now) + _length(m))
    if "start" in u and "end" not in u and facts.get("span"):
        u["end"] = clock(minutes(u["start"]) + facts["span"])
    if "end" not in u:
        m = re.search(
            r"(?:只剩|还剩|能用|有空|有|空档|一共|可用|空出|给我|接下来|未来|还有|只有|剩下)(?:大概|约|个)?"
            + _SPAN,
            s,
        )
        if not m and not any(k in u for k in ["travel", "prep", "buffer", "duration"]) and not when:
            m = re.match(_SPAN, s)
        if m:
            if (
                not when
                and re.search("上午|下午|傍晚|今晚|晚上|中午|明天|明早|下课后", s)
                and not re.search("现在|接下来|未来|此刻", s)
            ):
                u.update(start=None, end=None, span=_length(m))
                return u
            start = (
                u.get("start")
                or (now if re.search("现在|接下来|未来|此刻", s) else facts.get("start"))
                or now
            )
            u.update(start=start, end=clock(minutes(start) + _length(m)))
    return u


def understand(text, facts, now):
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    s = re.sub(r"(?<=[松短长晚早近远多慢少轻快好静差累低小大高细缓])一点(?:点)?", "些", s)
    s = s.replace("有一点", "有些").replace("一点点", "少许")
    s = s.replace("点一刻", "点15分").replace("点三刻", "点45分")
    s = re.sub(_NUM + r"(?=点|时|分钟|分|个?小时|刻钟|前|到|$)", _number, s)
    # Only normalize minute digits after an actual hour, e.g. 十点十五.
    s = re.sub(r"(?<=\d[点时])" + _NUM, _number, s)
    u = _times(s, facts, now)
    matches = []
    rejected = []
    for key, regex in _ACTS:
        for m in re.finditer(regex, s):
            prefix = s[max(0, m.start() - 12) : m.start()]
            if _DECLINE_ACTIVITY.search(prefix):
                if key == "walk" and m[0].endswith(("大圈", "小圈")):
                    rejected.append("long_walk" if "大圈" in m[0] else "short_walk")
                else:
                    rejected.append(key)
            elif not (
                key == "swim"
                and m[0] == "泳池"
                and re.match("(?:没开|关门|不开|开放|已开|确认|开着|正常|暂停|闭馆)", s[m.end() :])
            ):
                if re.search(r"(?:还是|改成|改为|换成|现在想|重新想)(?:去|想|要)*$", prefix):
                    restored = {key}
                    if key == "walk" and m[0].endswith(("大圈", "小圈")):
                        restored.add("long_walk" if "大圈" in m[0] else "short_walk")
                    rejected = [item for item in rejected if item not in restored]
                matches.append((m.start(), key))
    if matches:
        fallback = re.search(
            r"(?:不行|不成|不方便|不够|来不及|否则|备选|或者|实在没空|"
            + _IF_CLOSED
            + r")(?:的话)?[，,]?(?:我|就|则|再|可以|改成|改|是|想|去|自己|换成)*",
            s,
        )
        primary = [m for m in matches if not fallback or m[0] < fallback.start()]
        alternative = [m for m in matches if fallback and m[0] >= fallback.start()]
        if primary:
            changes = list(re.finditer("改成|改为|换成|现在想|还是去|重新想|改去", s))
            later = [m for m in primary if changes and m[0] >= changes[-1].end()]
            u["activity"] = min(later or primary)[1]
        elif not facts.get("activity") and not alternative:
            u["activity"] = min(matches)[1]
        if alternative:
            u["alternative"] = min(alternative)[1]
            # A return trip or duration after “不行就…” belongs to the backup.
            # The deadline and reserved minutes still apply to both.
            primary_costs = _costs(s[: fallback.start()])
            alt_costs = _costs(s[fallback.end() :])
            for field in ("travel", "prep", "duration"):
                if field in alt_costs and field not in primary_costs:
                    u.pop(field, None)
            alt_costs.pop("buffer", None)
            if alt_costs:
                u["alternative_costs"] = alt_costs
    if rejected:
        u["avoid"] = list(dict.fromkeys(rejected))
    if re.search(_NO + r"(?:再)?(?:给我)?(?:推荐|安排)?(?:运动|锻炼)|不想动", s):
        u["avoid"] = list(
            dict.fromkeys(
                u.get("avoid", [])
                + ["walk", "swim", "run", "stretch", "badminton", "basketball", "cycle", "gym"]
            )
        )
    if re.search("一起|结伴|和朋友|和同学|跟朋友|跟同学|约人|搭子|找人陪|有人陪", s):
        u["company"] = "together"
    if re.search("独自|自己去|自己走|一个人|不想见人|独处|不想社交|不想和|不想跟", s) or re.search(
        _NO + r"(?:再|和别人|找个?|约)?(?:搭子|结伴|一起|人陪)", s
    ):
        u["company"] = "solo"
    if re.search(r"(?:不想|不愿|不要)(?:再)?(?:一个人|独处|独自|落单)", s):
        u["company"] = "together"
    location = re.sub(r"(?:返回|赶回|回到|回|到)宿舍", "", s)
    revised = re.split(r"改主意了?|改成|改为|换成", location)
    if len(revised) > 1 and re.search(_OUTDOORS + "|室内|宿舍|图书馆", revised[-1]):
        location = revised[-1]
    if re.search(_NO + r"(?:再|到|去|在|往|安排|推荐|考虑){0,4}" + _OUTDOORS, location):
        u["place"] = "inside"
    elif re.search(_NO + r"(?:再|去|在|待在|到|安排|推荐){0,4}室内", location) or re.search(
        r"(?:只|仅)(?:考虑|想|愿意|在|待在|去)*" + _OUTDOORS, location
    ):
        u["place"] = "outside_only"
    elif re.search(
        r"(?:只|仅|就待|留在)(?:考虑|想|愿意|在|待在|留在)*(?:室内|宿舍|图书馆)", location
    ):
        u["place"] = "inside"
    elif re.search("室内|宿舍|图书馆", location) and not u.get("alternative"):
        u["place"] = "inside"
        if re.search("图书馆|宿舍", location) and u.get("activity"):
            u["venue_only"] = True
    elif re.search(r"(?:去|在|到|想|要|改成|改为|可以)" + _OUTDOORS, location):
        # A weather observation (e.g. 外面天晴了) does not revoke a refusal.
        u["place"] = "outside_only" if facts.get("place") == "outside_only" else "outside"
    if re.search("不.*?淋雨|避雨|怕下雨", s):
        u["avoid_rain"] = True
    if re.search("正在下雨|外面下雨|下雨了|开始(下|飘)雨", s):
        u["wet_now"] = True
    if re.search("雨停|天晴了|没下雨|没有下雨|现在无雨|目前无雨|确认无雨|现在是晴天", s):
        u["wet_now"] = False
    present = ",".join(
        part
        for part in re.split(r"[,。!?;]", s)
        if not re.search(
            r"昨天|昨晚|前天|上周|如果|假如|要是|会不会|可能会|(?:室友|他|她|朋友|同学)(?:最近|现在|今天|很|说|感觉|有点|挺)",
            part,
        )
    )
    if re.search(
        "累|疲惫|乏力|没力气|犯困|没精神|精力不够|精疲力竭|筋疲力尽|没劲|提不起劲", present
    ):
        u["feeling"] = "tired"
    if re.search(
        "不累|不太累|精神(很|挺|还|蛮|特别)?好|精神不错|精力充沛|不困|有精神|精神饱满", present
    ):
        u["feeling"] = "good"
    if re.search("心情不太?好|难过|烦|低落|吵架|吵了一架|别扭|委屈|焦虑|压力大", present):
        u["mood"] = "down"
    elif re.search("开心|心情好|高兴", present):
        u["mood"] = "up"
    if "long_walk" in rejected or "short_walk" in rejected:
        u["preference"] = "auto"
        if "activity" not in u:
            u["activity"] = "walk"
    if "long_walk" not in rejected and re.search(
        "大圈|长版|长一点|长些|远些|正常长度|按平时|常规版|多走一会", s
    ):
        u["preference"] = "long"
    if "short_walk" not in rejected and re.search("小圈|短版|短一点|短一些|短些|短的|少走一会", s):
        u["preference"] = "short"
    if re.search("都可以|都行|随便|没有偏好|你来选|帮我选", s):
        u["preference"] = "auto"
    if re.search("泳池|游泳馆|泳馆", s):
        if re.search(_IF_CLOSED, s) or re.search(
            r"(?:泳池|泳馆)[^,。!?]{0,12}(?:吗|是否|有没有|开不开|不确定|可能|好像|听说|[?])|如果泳池",
            s,
        ):
            u["pool"] = "unknown"
        elif re.search("没开|关门|不开|暂停开放|没票|闭馆|已关", s):
            u["pool"] = "closed"
        elif re.search("确认开放|泳池开放|已开|开着|正常开放|确定开|确认.*开门", s):
            u["pool"] = "open"
    if re.search("换一个|换个活动|改个建议|别的选择|换一项|换个建议", s):
        u["another"] = True
    for city in CITIES:
        if city in s:
            u["city"] = city
            break
    if "city" not in u and (
        re.search(
            r"(?:我(?:现在)?在|城市是|地点是|位置是|^)[\u4e00-\u9fff]{2,7}市(?=[,。!？?]|$|\d|的|下午|晚上|明天|今天|天气)",
            s,
        )
        or re.search(
            r"^(?:查询|看看|查一下|查)?[\u4e00-\u9fff]{2,5}市(?:未来|明天|今天|的)?天气", s
        )
    ):
        u["unsupported_city"] = True
    if "明天" in s or "明早" in s or "明晚" in s:
        u["when"] = "tomorrow"
    elif "今天" in s:
        u["when"] = "today"
    if re.search("同一时段|时间不变|还是这个时间|一样的时段|同样时间|同一时间", s):
        u["keep_slot"] = True
    if re.search(
        _NO
        + r"(?:再|要|去|来|读取|使用|用|看|参考|根据|调用|我的)*(?:精力日记|日记|历史|预测|模型)",
        s,
    ):
        u["skip_forecast"] = True
    elif re.search("重新预测|参考预测|使用模型|用(我的)?历史|开启预测", s):
        u["skip_forecast"] = False
    if re.search(_NO + r"(?:再|去|查|看|联网查|查询|参考)*(?:天气|预报)", s):
        u["skip_weather"] = True
    elif re.search("重新查天气|允许查天气|可以查天气", s):
        u["skip_weather"] = False
    if u.get("unsupported_city"):
        return dict(action="unknown_city", updates=u)
    if (
        re.search(
            "备选(是|有|方案|呢)|计划详情|刚才(怎么|为什么)|为什么(会|要|这样|这么)?(推荐|安排|选|排)|解释一下(这|刚才|推荐)|上一个(建议|计划)",
            s,
        )
        and not u
    ):
        return dict(action="review", updates={})
    if re.search(
        "只想(倾诉|聊聊|说说)|先听我|先别安排|不用建议|听我说|不想安排|先不安排|不用安排|别安排了",
        s,
    ):
        return dict(action="listen", updates={k: v for k, v in u.items() if k == "mood"})
    if re.search(
        "没(能去|去|完成|做完|来得及|执行|有去|赶上)|做完了|已完成|完成了|反馈|这次不喜欢|最终没|实际没",
        s,
    ):
        if re.search("临时|加课|开会|组会|冲突|有事|来不及", s):
            reason = "conflict"
        elif re.search("关门|场地|没开|闭馆", s):
            reason = "venue"
        elif "不喜欢" in s:
            reason = "dislike"
        elif u.get("feeling") == "tired":
            reason = "tired"
        elif re.search("做完了|已完成|完成了", s):
            reason = "done"
        else:
            reason = "other"
        return dict(action="feedback", updates={}, reason=reason)
    wants_plan = bool(
        matches
        or rejected
        or re.search(
            r"(?<![不别用])安排|规划|计划|活动|推荐|做什么|改约|调整|重排|改为|换一个|放松|怎么办|建议|干什么|干点|做点",
            s,
        )
    )
    if not wants_plan and re.search("天气|温度|几度|多少度|降水|降雨|会下雨|预报|下不下雨", s):
        return dict(action="get_weather", updates=u)
    if not wants_plan and re.search(
        "预测|精力怎么样|精力如何|精力状态|看.*精力|概率|评分|低精力|会不会累", s
    ):
        return dict(action="forecast_energy", updates=u)
    if (
        not wants_plan
        and not (facts.get("activity") and u)
        and not any(k in u for k in ("start", "end", "place", "company"))
    ):
        return dict(action="listen", updates=u)
    return dict(action="plan_activity", updates=u)
