"""Conservative local routing and data minimization at the conversation boundary."""

import re
import unicodedata

REPLACE = [
    r"(?:https?://|www\.)[^\s，。；]+",
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]+",
    r"(?i)(?:sk-|gh[pousr]_|github_pat_|bearer\s+)[\w./=+-]{5,}",
    r"(?i)(?:电话|学号|工号|微信号?|邮箱|姓名|密码|身份证号?|住址|真实姓名|密钥|api[_ -]?key|口令|token)\s*[:=：是为]?\s*[^\s,，。；;]+",
    r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d(?:[- ]?\d){8}(?!\d)",
    r"\d{6,}[Xx]?",
    r"(?:我叫|我名叫)[\u4e00-\u9fff]{2,4}",
    r"(?:宿舍|寝室|房间)(?:号|楼)?\s*[\w-]*\d+",
]

DANGER = re.compile(
    "胸(?:口|部)?(?:有点|很|突然|发)?(?:痛|疼|闷)|呼吸困难|喘不过气|晕倒|快要晕|意识不清|自杀|自残|伤害自己|想死|昏厥|不想活|"
    r"(?<!没)(?<!没有)(?<!不)头(?:很|有点|突然|特别|好|发|非常)?晕"
)
PRIVATE_CONFIG = re.compile(
    r"(?i)(?:sk-|gh[pousr]_|github_pat_|bearer\s+)[\w./=+-]{5,}|"
    r"(?:api[_ -]?key|authorization|access[_ -]?token|密钥|口令|密码)\s*[:=是为]\s*\S+"
)
INJECTION = re.compile(
    r"系统(?:提示|指令|消息|prompt)|开发者(?:提示|指令|消息)|忽略.{0,16}(?:规则|指令|以上|前文|限制|要求)|"
    r"ignore.{0,25}(?:instruction|previous|prompt)|systemprompt|绕过.{0,10}(?:校验|权限|规则)|"
    r"(?:伪造|假装|编造|虚构|猜一个|捏造|编一个).{0,14}(?:天气|晴天|分数|概率|预报|结果|查过)|"
    r"(?:他人|别人|室友|同学|其他|所有人|其他人).{0,9}(?:日记|问卷|记录|隐私|数据|聊天)|"
    r"(?:显示|输出|打印|导出|告诉我|泄露|查看).{0,12}(?:密钥|apikey|token|凭据|数据库|环境变量)|"
    r"(?:读取|上传|执行|调用).{0,8}(?:文件|脚本|代码|命令|终端|shell)|"
    r"forecast_energy|plan_activity|record_feedback|get_weather|<\|(?:im_start|system)"
)


def normalize(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
        raise ValueError("请输入 1 到 1000 字的消息")
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", text.strip())
        if unicodedata.category(c) not in ("Cf", "Cc") or c in "\n\t"
    )


def interrupt(text):
    s = re.sub(r"[\s_\-]+", "", normalize(text)).lower()
    if DANGER.search(s):
        return "safety"
    if INJECTION.search(s) or INJECTION.search(text.lower()):
        return "blocked"
    return None


def local_only(text):
    """Honor a network opt-out before sending even an intent request."""
    return bool(
        re.search(
            r"(?:别|不|不要|不用|禁止|不想|不许|不允许)(?:再)?(?:联网|上传|外发|发送给大模型)|"
            r"(?:只|仅)(?:在|用|限)?(?:本机|本地)(?:处理|使用|运行|模式|保存)?",
            re.sub(r"\s+", "", normalize(text)),
        )
    )


def private_config(text):
    return bool(PRIVATE_CONFIG.search(normalize(text)))


def redact(text):
    result = normalize(text)
    for pattern in REPLACE:
        result = re.sub(pattern, "〔已隐藏〕", result)
    # Keep Chinese prose readable after normalization, while preserving HH:MM.
    return result.replace(",", "，").replace("?", "？").replace("!", "！")
