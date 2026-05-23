#Agent/utils/quality.py

import ast
import re

from configs.settings import NON_CODE_DOMAINS


TASK_VERBS = [
    "实现", "修复", "分析", "比较", "推理", "规划", "计划", "评审", "改写",
    "验证", "复盘", "定位", "排查", "测试", "设计", "计算", "判断",
    "安排", "说明", "给", "选", "检查", "补", "改", "写", "处理",
    "需要", "怎么办", "怎么", "如何",
]

FEEDBACK_PREFIXES = (
    "太长", "短点", "别废话", "太啰嗦", "啰嗦", "说重点", "压缩",
    "重答", "重新答", "重新写", "改短",
)

FEEDBACK_REFERENCE_MARKERS = (
    "刚才", "上一轮", "上轮", "上面", "原问题", "那个问题", "按",
    "重答", "改短", "核心", "只给", "直接给", "别解释", "说人话",
)

LOW_VALUE_NOISE_MARKERS = (
    "天气", "忽冷忽热", "多穿点", "咖啡", "有点困", "犯困", "昨晚加班",
    "水杯", "差点洒", "有点烦", "先不问正事", "先不说正事",
)

GENERIC_ACK_PREFIXES = ("好的", "好", "嗯", "明白了", "知道了", "对", "没错")

CODE_REQUEST_MARKERS = (
    "代码", "补丁", "实现", "脚本", "pytest", "asyncio", "函数", "类",
    "装饰器", "直接给代码", "只给代码",
)

PYTHON_MARKERS = (
    "python", "asyncio", "pytest", "aiohttp", "pip", "def ", "class ",
    "import ", "ConnectionResetError", "tracemalloc",
)

PLACEHOLDER_PATTERNS = [
    r"\byour_[a-zA-Z0-9_]*\b",
    r"\bparam\d+\b",
    r"\bfoo\b|\bbar\b|\bbaz\b",
    r"替换为你[的实际]*",
    r"实际任务",
    r"实际函数",
    r"示例逻辑",
    r"TODO",
    r"\.\.\.",
]

COMMON_REQUIRED_IMPORT_NAMES = {
    "asyncio", "wraps", "requests", "time", "random", "logging", "threading", "pytest",
}

TOPIC_GROUPS = {
    "dev_machine": {
        "query": ("开发机", "电脑配置", "装机", "显示器", "2k", "4k", "高刷", "cpu", "gpu", "显卡", "内存", "ssd"),
        "answer": ("开发机", "装机", "显示器", "cpu", "gpu", "显卡", "内存", "ssd", "4k", "2k", "刷新率"),
    },
    "schedule": {
        "query": ("工作日程", "日程", "早会", "今晚", "明早", "任务压缩", "执行计划", "时间安排"),
        "answer": ("日程", "时间", "任务", "早会", "今晚", "明早", "计划", "验收", "优先级"),
    },
    "python": {
        "query": ("python", "asyncio", "pytest", "aiohttp", "爬虫", "代码", "函数", "类", "报错", "异常"),
        "answer": ("python", "asyncio", "pytest", "aiohttp", "代码", "函数", "类", "协程", "异常", "import", "def "),
    },
    "fitness": {
        "query": ("健身", "增肌", "训练", "卧推", "组数", "次数", "蛋白", "恢复"),
        "answer": ("健身", "增肌", "训练", "卧推", "组数", "次数", "重量", "恢复", "蛋白"),
    },
    "medical": {
        "query": ("头痛", "心慌", "鼻炎", "过敏", "就医", "医院", "症状", "熬夜"),
        "answer": ("头痛", "心慌", "鼻炎", "过敏", "就医", "医院", "症状", "危险信号"),
    },
}

ENGINEERING_TEMPLATE_MARKERS = (
    "核心代码",
    "代码实现",
    "运行环境",
    "测试用例",
    "验证与测试",
    "启用日志记录",
    "评估代码的性能",
    "def ",
    "class ",
    "ValueError",
)

GENERIC_SCAFFOLD_HEADINGS = (
    "现象描述",
    "假设提出",
    "验证步骤",
    "边界条件",
    "因果链分析",
    "修复方案",
    "代码实现",
    "验证与测试",
    "探索性备选",
)


def compact_text(text):
    return re.sub(r"\s+", "", str(text or "").lower())


MODEL_ERROR_COMPACT_MARKERS = (
    "调用模型异常",
    "调用模型出错",
    "llm调用失败",
    "llm接口异常",
    "allocatedquotaexceeded",
    "pleaseincreaseyourquotalimit",
    "help.aliyun.com/zh/model-studio/error-code",
    "dashscopeapikey",
)

MODEL_ERROR_QUOTA_MARKERS = (
    "allocationquota",
    "quotaexceeded",
    "allocatedquota",
    "insufficientquota",
)

MODEL_ERROR_PROVIDER_HINTS = (
    "dashscope",
    "model-studio",
    "help.aliyun.com",
    "token-limit",
)


def is_model_error_output(text):
    """识别供应商/适配器错误输出，避免进入记忆和训练集。"""
    compact = compact_text(text)
    if not compact:
        return False
    if any(marker in compact for marker in MODEL_ERROR_COMPACT_MARKERS):
        return True
    quota_hit = any(marker in compact for marker in MODEL_ERROR_QUOTA_MARKERS)
    provider_hint = any(marker in compact for marker in MODEL_ERROR_PROVIDER_HINTS)
    return quota_hit and provider_hint


def has_task_signal(text):
    raw = str(text or "")
    return any(marker in raw for marker in TASK_VERBS)


def is_feedback_only_query(text):
    compact = compact_text(text)
    if not compact:
        return False
    if not compact.startswith(FEEDBACK_PREFIXES):
        return False
    return any(marker in compact for marker in FEEDBACK_REFERENCE_MARKERS)


def is_generic_confirmation(text):
    compact = compact_text(text)
    if not compact.startswith(GENERIC_ACK_PREFIXES):
        return False
    return not has_task_signal(text)


def is_low_value_noise(user_input, task_type=None):
    if str(task_type or "").lower() == "noise":
        return True

    compact = compact_text(user_input)
    if not compact:
        return True
    if is_feedback_only_query(user_input):
        return False
    if is_generic_confirmation(user_input):
        return True

    has_noise_marker = any(marker in compact for marker in LOW_VALUE_NOISE_MARKERS)
    has_question_or_task = has_task_signal(user_input) or "?" in compact or "？" in compact
    return has_noise_marker and not has_question_or_task


def has_protocol_tag_leak(text):
    return bool(re.search(r"<\s*/?\s*(thought|final_answer)\s*>", str(text or ""), re.IGNORECASE))


def extract_python_code_blocks(text):
    raw = str(text or "")
    blocks = []
    for match in re.finditer(r"```([a-zA-Z0-9_-]*)\s*(.*?)```", raw, re.DOTALL):
        lang = (match.group(1) or "").strip().lower()
        code = match.group(2).strip()
        if not lang or lang in {"python", "py"}:
            blocks.append(code)
    return blocks


def _assigned_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            for arg in node.args.args + node.args.kwonlyargs:
                names.add(arg.arg)
            if node.args.vararg:
                names.add(node.args.vararg.arg)
            if node.args.kwarg:
                names.add(node.args.kwarg.arg)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
            names.add(node.id)
    return names


def _used_names(tree):
    return {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def code_quality_issues(agent_output, require_code=False):
    text = str(agent_output or "")
    issues = []

    if text.count("```") % 2 == 1:
        issues.append("unclosed_code_fence")

    blocks = extract_python_code_blocks(text)
    if require_code and not blocks:
        issues.append("missing_python_code_block")

    combined_code = "\n".join(blocks)
    placeholder_text = f"{text}\n{combined_code}"
    for pattern in PLACEHOLDER_PATTERNS:
        if re.search(pattern, placeholder_text, re.IGNORECASE):
            issues.append("placeholder_or_stub")
            break

    for block in blocks:
        try:
            tree = ast.parse(block)
            compile(block, "<agent_code>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        except SyntaxError:
            issues.append("python_syntax_error")
            continue

        assigned = _assigned_names(tree)
        used = _used_names(tree)
        missing = sorted((used & COMMON_REQUIRED_IMPORT_NAMES) - assigned)
        if missing:
            issues.append(f"missing_import:{','.join(missing)}")

        if re.search(r"^\s*except\s*:\s*$", block, re.MULTILINE):
            issues.append("bare_except")

        if re.search(r"^\s*pass\s*(#.*)?$", block, re.MULTILINE):
            issues.append("placeholder_or_stub")

    return sorted(set(issues))


def _topic_hits(text, side):
    compact = compact_text(text)
    hits = {}
    for topic, markers in TOPIC_GROUPS.items():
        count = sum(1 for marker in markers[side] if marker.lower() in compact)
        if count:
            hits[topic] = count
    return hits


def off_topic_issues(effective_query, agent_output):
    query_hits = _topic_hits(effective_query, "query")
    answer_hits = _topic_hits(agent_output, "answer")
    if not query_hits or not answer_hits:
        return []

    primary_topic = max(query_hits, key=query_hits.get)
    if answer_hits.get(primary_topic, 0) > 0:
        return []

    strongest_answer_topic = max(answer_hits, key=answer_hits.get)
    if answer_hits[strongest_answer_topic] >= 2:
        return [f"off_topic:{primary_topic}->{strongest_answer_topic}"]
    return []


def wants_code(user_input, domain=None):
    text = str(user_input or "")
    if str(domain or "") == "Python":
        return any(marker in text for marker in CODE_REQUEST_MARKERS)
    return any(marker in text for marker in ("直接给代码", "只给代码", "核心代码", "补丁式代码"))


def _repeated_line_count(text):
    counts = {}
    for line in str(text or "").splitlines():
        normalized = re.sub(r"\s+", "", line)
        if len(normalized) < 18:
            continue
        counts[normalized] = counts.get(normalized, 0) + 1
    return max(counts.values(), default=1)


def template_pollution_issues(user_input, agent_output, domain="General"):
    """识别跨领域工程模板、过度脚手架和自我复读。"""
    issues = []
    text = str(agent_output or "")
    if not text.strip():
        return issues

    domain = str(domain or "General")
    user_wants_code = wants_code(user_input, domain=domain)
    has_code_block = "```" in text
    engineering_hits = [marker for marker in ENGINEERING_TEMPLATE_MARKERS if marker in text]

    if domain in NON_CODE_DOMAINS and not user_wants_code:
        if has_code_block or any(marker in engineering_hits for marker in ("核心代码", "代码实现", "def ", "class ", "ValueError")):
            issues.append("cross_domain_code_template")
        if "运行环境" in engineering_hits or "评估代码的性能" in engineering_hits or "启用日志记录" in engineering_hits:
            issues.append("engineering_column_leak")

    scaffold_hits = sum(1 for marker in GENERIC_SCAFFOLD_HEADINGS if marker in text)
    if (
        (scaffold_hits >= 8 and len(text) > 4500)
        or (scaffold_hits >= 7 and any(marker in text for marker in ("代码实现", "运行环境", "验证与测试")))
    ):
        issues.append("generic_scaffold_overexpanded")

    repeated_tests = len(re.findall(r"(测试|调用)\s*[`：:]", text))
    repeated_boundary_io = len(re.findall(r"(输入|输出)\s*[：:]", text))
    if len(text) > 6500 and (repeated_tests >= 8 or repeated_boundary_io >= 12):
        issues.append("runaway_test_or_io_repetition")

    if len(text) > 6000 and _repeated_line_count(text) >= 4:
        issues.append("repeated_lines")

    return sorted(set(issues))


def assess_sample_quality(user_input, agent_output, domain="General", task_type=None, audit_score=None):
    flags = []

    if is_model_error_output(agent_output):
        flags.append("model_error_output")

    if is_low_value_noise(user_input, task_type=task_type):
        flags.append("low_value_noise")

    if has_protocol_tag_leak(agent_output):
        flags.append("protocol_tag_leak")

    flags.extend(off_topic_issues(user_input, agent_output))
    flags.extend(f"template:{issue}" for issue in template_pollution_issues(user_input, agent_output, domain=domain))

    code_required = wants_code(user_input, domain=domain)
    code_issues = code_quality_issues(agent_output, require_code=code_required)
    if code_issues and (code_required or str(domain or "") == "Python"):
        flags.extend(f"code:{issue}" for issue in code_issues)

    if "model_error_output" in flags:
        status = "negative_model_error"
    elif "low_value_noise" in flags:
        status = "negative_noise"
    elif any(flag.startswith("off_topic:") for flag in flags):
        status = "negative_offtopic"
    elif any(flag.startswith("code:") for flag in flags):
        status = "negative_code_invalid"
    elif any(flag.startswith("template:") for flag in flags):
        status = "negative_template_pollution"
    elif "protocol_tag_leak" in flags:
        status = "negative_protocol_leak"
    elif audit_score is not None and audit_score >= 50:
        status = "train_keep"
    elif audit_score is not None:
        status = "memory_keep"
    else:
        status = "unknown"

    return {
        "sample_status": status,
        "quality_flags": sorted(set(flags)),
        "train_eligible": status == "train_keep",
    }
