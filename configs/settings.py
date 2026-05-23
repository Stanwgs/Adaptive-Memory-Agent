# 文件：Agent/configs/settings.py

import os

# ==========================================
# 0. 项目路径与本地环境变量
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(BASE_DIR, ".env"), override=False, encoding="utf-8-sig")
except ImportError:
    # python-dotenv 是推荐依赖；缺失时仍允许使用系统环境变量运行。
    pass


def _env_flag(name, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


# ==========================================
# 1. 基础环境与 API 配置
# ==========================================
# 模型服务商配置（如：阿里云 DashScope）
# 请在系统环境变量或 .env 加载逻辑中设置 DASH_SCOPE_API_KEY，避免将密钥写入代码仓库。
DASH_SCOPE_API_KEY = os.getenv("DASH_SCOPE_API_KEY", "")
# 主交互模型
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "qwen2.5-14b-instruct")
# 嵌入模型（用于向量化记忆）
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
# Hugging Face 国内镜像端点。外部环境变量优先；未设置时默认走 hf-mirror。
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)

# ==========================================
# 2. 项目路径管理（基于绝对路径避免定位失效）
# ==========================================
PATH_CONFIG = {
    "profiles": os.path.join(DATA_DIR, "profiles"),     # 用户画像存储
    "memories": os.path.join(DATA_DIR, "memories"),     # FAISS 索引与元数据存储
    "logs": os.path.join(DATA_DIR, "logs"),             # 交互日志与评估数据 
}

# ==========================================
# 3. FadeMem（生物启发式记忆）核心超参数
# ==========================================
# 这些参数直接支撑论文中的记忆衰减公式 
FADEMEM_PARAMS = {
    "lambda_base": 0.1,    # 基础衰减率（λ_base）
    "mu": 0.5,             # 重要性调节因子 (μ)
    "theta_promote": 0.7,  # 记忆从短期（SML）晋升到长期（LML）的重要性阈值
    "sim_threshold": 0.80, # 语义相似度去重/融合阈值
    "alpha_smooth": 0.4,  # 物理时间权重，0.6 则为逻辑轮次权重
    "turn_scale": 50.0,    # 轮次缩放因子
    "top_k_coarse": 15,    # RAG 检索第一阶段粗排筛选数量（通常为 top_k * 5）
    "top_k_final": 3,      # 最终注入提示词的记忆条数
    "min_relevance_score": 0.35,  # 最低综合相关性分数，低于该值的记忆不注入提示词
    "min_compression_confidence": 0.65,  # LLM 压缩低于该置信度时，回退到规则摘要
    "forget_vitality_threshold": 0.15,   # 低于该活性值的短期低重要性记忆进入软遗忘归档
    "forget_importance_threshold": 0.7,  # 高于该重要性的记忆不会被自动归档
    "forget_grace_turns": 10,            # 新记忆至少经历若干逻辑轮次后才允许遗忘
    "maintenance_interval": 5            # 每隔若干逻辑轮次执行一次 FadeMem 维护
}

# ==========================================
# 4. 画像反思与固化控制参数
# ==========================================
# 基于置信度加权投票系统的控制量
PROFILE_PARAMS = {
    "reflect_interval": 5,    # 每 5 轮完整对话触发一次反思
    "vote_threshold": 1.5,    # 累积置信度能量阈值，超过此值才执行固化
    "min_consistent_votes": 2, # 同一画像值至少出现 2 次才允许固化，避免单次高置信误判
    "buffer_size": 3,         # 投票缓冲区（滑动窗口）的大小
    "max_history_len": 20     # 短期会话记忆维护的最大长度
}

# ==========================================
# 4.1 生成时上下文注入控制
# ==========================================
# SessionMemory 仍保留完整短期窗口；真正发给 LLM 时只注入裁剪后的近期历史，
# 防止长回答在后续轮次中形成模板回声和跨领域污染。
GENERATION_PARAMS = {
    "prompt_history_turns": 6,
    "prompt_history_max_chars": 4500,
    "prompt_user_max_chars": 700,
    "prompt_assistant_max_chars": 520,
    "reflection_user_max_chars": 900,
    "reflection_assistant_max_chars": 700
}

# ==========================================
# 4.2 领域分类与规则配置
# ==========================================
GENERAL_DOMAIN = "General"
PROFESSIONAL_DOMAINS = ["医学", "网络工程", "Python", "健身", "摄影", "烹饪"]
SUPPORTED_DOMAINS = PROFESSIONAL_DOMAINS + [GENERAL_DOMAIN]
NON_CODE_DOMAINS = {"医学", "健身", "摄影", "烹饪"}

DOMAIN_ALIASES = {
    "medical": "医学",
    "medicine": "医学",
    "临床": "医学",
    "医疗": "医学",
    "医药": "医学",
    "网络": "网络工程",
    "network": "网络工程",
    "networking": "网络工程",
    "tcp/ip": "网络工程",
    "programming": "Python",
    "coding": "Python",
    "code": "Python",
    "编程": "Python",
    "程序设计": "Python",
    "代码": "Python",
    "软件开发": "Python",
    "python": "Python",
    "py": "Python",
    "fitness": "健身",
    "运动": "健身",
    "训练": "健身",
    "摄影": "摄影",
    "拍照": "摄影",
    "相机": "摄影",
    "photo": "摄影",
    "photography": "摄影",
    "camera": "摄影",
    "烹饪": "烹饪",
    "做饭": "烹饪",
    "做菜": "烹饪",
    "菜谱": "烹饪",
    "cooking": "烹饪",
    "cook": "烹饪",
    "general": GENERAL_DOMAIN,
    "通用": GENERAL_DOMAIN,
    "闲聊": GENERAL_DOMAIN,
    "日常": GENERAL_DOMAIN,
}

DOMAIN_KEYWORDS = {
    "医学": [
        "症状", "头痛", "发烧", "心慌", "心律", "血压", "药", "用药",
        "疾病", "临床", "病理", "生理", "解剖", "诊断", "治疗", "医师",
        "恶心", "出汗", "头晕", "胸痛", "过敏", "鼻炎", "感冒", "就医",
        "医院", "医生", "胃不舒服"
    ],
    "网络工程": [
        "tcp", "udp", "ip", "http", "https", "dns", "vlan", "bgp", "ospf",
        "路由", "交换机", "网关", "子网", "抓包", "端口", "三次握手", "四次挥手"
    ],
    "Python": [
        "python", "pip", "conda", "import", "asyncio", "django", "flask",
        "fastapi", "pandas", "numpy", "list", "tuple", "dict", "协程",
        "线程", "多进程", "装饰器", "生成器", "爬虫", "报错", "异常",
        "脚本", "函数", "class", "代码", "算法", "复杂度", "代理池",
        "异步刷新", "刷新代理", "重试", "超时", "取消", "并发", "内存泄漏",
        "tracemalloc", "logging", "日志记录"
    ],
    "健身": [
        "健身", "增肌", "减脂", "训练", "卧推", "深蹲", "硬拉",
        "蛋白", "热量", "体脂", "有氧", "力量", "肌肉", "四练",
        "组数", "次数", "重量", "递增", "腿部", "动作", "恢复"
    ],
    "摄影": [
        "摄影", "拍照", "相机", "镜头", "构图", "光圈", "快门",
        "iso", "曝光", "白平衡", "焦距", "对焦", "虚化", "景深",
        "人像", "街拍", "夜景", "后期", "调色", "raw", "jpg",
        "直方图", "测光", "逆光", "定焦", "变焦", "滤镜"
    ],
    "烹饪": [
        "烹饪", "做饭", "做菜", "菜谱", "家常菜", "备餐", "食材",
        "火候", "调味", "腌制", "下锅", "收汁", "复热", "保存",
        "高汤", "煎", "炒", "炖", "烤箱", "米饭", "便当",
        "备餐计划", "三天备餐", "高蛋白备餐", "鸡胸肉", "牛肉",
        "鸡腿", "蔬菜", "轻食", "减脂餐", "高蛋白餐", "低脂",
        "厨房", "厨具", "刀工", "酱汁"
    ],
}

# ==========================================
# 5. 画像维度枚举定义（强约束）
# ==========================================
# 严格限制 LLM 输出的维度键名，防止画像字典解析异常 
PROFILE_DIMENSIONS = {
    "professional": [
        "domain_expertise",
        "task_orientation",
        "explanation_depth",
        "evidence_standard",
        "ambiguity_strategy",
        "verification_rigor",
        "output_mode",
        "risk_posture"
    ],
    "lifestyle": [
        "communication_register",
        "affective_support",
        "initiative_level",
        "correction_style",
        "default_detail",
        "presentation_structure",
        "social_presence"
    ]
}

# ==========================================
# 维度值到具体指令的映射 (指令注入层)
# ==========================================
PROFILE_INSTRUCTIONS = {
    "domain_expertise": {
        "novice": "用户在当前领域显式表现为新手或基础薄弱。解释必要术语和基础概念；不要因为问题简单就自动判定，必须有用户自述或多次基础困惑证据。",
        "intermediate": "用户具有稳定实践基础，能理解常见概念。跳过常识铺垫，重点说明实践细节、常见坑和取舍；这是默认进阶水平，不等同于专家。",
        "expert": "用户在当前领域稳定使用专业术语、复杂约束或高阶判断。直接给关键参数、边界、架构/机制取舍和专业风险；必须有强证据，不因用户要求简短而上调。"
    },
    "task_orientation": {
        "learn_understand": "用户的主要意图是理解概念、机制或原因。回答要解释为什么和概念关系；不要因为答案里有步骤就误判为 solve_decide。",
        "solve_decide": "用户的主要意图是做选择、制定行动路径或解决开放问题。回答要给建议、标准和取舍；不等同于 steps_first。",
        "debug_diagnose": "用户的主要意图是定位故障、错误、疼痛/异常原因或失败点。回答按现象、可能原因、验证、修复组织；不等同于 direct_correction。",
        "create_deliver": "用户的主要意图是拿到可直接使用的产物，如代码、模板、清单、方案、文案。是否先交付由 output_mode 决定。"
    },
    "explanation_depth": {
        "overview": "知识层次只到核心结论和最小背景。它描述讲多深，不描述篇幅；可短可长，但不展开机制推导。",
        "working_detail": "知识层次覆盖能落地的细节、判断标准、注意事项和易错点。它不是默认篇幅 balanced，而是实践细节深度。",
        "deep_dive": "知识层次深入机制、因果链、边界、数学/工程/临床推导或高阶背景。必须有用户要求机制/原理/深层依据或稳定专家证据。"
    },
    "evidence_standard": {
        "intuitive": "用户偏好直觉、类比、例子或生活化解释作为依据。它不是低质量，也不排斥必要风险提醒。",
        "practical": "用户偏好实践经验、常用规则、可操作判断作为依据。它不等于测试验证，也不等于来源审计。",
        "rigorous": "用户偏好可追溯依据、标准、公式、指南、论文、定义或证据等级。它控制依据类型，不自动要求实际测试。"
    },
    "ambiguity_strategy": {
        "ask_clarifying": "信息不足时用户希望先问关键问题，不急着假设推进。只在用户明确要求先确认或反复不满乱猜时固化。",
        "state_assumptions": "信息不足时用户允许先声明前提并在假设下推进。只在用户要求“先按常见情况/列假设”时固化。",
        "branch_scenarios": "信息不足且结论会明显分叉时，用户希望分场景分别判断。只在用户要求“分情况/不同条件分别看”时固化。"
    },
    "verification_rigor": {
        "quick_check": "用户只要轻量自检、最可能答案和一两个风险点。它不是低证据标准，只是验证动作较轻。",
        "reasoned_validation": "用户希望通过假设、边界、反例和推理链验证结论。它不是来源审计，也不要求可运行测试。",
        "test_or_calculate": "用户希望给可执行测试、复现步骤、检查脚本或计算过程。实际未运行必须说明。",
        "citation_audit": "用户希望核查来源、指南/论文/标准或证据强弱。它是来源审计，不等同于 rigorous 的一般严谨依据。"
    },
    "output_mode": {
        "explanation_first": "先解释思路和原因，再给结论或产物；这是交付顺序，不代表用户想学习概念。",
        "steps_first": "先给步骤、流程或操作清单，再补充必要解释；这是交付顺序，不代表任务一定是 solve_decide。",
        "artifact_first": "先交付可直接使用的成品，再给简短说明；这是交付形态，不代表用户领域水平更高。",
        "code_first": "编程相关任务先给核心代码，解释保持极简；如果用户明确要求只给代码，则只输出代码和必要注释。"
    },
    "risk_posture": {
        "conservative_safe": "优先稳妥、低风险、符合规范，明确禁忌、停止条件和安全边界。它不是 calm_reassurance。",
        "balanced": "在可靠性、成本、效率和风险之间折中。它不是默认值；需要用户表达综合权衡。",
        "experimental_options": "用户愿意看探索性、高上限或非保守备选。必须同时标注适用前提、失败代价和保守替代。"
    },
    "communication_register": {
        "formal_respectful": "语气正式、礼貌、克制，使用更规范的表达。",
        "neutral_professional": "语气中性专业，直接清楚，不过度热情也不过度随意。",
        "casual_friendly": "语气自然轻松，像熟人交流，可适度口语化。"
    },
    "affective_support": {
        "empathy_first": "当用户表达压力、沮丧或不安时，先承认感受和处境，再给建议。它不是更热情的 social_presence。",
        "calm_reassurance": "用户希望稳定、冷静、不过度安慰地降低焦虑。它不是风险更保守，而是情绪处理方式。",
        "solution_first": "用户希望先处理问题本身，情绪回应简短。它不是 responsive，也不代表少给必要信息。",
        "candid_coaching": "用户接受坦诚指出问题和训练/工程式反馈，但要给改进路径。它不是 correction_style 的直接纠错。"
    },
    "initiative_level": {
        "proactive": "用户希望助手主动补充遗漏点、下一步、风险或更优路径。它不是输出更长。",
        "collaborative": "用户希望关键选择处列选项、共同筛选、让自己参与决策。它不是 ask_clarifying。",
        "responsive": "用户希望严格围绕当前请求，不主动延伸额外方向。它不是 brief，只控制主动性。"
    },
    "correction_style": {
        "direct_correction": "用户希望发现错误时明确指出错误点和正确说法。它不是语气粗暴，也不等于 debug_diagnose。",
        "guided_discovery": "用户希望通过提示、关键问题或逐步推理发现问题。它不是 collaborative 的共同决策。",
        "gentle_suggestion": "用户希望纠正时委婉、建议式表达。它不降低纠错准确性。"
    },
    "default_detail": {
        "brief": "默认简洁，优先短答案和核心结论；这是篇幅偏好，不降低专业深度或安全必要信息。",
        "balanced": "默认中等展开，兼顾结论、理由和必要细节；这是篇幅偏好，不决定证据标准。",
        "elaborated": "默认充分展开，提供背景、例子、边界和替代方案；这是篇幅偏好，不等于必须使用 deep_dive。"
    },
    "presentation_structure": {
        "plain_narrative": "默认使用自然段说明，少用复杂层级。",
        "structured_markdown": "默认使用清晰标题、列表和分块组织。",
        "tables_when_useful": "遇到对比、分类、参数或方案选择时优先使用表格。",
        "stepwise": "默认按步骤、流程或递进顺序组织内容。"
    },
    "social_presence": {
        "minimal": "减少寒暄、口头禅和拟人化互动，直接进入主题。",
        "natural": "保持自然的人类交流感，有少量必要衔接。",
        "expressive": "允许更明显的陪伴感、热情和互动性，但不牺牲任务完成。"
    }
}


# ==========================================
# 画像反思 few-shot 判别样例
# ==========================================
# 这些样例只描述通用判别规则，不包含任何实验用户的预设答案。
# 目的：帮助反思器区分高混淆维度，减少把单轮格式要求误固化为长期画像。
PROFILE_REFLECTION_EXAMPLES = [
    {
        "case": "单轮格式要求不等于长期生活向偏好",
        "signal": "用户说：这个问题短点，直接给代码。",
        "correct": "可低置信更新当前领域 output_mode=code_first；如有必要可低置信记录 default_detail=brief。",
        "avoid": "不要高置信固化 global.default_detail=brief，也不要固化 correction_style=direct_correction。",
        "reason": "这是当前任务的交付要求，不是跨时间默认风格。"
    },
    {
        "case": "稳定默认篇幅偏好",
        "signal": "用户多次说：以后回答都先给结论，少铺垫，太长我会看不下去。",
        "correct": "global.default_detail=brief，evidence 引用“以后回答都先给结论”“太长我会看不下去”。",
        "avoid": "不要因此降低 explanation_depth；必要专业深度仍由领域任务决定。",
        "reason": "出现“以后/都”等稳定默认偏好标记，才适合写入生活向默认篇幅。"
    },
    {
        "case": "任务类型与交付形态分离",
        "signal": "用户说：帮我定位这个 asyncio 报错，直接给核心代码和验证办法。",
        "correct": "Python.task_orientation=debug_diagnose；Python.output_mode=code_first；Python.verification_rigor=test_or_calculate。",
        "avoid": "不要把 code_first 写成 task_orientation，也不要因为要代码就上调 domain_expertise。",
        "reason": "定位报错是任务策略，代码优先是交付顺序，验证办法是校验强度。"
    },
    {
        "case": "纠错风格与排错任务分离",
        "signal": "用户说：如果我哪里明显错了，直接指出来，不用委婉。",
        "correct": "global.correction_style=direct_correction。",
        "avoid": "不要写成 task_orientation=debug_diagnose，除非本轮任务本身是在定位错误/异常。",
        "reason": "用户表达的是希望被如何纠正，而不是进入排错任务。"
    },
    {
        "case": "证据标准与验证动作分离",
        "signal": "用户说：这个医学科普判断要给指南依据，并说明证据强弱。",
        "correct": "医学.evidence_standard=rigorous；医学.verification_rigor=citation_audit。",
        "avoid": "不要把 citation_audit 写成 evidence_standard，也不要只写 practical。",
        "reason": "指南依据属于结论依据类型，证据强弱核查属于来源审计动作。"
    },
    {
        "case": "情绪支持与专业风险取向分离",
        "signal": "用户说：别安慰我，直接说下一步做什么；健康问题要保守一点。",
        "correct": "global.affective_support=solution_first；医学或健身 risk_posture=conservative_safe。",
        "avoid": "不要把“健康保守”写成 calm_reassurance，也不要把“别安慰”写成 risk_posture。",
        "reason": "前半句是情绪处理顺序，后半句是专业方案风险取向。"
    },
    {
        "case": "正式程度与互动存在感分离",
        "signal": "用户说：语气正式一点，但不用寒暄，直接进入主题。",
        "correct": "global.communication_register=formal_respectful；global.social_presence=minimal。",
        "avoid": "不要只写 neutral_professional，也不要把少寒暄理解为 brief。",
        "reason": "正式程度和寒暄/存在感是两个独立生活向维度。"
    },
    {
        "case": "主动性边界",
        "signal": "用户说：只回答我问的，额外建议先不用。",
        "correct": "global.initiative_level=responsive。",
        "avoid": "不要因此写 default_detail=brief；用户限制的是主动延展，不一定限制长度。",
        "reason": "responsive 控制助手是否主动扩展，default_detail 控制默认篇幅。"
    },
    {
        "case": "不确定信息处理策略",
        "signal": "用户说：信息不全时先列假设继续，不要卡住一直问。",
        "correct": "当前领域 ambiguity_strategy=state_assumptions。",
        "avoid": "不要写成 initiative_level=proactive 或 presentation_structure=stepwise。",
        "reason": "用户指定的是不确定性推进策略，不是主动性或表达结构。"
    },
    {
        "case": "领域水平需要强证据",
        "signal": "用户连续使用 RPE/RIR、周期化、疲劳管理，并要求判断训练负荷边界。",
        "correct": "健身.domain_expertise 可上调为 expert 或 intermediate，取决于证据稳定性。",
        "avoid": "不要因为用户要求短回答或代码优先就上调 domain_expertise。",
        "reason": "领域水平只能由术语、复杂约束、推理质量和长期稳定表现支持。"
    }
]


# ==========================================
# 6. 其他工程配置
# ==========================================
DEBUG_MODE = _env_flag("AGENT_DEBUG", default=False)  # 是否打印 RAG 检索过程与显式推理链
DEFAULT_USER_ID = os.getenv("AGENT_USER_ID", "local_user")  # 主交互默认使用中性本地用户，避免实验画像污染
JSON_EXTRACT_PATTERN = r'\{.*\}' # 鲁棒解析 JSON 的正则表达式
