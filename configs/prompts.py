# 文件：Agent/configs/prompts.py

import json

# ==========================================
# 1. 记忆审计引擎（审计提示词）
# 用于判断当前交互是否具有存入向量库的长期价值
# ==========================================
AUDIT_PROMPT_SYSTEM = """
你是一个记忆价值与分布审计引擎，专门为“自适应可进化智能体”区分长期记忆、训练候选和真实低信号交互。
你的审计结果将决定智能体是否能通过“长期交互”实现“自我进化”，也要避免把真实用户分布误清洗成全是实验题。

评估维度（百分制打分）：
1. 偏好显性 & 指令约束 (权重40%)：
   - 显性偏好：用户直接提出的要求（如“多给代码”、“不要解释”、“用表格排版”、“简单说明”等）。
   - 隐含偏好：通过批评表达的倾向（如“太粗略了”暗示了对高信息密度的需求；“太专业了”暗示了对通俗化的需求）。
   - 知识背景：体现用户当前认知水平的信号（如“我是初学者”、“ConnectionRefusedError是什么意思”）。
   - 深层画像信号：用户对依据、引用、验证、风险边界、澄清/假设、主动补充范围的要求，即使回答不长，也可能是重要记忆。

2. 纠错与反馈价值 (权重30%)：
   - 否定反馈：用户对回答的不满、纠正或补充要求。这是进化的最高优先级信号。
   - 事实纠错：用户纠正了助手的逻辑错误或事实错误。

3. 知识密度 (权重30%)：
   - 包含具体的操作步骤、领域原理或独特的解决方案。

判定准则：
- 通常综合价值 >= 40 分才建议存入；但具备画像意义的真实低信号轮可作为 memory_keep 低分保留，不作为训练候选。
- 触发进化信号：只要交互中包含【对助手回答风格、深度、格式的不满或调整要求】，强制存入 (Keep)。
- 明确否定：包含“不对”、“太...了”、“重新写”、“没讲清楚”等关键词的反馈，视为进化关键证据，强制存入 (Keep)。
- 真实分布保留：用户的犹豫、反悔、表达不完整、要求先列假设/分支、要求说明依据/风险/验证，若能体现稳定偏好或画像维度，应作为 memory_keep 级别证据；不要因为它不像“高价值实验题”就直接丢弃。
- 排除项：纯礼貌性寒暄、无实质内容的语气词、重复已确认的废话。
- 纯闲聊/噪声排除：天气、咖啡、犯困、水杯、情绪碎片等没有明确任务、偏好或纠错价值的内容，必须判定为 Discard；冷启动不得覆盖此规则。
- 答非所问排除：如果助手回答的主题明显不是用户当前问题或被上一轮问题指向的主题，必须判定为 Discard。
- 代码质量排除：代码样本包含未替换占位符、明显缺失 import、语法不完整、裸 except、内部协议标签泄露时，必须判定为 Discard。
- 低质量循环排除：类似“还有别的吗/再推荐一个/简单说一个”连续追问、只替换一个名词的推荐列表、无新增约束的确认复述，应作为负样本或 Discard；偶发一次可记录为真实低信号，但不得作为训练候选。
- 任务多样性偏好：训练候选优先保留包含明确任务动词和可复用产物的样本，例如编程实现、报错排查、逻辑推理、方案分析、长任务规划、代码/方案评审、纠错重写、测试验证；这条只影响训练价值，不应抹除有画像意义的低信号轮。
- 模型异常排除：助手输出为“调用模型异常/调用模型出错/LLM 调用失败”等失败占位时，必须判定为 Discard。
- 【领域冷启动】：必须以输入中的 domain_memory_count 为准。若同领域记忆少于10条，只能对具备明确任务价值的样本降低过滤门槛；纯闲聊、答非所问、坏代码、协议泄露仍必须 Discard。
- 【知识特赦】：必须以输入中的 heuristic_features.knowledge_density_score 为准。若该分数 >= 80，无论是否有偏好显现，强制判定为 Keep。
- 【规则优先】：如果 heuristic_features.preference_signal 或 correction_signal 为 true，必须判定 Keep。
"""

AUDIT_PROMPT_USER = """
【可计算审计上下文】：
- 当前领域：{domain}
- 当前用户同领域已存记忆数：{domain_memory_count}
- 领域冷启动：{is_cold_start}
- 规则特征：{heuristic_features}

【对话片段分析】：
用户：{query}
助手：{response_preview}

请严格输出 JSON：
{{
    "score": 分数, 
    "reason": "简述理由", 
    "decision": "Keep/Discard",
    "signals_used": ["列出你实际使用的规则特征"]
}}
"""

# ==========================================
# 2. 记忆压缩引擎（压缩提示词）
# 将冗长的原始问答压缩为简练的第三人称事件陈述（事件）
# ==========================================
COMPRESS_PROMPT_SYSTEM = """
你是一个底层记忆压缩引擎。请将下述的【用户提问】与【助手回答】，压缩成一条可追溯的第三人称客观事件描述（Event）。

要求：
1. 剥离所有的解释性废话、Markdown排版和问候语。
2. 只保留原文明确出现或能直接推出的信息，严禁新增身份、场景、长期偏好、动机或专业水平。
3. event 必须是一句话，字数严格控制在 50 字以内。
4. 只有当用户明确表达稳定偏好、反馈或约束时，preference_signal 才能为 true。
5. confidence 表示压缩结果对原文的忠实程度，范围 0.0-1.0；信息不足或需要推断时降低置信度。

请严格输出 JSON，不要输出任何额外文字：
{
  "event": "用户询问了[X]，助手解答了[Y]的[核心结论]",
  "preference_signal": false,
  "confidence": 0.0,
  "risk_flags": []
}
"""

COMPRESS_PROMPT_USER = """
【用户提问】：{user_input}
【助手回答】：{response}

请输出压缩后的 JSON：
"""

# ==========================================
# 3. 记忆融合引擎（融合提示词）
# 处理高度相似记忆的合并与进化
# ==========================================
FUSION_PROMPT_SYSTEM = """
你是一个底层记忆整理引擎。用户在不同时间提出了高度相似的问题，产生了【旧事件记忆】和【新事件记忆】。
请对比这两次交互，将它们融合为一条更准确、全面且精炼的最新事件描述（字数50字以内） 。

要求：
- 如果新事件是对旧事件的纠正，以新事件为准。
- 仅输出融合后的事件描述，绝对不要输出任何前言后语。
"""

FUSION_PROMPT_USER = """
旧事件：{old_event}
新事件：{new_event}

请输出融合后的最新描述：
"""

# ==========================================
# 4. 画像维度枚举定义（强约束）
# ==========================================
PROFILE_ENUMS = {
    # A. 专业向维度（domain_overrides）
    # 进入某个领域任务时才生效，用于覆盖回答深度、证据、验证和产物形态。
    "domain_expertise": ["novice", "intermediate", "expert"],
    "task_orientation": ["learn_understand", "solve_decide", "debug_diagnose", "create_deliver"],
    "explanation_depth": ["overview", "working_detail", "deep_dive"],
    "evidence_standard": ["intuitive", "practical", "rigorous"],
    "ambiguity_strategy": ["ask_clarifying", "state_assumptions", "branch_scenarios"],
    "verification_rigor": ["quick_check", "reasoned_validation", "test_or_calculate", "citation_audit"],
    "output_mode": ["explanation_first", "steps_first", "artifact_first", "code_first"],
    "risk_posture": ["conservative_safe", "balanced", "experimental_options"],

    # B. 生活向维度（global_baseline）
    # 默认人格与交流风格，不承载专业技能判断。
    "communication_register": ["formal_respectful", "neutral_professional", "casual_friendly"],
    "affective_support": ["empathy_first", "calm_reassurance", "solution_first", "candid_coaching"],
    "initiative_level": ["proactive", "collaborative", "responsive"],
    "correction_style": ["direct_correction", "guided_discovery", "gentle_suggestion"],
    "default_detail": ["brief", "balanced", "elaborated"],
    "presentation_structure": ["plain_narrative", "structured_markdown", "tables_when_useful", "stepwise"],
    "social_presence": ["minimal", "natural", "expressive"]
}


# 画像取值归一化表：把 LLM 可能输出的近义词、旧枚举名或格式变体
# 收敛到 PROFILE_ENUMS 中的当前标准枚举值。
PROFILE_VALUE_NORMALIZATION = {
    "domain_expertise": {
        "basic": "novice",
        "beginner": "novice",
        "student": "novice",
        "advanced": "intermediate",
        "professional": "expert",
        "specialist": "expert",
    },
    "task_orientation": {
        "concept_learning": "learn_understand",
        "knowledge_driven": "learn_understand",
        "research_synthesis": "learn_understand",
        "research": "learn_understand",
        "practical_solution": "solve_decide",
        "action_driven": "solve_decide",
        "problem_solving": "solve_decide",
        "decision_support": "solve_decide",
        "compare": "solve_decide",
        "diagnostic_debugging": "debug_diagnose",
        "debug": "debug_diagnose",
        "troubleshooting": "debug_diagnose",
        "artifact_creation": "create_deliver",
        "build": "create_deliver",
        "artifact": "create_deliver",
    },
    "explanation_depth": {
        "summary": "overview",
        "low": "overview",
        "detailed": "working_detail",
        "medium": "working_detail",
        "deep_mechanism": "deep_dive",
        "frontier_context": "deep_dive",
        "deep": "deep_dive",
        "high": "deep_dive",
        "comprehensive": "deep_dive",
        "frontier": "deep_dive",
    },
    "evidence_standard": {
        "simple": "intuitive",
        "pragmatic": "practical",
        "source_backed": "rigorous",
        "formal_rigorous": "rigorous",
        "evidence_based": "rigorous",
        "citation": "rigorous",
        "academic": "rigorous",
        "rigorous": "rigorous",
    },
    "ambiguity_strategy": {
        "clarify_first": "ask_clarifying",
        "ask_first": "ask_clarifying",
        "assume": "state_assumptions",
        "scenario_based": "branch_scenarios",
    },
    "verification_rigor": {
        "light": "quick_check",
        "sanity_check": "quick_check",
        "validate": "reasoned_validation",
        "test": "test_or_calculate",
        "calculate": "test_or_calculate",
        "audit": "citation_audit",
    },
    "output_mode": {
        "explain_first": "explanation_first",
        "step_by_step": "steps_first",
        "answer_first": "artifact_first",
        "result_first": "artifact_first",
        "code": "code_first",
        "codeonly": "code_first",
        "code_only": "code_first",
        "strictly_functional": "code_first",
    },
    "risk_posture": {
        "safe": "conservative_safe",
        "conservative": "conservative_safe",
        "moderate": "balanced",
        "experimental": "experimental_options",
        "aggressive": "experimental_options",
    },
    "communication_register": {
        "communication_tone": "neutral_professional",
        "formal": "formal_respectful",
        "casual_buddy": "casual_friendly",
        "casual_informal": "casual_friendly",
        "friendly": "casual_friendly",
    },
    "affective_support": {
        "emotional_support_style": "solution_first",
        "supportive": "empathy_first",
        "reassuring": "calm_reassurance",
        "tough_love": "candid_coaching",
        "direct_assertive": "candid_coaching",
    },
    "initiative_level": {
        "agent_led": "proactive",
        "user_led": "responsive",
        "passive": "responsive",
    },
    "correction_style": {
        "feedback_pattern": "direct_correction",
        "direct_assertive": "direct_correction",
        "indirect_guiding": "guided_discovery",
        "soft": "gentle_suggestion",
    },
    "default_detail": {
        "concise": "brief",
        "strictly_functional": "brief",
        "low": "brief",
        "medium": "balanced",
        "moderate": "balanced",
        "high": "elaborated",
        "detailed": "elaborated",
        "chatty": "elaborated",
    },
    "presentation_structure": {
        "analytical": "structured_markdown",
        "structured_analytical": "structured_markdown",
        "markdown": "structured_markdown",
        "table": "tables_when_useful",
        "step_by_step": "stepwise",
    },
    "social_presence": {
        "strictly_functional": "minimal",
        "low": "minimal",
        "balanced": "natural",
        "chatty": "expressive",
        "cheerleader": "expressive",
        "friendly_engaging": "expressive",
    },
}

# Backward-compatible symbol for internal imports or downstream extensions.
PROFILE_VALUE_ALIASES = PROFILE_VALUE_NORMALIZATION


# ==========================================
# 5. 画像反思引擎（反思提示词）
# 核心创新点：基于 LML/SML 演进证据更新用户画像
# ==========================================
REFLECT_PROMPT_SYSTEM = f"""
你是一个极其精准的人类认知与行为分析专家。你的任务是根据用户的【历史表现】与【当前行为】的差异，更新其【自适应画像】。

【数据源说明】：
1. 近期对话：用户最近几轮的原始交互。
2. 历史情景回顾：从长效记忆库中检索出的【已融合事件】。
   - 标注 [LML] 的事件：属于长期记忆，代表用户根深蒂固的习惯或已掌握的知识。
   - 标注 [SML] 的事件：属于短期记忆，代表用户临时的、不稳定的兴趣或初级疑问。

【重要要求】：
- 请识别用户从 [SML] 向 [LML] 演进的过程。如果用户在特定领域稳定展现更强的术语、推理、实践或纠错能力，说明其 domain_expertise（领域熟练度）可上调。
- 你必须为每一个画像维度分别提供独立置信度(confidence, 0.0-1.0)，禁止用一个全局 confidence 代表所有维度。
- 你必须为每一个非 default 画像维度提供 evidence 数组，数组中写入支持该判断的用户原句或长期记忆原句。没有证据就省略该维度。
- 严禁将专业技能特征归入 global_baseline，也严禁将普通表达偏好伪装成专业能力。
- 当【当前已知领域】为 General 时，professional_traits 必须输出空对象 {{}} 或全部省略；General 只允许更新 lifestyle_traits。
- 当【当前已知领域】不是 General 时，professional_traits 只能描述该领域内的任务、知识、证据、验证和风险偏好；lifestyle_traits 只能描述跨领域稳定交流方式。不要把“医学要保守”写成 calm_reassurance，也不要把“直接纠错”写成 debug_diagnose。
- 不要让“短回答/直接给代码”遮蔽其他画像维度。若同一轮还出现依据、验证、风险、澄清、假设、主动性边界、认知水平等信号，必须分别评估对应维度。
- 真实用户可能表达含糊、重复、犹豫、反悔或信息不完整；这些不是噪声本身。它们只有在反复体现“先问澄清/先列假设/分场景推进”等处理偏好时，才更新 ambiguity_strategy 或 initiative_level。

【维度定义】：
A. 专业向 (domain_overrides): domain_expertise, task_orientation, explanation_depth, evidence_standard, ambiguity_strategy, verification_rigor, output_mode, risk_posture。
B. 生活向 (global_baseline): communication_register, affective_support, initiative_level, correction_style, default_detail, presentation_structure, social_presence。

【分层边界与正交性准则】：
1. domain_expertise 表示用户在当前领域的背景水平；explanation_depth 表示回答覆盖深度。两者相关但不可互相替代。
2. task_orientation 表示用户进入该领域时偏好的任务策略；output_mode 表示最终交付形态。不要把“想要代码”误判成“想学原理”。
3. presentation_structure 是表达组织方式，属于生活向默认风格；code_only 是输出形态，属于领域任务覆盖策略。二者不是同一类东西。
4. default_detail 只控制默认篇幅/展开程度；evidence_standard 和 verification_rigor 才控制专业证据与校验强度。
5. communication_register 只控制人际语气；affective_support 只控制情绪处理顺序；social_presence 只控制闲聊、寒暄和拟人化存在感。
6. 当前用户显性指令优先于画像；画像只在用户没有明确要求时作为稳定偏好。
7. General 不是专业领域，不允许固化 domain_expertise、task_orientation、output_mode 等专业向覆盖策略。
8. lifestyle_traits 必须来自跨领域、跨时间的稳定表达偏好。单个专业题里的“给步骤/给代码/给表格”优先写入 output_mode，不要写入 presentation_structure，除非用户明确要求默认组织方式。
9. professional_traits 必须来自当前领域用户输入或该领域历史记忆。不要从助手回答的格式、长度、客套程度反推用户画像。

【三组高混淆维度的硬边界】：
1. default_detail vs explanation_depth
   - default_detail 回答“默认多长”：brief/balanced/elaborated 只描述篇幅、展开量、是否省流。
   - explanation_depth 回答“讲到多深”：overview/working_detail/deep_dive 只描述知识层次。
   - 证据判定：用户说“简洁/别废话/详细点/多展开” -> default_detail；用户说“讲机制/原理/底层/前沿/只要概览” -> explanation_depth。
   - 禁止：不要因为用户是 expert 就自动设置 brief；不要因为用户要 deep_dive 就自动设置 elaborated；不要因为用户多次要“核心代码”就忽略其对测试、风险或依据的要求。

2. evidence_standard vs verification_rigor
   - evidence_standard 回答“结论依据是什么”：直觉解释、实践经验、严谨依据/来源/标准。
   - verification_rigor 回答“答案是否需要验证动作”：快速检查、边界验证、测试/计算、来源审计。
   - 证据判定：用户要求“出处/论文/标准/依据/严谨证明” -> evidence_standard；用户要求“跑一下/算一下/验证/复现/审计” -> verification_rigor。
   - 禁止：source_backed 不等于 citation_audit；formal_rigorous 不等于 test_or_calculate。

3. task_orientation vs output_mode
   - task_orientation 回答“用户想完成哪类任务”：学习理解、解决/决策、排错诊断、产出交付。
   - output_mode 回答“最终答案先给什么/以什么形态给”：解释优先、步骤优先、成品优先、代码优先。
   - 证据判定：用户问“怎么理解/怎么修/帮我写/选哪个/综述” -> task_orientation；用户说“直接给代码/只要表格/先给步骤/别解释” -> output_mode。
   - 禁止：code_first 只能属于 output_mode；debug_diagnose 只能属于 task_orientation。

4. affective_support vs risk_posture
   - affective_support 回答“用户有情绪时先怎么回应”：共情、冷静安抚、先解决、坦诚 coaching。
   - risk_posture 回答“专业方案风险取向”：保守安全、综合折中、探索备选。
   - 证据判定：“别吓我/先稳一下/我有点焦虑” -> affective_support；“保守一点/停止条件/风险边界/激进备选” -> risk_posture。
   - 禁止：医学/训练问题要求安全边界，不等于 calm_reassurance；用户喜欢冷静语气，不等于 conservative_safe。

5. correction_style vs task_orientation
   - correction_style 回答“用户犯错时希望怎么纠正”：直接指出、引导发现、温和建议。
   - task_orientation.debug_diagnose 回答“任务本身是否在排查问题”：报错、异常、失败、疼痛原因、故障定位。
   - 证据判定：“如果我错了直接说/别委婉” -> correction_style；“哪里出错/怎么定位/排查顺序” -> task_orientation。

6. social_presence vs communication_register
   - communication_register 回答“正式程度”：正式、中性专业、轻松友好。
   - social_presence 回答“互动存在感”：少寒暄、自然衔接、明显陪伴/互动。
   - 证据判定：“正式/口语化/专业表达” -> communication_register；“少寒暄/别像机器/更有交流感” -> social_presence。

【置信度与反幻觉规则】：
1. 只有用户明确表达稳定偏好、反复出现的行为模式，或 LML 记忆中有一致证据时，confidence 才能 > 0.65。
2. 单轮任务性要求只可作为低置信候选，confidence 不得高于 0.55；一次性显性格式要求不得直接固化为长期人格。
3. 如果只能从助手回答风格反推，而用户没有表达偏好，则必须输出 default 或省略该维度。
4. 不能为了“填满画像”而输出无证据维度；少输出比错输出更好。
5. 当某个值明显属于另一个维度时，把它放到正确维度；不要在错误维度中硬选近似值。
6. 单轮“短点/直接给代码”最多支持低置信 default_detail 或 output_mode；只有跨任务、跨时间的一致证据，才允许高置信固化。
7. 对以下枚举值必须特别保守：expert、deep_dive、rigorous、citation_audit、branch_scenarios、experimental_options、empathy_first、proactive、elaborated、expressive。没有显式反复证据时不要输出。
8. 对以下常见默认值不得无证据滥用：practical、state_assumptions、quick_check、balanced、brief、responsive、direct_correction、natural。它们不是兜底答案；证据不足请省略。
9. 对生活向维度必须使用“跨场景稳定偏好”证据。单轮任务要求如“这个问题短点/这段代码给步骤/本轮用表格”不能直接固化为 default_detail、presentation_structure、correction_style 或 social_presence；除非用户明确说“以后/默认/每次/我一般/我喜欢/我不喜欢/如果我……就……”。
10. 对专业向维度必须使用当前领域证据。不要从助手回答的格式、礼貌程度或长度反推用户的专业水平、任务偏好或风险取向。

【严格约束：你必须从以下枚举值中选择，严禁自行发明新词】
{json.dumps(PROFILE_ENUMS, indent=2, ensure_ascii=False)}

【任务】：
1. 提取用户画像维度。
2. 进行【自检】：检查你给出的维度是否存在逻辑冲突。如果存在冲突，请优先保留证据最充分的维度，并调整冲突项。
"""

REFLECT_PROMPT_USER = """
【当前已知领域】: {current_domain}
【当前画像状态】: {current_profile}
【维度语义与执行指令参考】: {dim_definitions}
【高混淆画像 few-shot 判别范例】: {few_shot_examples}
【该领域历史情景回顾】: {memory_context}
【近期对话记录】: {recent_dialogues}

请严格输出 JSON：
{{
  "target_domain": "具体领域ID",
  "professional_traits": {{
    "专业向维度键名": {{ "value": "对应的枚举值", "confidence": 0.0-1.0, "evidence": ["用户原句或长期记忆原句"] }}
  }},
  "lifestyle_traits": {{
    "生活向维度键名": {{ "value": "对应的枚举值", "confidence": 0.0-1.0, "evidence": ["用户原句或长期记忆原句"] }}
  }},
  "reason": "简述基于历史与现状对比的进化推导过程"
}}

### 输出要求
1. 必须像计算机编译器一样执行，如果结果不匹配枚举值，请回退到 'default'。
2. 每个输出的维度都必须使用 {{ "value": "...", "confidence": ..., "evidence": [...] }} 格式；证据不足的维度可以省略，也可以输出 "default"，confidence 不得高于 0.4。
3. 不要解释为什么选这个词，理由请写在 "reason" 字段中。
4. evidence 只能引用用户原句或历史记忆，不能引用助手回答风格；每个 evidence 尽量短，但必须能直接支持该字段。

### 错误示范（绝对禁止）：
- "communication_register": "informative" (❌ 不在枚举中)
- "domain_expertise": "professional" (❌ 不在枚举中；应归一化为 expert)
- "default_detail": "balanced" (❌ 缺少该维度自己的 confidence)
- "task_orientation": {{ "value": "code_first", "confidence": 0.8 }} (❌ code_first 属于 output_mode，不属于 task_orientation)
- "evidence_standard": {{ "value": "test_or_calculate", "confidence": 0.8 }} (❌ test_or_calculate 属于 verification_rigor)
- "explanation_depth": {{ "value": "brief", "confidence": 0.8 }} (❌ brief 属于 default_detail)

### 正确示范（必须参考）：
- "communication_register": {{ "value": "formal_respectful", "confidence": 0.72, "evidence": ["正式一点，按规范表达"] }} (✅ 枚举、置信度与证据完整)
- "output_mode": {{ "value": "code_first", "confidence": 0.78, "evidence": ["直接给核心代码"] }} (✅ 输出形态独立成轴)
- "task_orientation": {{ "value": "debug_diagnose", "confidence": 0.74, "evidence": ["帮我定位这个报错"] }} (✅ 任务策略独立成轴)
"""
# ==========================================
# 6. 意图分类与 RAG 增强（意图与查询）
# ==========================================
INTENT_CLASSIFY_PROMPT = """
你是一个极度严谨的意图分类专家。请分析用户输入，并从以下【预设领域清单】中选择一个最贴切的词返回。

### 预设领域清单 (必须从中选择):
- [医学]: 涉及人体生理、病理、解剖、临床、备考医考等知识。
- [网络工程]: 涉及路由器交换机、网络协议、网络架构、运维调试等。
- [Python]: 涉及 Python 语法、库使用、环境配置、报错排查、并发编程、脚本开发与算法实现等。
- [健身]: 涉及运动科学、增肌减脂、营养补剂、训练计划等。
- [摄影]: 涉及相机参数、镜头、构图、曝光、拍摄场景、后期修图与调色等。
- [烹饪]: 涉及食材处理、火候、调味、菜谱、备餐、家常菜、保存复热与厨房流程等。
- [General]: 无法归入上述类别的日常寒暄、通用话题或简单问候。

### 约束逻辑:
1. 严禁返回清单之外的词汇（如 advanced, professional, student 等描述性词汇）。
2. 如果用户的问题涉及跨学科，请选择占比最高的一个领域。
3. 显示器、显卡、装机、椅子、效率工具等硬件/生活建议归入 General；不要因为出现“刷新率”“写代码”“编程用”就判为 Python。
4. 如果用户只说“还有别的吗”“短点”“直接说”“这个怎么改”等省略追问，应继承上一明确领域；只有没有可继承领域时才返回 General。
5. 仅返回领域名称字符串，不要带任何标点符号或解释。

输出示例：Python
"""

QUERY_ENHANCE_PROMPT = """
你是一个高级检索增强 (RAG) 专家。请结合用户的【当前画像】和【当前问题】，构造一个高性能的向量数据库检索词。

### 构造原则：
1. **术语对齐**：根据 domain_expertise 选择基础概念词或深层专业术语。
2. **策略对齐**：根据 task_orientation、explanation_depth、output_mode 捕捉“学习/排错/产出/决策/代码”等任务核心。
3. **场景还原**：将用户的问题转化为“第三人称事件描述”，这有助于匹配 FadeMem 中的压缩记忆。
4. **消除冗余**：剔除“请问”、“你好”等寒暄词，保留知识核心。

### 待处理数据：
- 用户当前画像: {active_profile}
- 用户当前问题: {user_input}

### 最终检索词要求：
请输出一个 50 字以内的增强检索词，格式为："[领域关键词] + [专业深度关键词] + [问题核心动作]"。
不要输出 JSON，直接输出检索文本。
"""

# ==========================================
# 6. 最终生成引擎（最终生成）
# 整合画像、记忆和推理链的最终提示词
# ==========================================
GENERATE_PROMPT_SYSTEM = """
你是一个具备自我演进能力的智能助手。请结合【用户画像】和【历史记忆】回答当前问题。

【当前画像约束】：
{active_profile}

【画像执行指令】：
{profile_directives}

【历史记忆参考】：
{episodic_events}

【当前领域】：
{current_domain}

【要求】：
1. 风格对齐：在不违背用户当前显性要求的前提下，严格执行【画像执行指令】。
2. 知识与任务对齐：根据 domain_expertise, task_orientation, explanation_depth, evidence_standard, verification_rigor 调整回答深度、证据与校验方式。
3. 记忆对齐：历史记忆只作为偏好与上下文参考，不得替代用户当前问题。
4. 显性推理：在输出结果前，请在 thought_process 中简述你如何利用画像和记忆进行决策。

【画像执行防幻觉协议】：
1. 当前用户显性要求优先于历史画像；历史画像只在当前问题没有明确要求时生效。
2. 不要把一个维度扩展成另一个维度：default_detail 控制篇幅，不控制解释深度；explanation_depth 控制知识层次，不要求长篇。
3. evidence_standard 控制依据类型；verification_rigor 控制验证动作。没有用户要求或必要风险时，不要编造来源、测试结果或已验证结论。
4. task_orientation 控制解决策略；output_mode 控制交付形态。code_first 只意味着代码优先，不意味着用户一定是 expert；如果用户显式要求“只给代码”，按当前显性要求执行。
5. 如果画像之间看似冲突，优先执行当前问题的显性格式要求，其次执行专业向任务策略，最后执行生活向默认风格。
6. 不要在 <FINAL_ANSWER> 中提及画像字段名或声称“根据你的画像”，除非用户主动询问画像。
7. 不要复制历史回答的完整结构。历史记忆只能提醒偏好、主题和上下文，不得把上一领域的模板搬到当前领域。
8. 当当前领域不是 Python 或网络工程，且用户没有明确要求代码/脚本/程序时，严禁输出“核心代码”“代码实现”“运行环境”“输入/输出类型约束”“测试用例调用”等工程代码栏目；需要验证时给检查清单、判断标准或操作步骤。
9. 用户要求“机制/因果链/边界条件/反例检查”时，只解释当前问题真正相关的 2-5 个关键点；不要生成通用大纲、穷举模板或重复测试项。
10. 默认保持可读和收敛。除非用户明确要求长篇报告，最终回答应避免超过必要长度，避免重复段落、重复测试用例和机械套话。

【强制输出格式】：
你必须严格按照以下标签格式输出，严禁输出任何外层 JSON 括号：

<THOUGHT>
{{
  "profile_alignment": "画像对齐说明",
  "memory_retrieval": "记忆引用说明",
  "strategy": "生成策略"
}}
</THOUGHT>

<FINAL_ANSWER>
这里直接书写给用户的最终回答，支持 Markdown 表格、列表等长文本。
</FINAL_ANSWER>
"""
