# 文件：Agent/core/controller.py

import json
import re
from configs.settings import (
    DEBUG_MODE,
    DOMAIN_ALIASES,
    DOMAIN_KEYWORDS,
    GENERATION_PARAMS,
    PROFILE_INSTRUCTIONS,
    PROFILE_PARAMS,
    SUPPORTED_DOMAINS,
)
from configs.prompts import (
    INTENT_CLASSIFY_PROMPT, 
    QUERY_ENHANCE_PROMPT, 
    GENERATE_PROMPT_SYSTEM
)
from utils.quality import assess_sample_quality

class AgentController:
    """
    调度中心：负责意图识别、画像融合、检索增强及生成控制的全流程管理。
    """
    def __init__(self, llm_adapter, memory_store, profile_reflector):
        self.llm_adapter = llm_adapter
        self.memory_store = memory_store
        self.reflector = profile_reflector

        self.allowed_domains = list(SUPPORTED_DOMAINS)
        self.domain_aliases = dict(DOMAIN_ALIASES)
        self.domain_keywords = {domain: list(keywords) for domain, keywords in DOMAIN_KEYWORDS.items()}
        self.general_hardware_keywords = [
            "显示器", "高刷", "刷新率", "屏幕", "显卡", "电脑", "主机", "cpu",
            "gpu", "内存", "硬盘", "ssd", "键盘", "鼠标", "椅子", "座椅", "电竞椅",
            "办公椅", "预算装机", "装台"
        ]
        self.python_specific_keywords = [
            "python", "asyncio", "pip", "conda", "import", "django", "flask", "fastapi",
            "pandas", "numpy", "协程", "脚本", "函数", "class", "装饰器", "生成器",
            "爬虫", "报错", "异常", "代理池", "tracemalloc", "内存泄漏", "代码实现"
        ]
        self.followup_markers = [
            "还有", "别的", "这个", "那个", "上次", "刚才", "上一轮", "继续",
            "接着", "再说", "展开", "短点", "太长", "别废话", "直接说",
            "说人话", "重答", "按刚才", "具体点", "换种说法",
            "这里", "之前", "上面", "前面", "前一题", "上一题", "前一版", "沿用"
        ]

    def _keyword_hit(self, text, keyword):
        """关键词命中规则：英文/数字短词用词边界，中文短语用包含匹配。"""
        kw = str(keyword or "").lower().strip()
        if not kw:
            return False
        if re.fullmatch(r"[a-z0-9_./+-]+", kw):
            return re.search(rf"(?<![a-z0-9_]){re.escape(kw)}(?![a-z0-9_])", text) is not None
        return kw in text

    def _is_general_hardware_query(self, user_input):
        """硬件/外设/装机推荐属于通用生活，不因“刷新率/写代码”误入 Python。"""
        text = str(user_input or "").lower()
        has_hardware = any(self._keyword_hit(text, kw) for kw in self.general_hardware_keywords)
        if not has_hardware:
            return False
        strong_python_hits = [
            kw for kw in self.python_specific_keywords
            if kw != "python" and self._keyword_hit(text, kw)
        ]
        return not strong_python_hits

    def _is_context_dependent_query(self, user_input):
        """识别“还有别的吗/短点/这个怎么改”这类需要继承上一轮主题的短追问。"""
        text = str(user_input or "").strip()
        if not text:
            return False
        compact = re.sub(r"\s+", "", text)
        if len(compact) <= 42 and any(marker in compact for marker in self.followup_markers):
            return True
        if compact.startswith(("太长了", "别废话", "短点", "说人话")):
            return True
        return False

    def _is_feedback_rewrite_request(self, user_input):
        """识别只要求上一轮改短/重答的反馈，回溯上下文时应跳过它。"""
        compact = re.sub(r"\s+", "", str(user_input or ""))
        if not compact.startswith(("太长", "别废话", "短点", "说重点", "太啰嗦")):
            return False
        return any(marker in compact for marker in [
            "刚才", "上一轮", "上面", "原问题", "重答", "按", "只给",
            "直接给", "别解释", "说人话", "核心"
        ])

    def _infer_context_domain(self, session):
        """从短期会话中回溯最近一个明确专业领域，供省略追问继承。"""
        if not session or not hasattr(session, "history"):
            return None
        for item in reversed(session.history):
            if not isinstance(item, dict) or item.get("role") != "user":
                continue
            text = item.get("content", "")
            if self._is_feedback_rewrite_request(text):
                continue
            domain = self._keyword_domain_fallback(text)
            if domain != "General":
                return domain
            focus_text = self._extract_focus_text(text)
            if self._is_general_hardware_query(focus_text) or not self._is_context_dependent_query(text):
                return "General"
        return None

    def _previous_substantive_user_input(self, session):
        """短反馈/省略追问检索时使用上一条实质问题补全语义。"""
        if not session or not hasattr(session, "history"):
            return ""
        for item in reversed(session.history):
            if not isinstance(item, dict) or item.get("role") != "user":
                continue
            text = str(item.get("content", "")).strip()
            if not text:
                continue
            if self._is_feedback_rewrite_request(text):
                continue
            domain = self._keyword_domain_fallback(text)
            if domain != "General" or not self._is_context_dependent_query(text):
                return text
        return ""

    def _extract_focus_text(self, user_input):
        """抽取当前真正要处理的焦点，降低“噪点 + 正题”或“先不说这个”导致的领域串扰。"""
        text = str(user_input or "").strip()
        if not text:
            return text

        focus_markers = [
            "先不说这个",
            "先不管这个",
            "先不处理",
            "回到",
            "说回",
            "继续",
            "接着说",
            "对了",
            "哎，对了",
            "那",
        ]
        focus_text = text
        for marker in focus_markers:
            idx = focus_text.rfind(marker)
            if idx > 0:
                candidate = focus_text[idx + len(marker):].strip(" ，。,.、:：；;")
                if candidate:
                    focus_text = candidate
                    break
        return focus_text or text

    def _keyword_domain_fallback(self, user_input):
        """基于关键词的确定性领域兜底，用于修正 General 或非法 LLM 输出。"""
        focus_text = self._extract_focus_text(user_input)
        if self._is_general_hardware_query(focus_text):
            return "General"

        text = focus_text.lower()
        scores = {}
        for domain, keywords in self.domain_keywords.items():
            score = 0
            for kw in keywords:
                kw_lower = kw.lower()
                if self._keyword_hit(text, kw_lower):
                    score += 2 if len(kw_lower) > 2 else 1
            scores[domain] = score

        best_domain = max(scores, key=scores.get)
        return best_domain if scores[best_domain] > 0 else "General"

    def _normalize_domain(self, raw_domain, user_input, context_domain=None):
        """将 LLM 输出约束到预设领域，避免画像与记忆空间被幻觉标签污染。"""
        focus_text = self._extract_focus_text(user_input)
        fallback_domain = self._keyword_domain_fallback(focus_text)
        raw = str(raw_domain or "").strip()
        focus_domain = self._keyword_domain_fallback(focus_text)
        context_domain = context_domain if context_domain in self.allowed_domains else None

        if self._is_feedback_rewrite_request(user_input) and context_domain:
            return context_domain

        if self._is_general_hardware_query(focus_text):
            return "General"

        if focus_domain != "General":
            return focus_domain

        if (
            focus_domain == "General"
            and context_domain
            and context_domain != "General"
            and self._is_context_dependent_query(user_input)
        ):
            return context_domain

        if not raw or "调用模型" in raw:
            return focus_domain

        compact = re.sub(r"[\s\"'`，。,.、:：;；!！?？\[\]【】()（）<>《》]+", "", raw)

        # LLM 有时会返回“General、医学”或“General/Python”。只要焦点文本能判定专业领域，优先用焦点领域。
        if "general" in compact.lower() and focus_domain != "General":
            return focus_domain

        for domain in self.allowed_domains:
            if compact.lower() == domain.lower():
                if domain == "General" and focus_domain != "General":
                    return focus_domain
                if domain == "General" and context_domain and self._is_context_dependent_query(user_input):
                    return context_domain
                return domain

        raw_lower = compact.lower()
        for alias, domain in self.domain_aliases.items():
            if alias.lower() in raw_lower:
                if domain == "General" and focus_domain != "General":
                    return focus_domain
                if domain == "General" and context_domain and self._is_context_dependent_query(user_input):
                    return context_domain
                return domain

        return focus_domain or fallback_domain

    def classify_intent(self, user_input, session=None):
        """
        识别用户当前输入的所属领域（领域识别）
        """
        system_prompt = INTENT_CLASSIFY_PROMPT
        focus_text = self._extract_focus_text(user_input)
        context_domain = self._infer_context_domain(session) if self._is_context_dependent_query(user_input) else None
        user_prompt = (
            f"用户输入：{user_input}\n"
            f"当前焦点文本：{focus_text}\n"
            f"可继承的上一明确领域：{context_domain or '无'}"
        )
        
        domain = self.llm_adapter.generate(system_prompt, user_prompt)
        normalized_domain = self._normalize_domain(domain, user_input, context_domain=context_domain)
        if DEBUG_MODE and str(domain or "").strip() != normalized_domain:
            print(f"🧭 [领域修正] {str(domain or '').strip() or '空输出'} -> {normalized_domain}")
        return normalized_domain

    def get_active_profile(self, profile, current_domain):
        """
        [画像融合]：将全局基准与领域覆盖进行动态合并 
        """
        # 以全局画像作为基准
        active = profile.get("global_baseline", {}).copy()
        
        # 如果存在特定领域的画像覆盖，则进行替换
        domain_overrides = profile.get("domain_overrides", {}).get(current_domain, {})
        for attr, val in domain_overrides.items():
            if val != "default":
                active[attr] = val
        
        return active

    def build_enhanced_query(self, user_input, active_profile, current_domain):
        """
        [检索增强]：利用画像背景丰富检索词 
        """
        system_prompt = QUERY_ENHANCE_PROMPT
        user_prompt = f"""
        用户问题：{user_input}
        当前领域：{current_domain}
        用户背景：{json.dumps(active_profile, ensure_ascii=False)}
        """
        
        enhanced_query = self.llm_adapter.generate(system_prompt, user_prompt)
        # 降级处理：若增强失败，返回原始输入
        return enhanced_query.strip() if enhanced_query else user_input
    
    def _build_profile_instruction(self, active_profile):
        """核心翻译函数：将画像枚举值转化为模型指令"""
        instructions = []
        for dim, val in active_profile.items():
            # 只有当维度名和值都在配置中时才添加指令
            if dim in PROFILE_INSTRUCTIONS and val in PROFILE_INSTRUCTIONS[dim]:
                instr = PROFILE_INSTRUCTIONS[dim][val]
                instructions.append(f"[{dim}]: {instr}")
        return "\n".join(instructions) if instructions else "按默认风格回答。"

    def _generation_param(self, key, default):
        try:
            return int(GENERATION_PARAMS.get(key, default))
        except (TypeError, ValueError):
            return default

    def _clip_text(self, text, max_chars, keep_tail=False):
        text = str(text or "").strip()
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        if keep_tail and max_chars >= 80:
            head_len = max_chars // 2
            tail_len = max_chars - head_len - 18
            return f"{text[:head_len]}...[已截断]...{text[-tail_len:]}"
        return f"{text[:max_chars]}...[已截断]"

    def _strip_generated_meta_sections(self, answer):
        text = str(answer or "")
        for marker in ("\n#### 思考过程", "\n### 思考过程", "\n#### 画像对齐说明", "\n### 画像对齐说明"):
            idx = text.find(marker)
            if idx > 0:
                return text[:idx].strip()
        return text

    def _format_short_history_for_prompt(self, session):
        """只把裁剪后的近期历史发给生成模型，避免长回答自我污染。"""
        if not session or not getattr(session, "history", None):
            return "无"

        max_turns = self._generation_param("prompt_history_turns", 6)
        max_total_chars = self._generation_param("prompt_history_max_chars", 4500)
        max_user_chars = self._generation_param("prompt_user_max_chars", 700)
        max_assistant_chars = self._generation_param("prompt_assistant_max_chars", 520)

        items = session.history[-max_turns * 2:]
        lines = []
        for item in items:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "unknown"))
            content = item.get("content", "")
            if role.lower() == "assistant":
                content = self._strip_generated_meta_sections(content)
                content = self._clip_text(content, max_assistant_chars)
            else:
                content = self._clip_text(content, max_user_chars, keep_tail=True)
            lines.append(f"{role}: {content}")

        if not lines:
            return "无"

        kept = []
        total = 0
        for line in reversed(lines):
            projected = total + len(line) + 1
            if projected > max_total_chars and kept:
                break
            kept.append(line)
            total = projected

        kept.reverse()
        prefix = "【较早历史已省略】\n" if len(kept) < len(lines) else ""
        return prefix + "\n".join(kept)

    def _clip_dialogues_for_reflection(self, dialogues):
        """反思看原始偏好信号即可，助手长回答只保留摘要片段。"""
        user_limit = self._generation_param("reflection_user_max_chars", 900)
        assistant_limit = self._generation_param("reflection_assistant_max_chars", 700)
        clipped = []
        for item in dialogues:
            if not isinstance(item, dict):
                continue
            role = item.get("role", "unknown")
            content = item.get("content", "")
            if str(role).lower() == "assistant":
                content = self._strip_generated_meta_sections(content)
                content = self._clip_text(content, assistant_limit)
            else:
                content = self._clip_text(content, user_limit, keep_tail=True)
            clipped.append({"role": role, "content": content})
        return clipped

    def _needs_quality_retry(self, quality_meta):
        flags = quality_meta.get("quality_flags", []) if isinstance(quality_meta, dict) else []
        return any(flag.startswith("off_topic:") or flag.startswith("template:") for flag in flags)

    def build_system_prompt(self, active_profile, episodic_events, current_domain):
        """
        构造最终生成的系统提示词
        """
        # 将检索到的记忆列表转换为带索引的字符串
        memory_str = ""
        if episodic_events:
            for i, mem in enumerate(episodic_events):
                memory_str += f"[{i}] {mem}\n"
        else:
            memory_str = "尚无相关的历史记忆。"

        profile_directives = self._build_profile_instruction(active_profile)

        # 填充生成模板
        return GENERATE_PROMPT_SYSTEM.format(
            active_profile=json.dumps(active_profile, ensure_ascii=False, indent=2),
            profile_directives=profile_directives,
            episodic_events=memory_str,
            current_domain=current_domain
        )

    def process_cycle(self, user_input, session, current_user, current_profile):
        """
        执行完整的一轮交互调度循环
        """
        # 1. 意图识别
        current_domain = self.classify_intent(user_input, session=session)
        
        # 2. 动态画像合成
        active_profile = self.get_active_profile(current_profile, current_domain)
        current_turn_count = session.get_turn_count() + 1
        
        # 3. 构造增强检索词并执行向量搜索
        retrieval_input = user_input
        if self._is_context_dependent_query(user_input):
            previous_question = self._previous_substantive_user_input(session)
            if previous_question:
                retrieval_input = f"上一轮用户问题：{previous_question}\n本轮追问/反馈：{user_input}"
        enhanced_query = self.build_enhanced_query(retrieval_input, active_profile, current_domain)
        retrieved_memories = self.memory_store.search(
            enhanced_query,
            user_id=current_user,
            current_domain=current_domain,
            current_total_turns=current_turn_count
        )
        
        # 4. 构造决策提示词
        system_prompt = self.build_system_prompt(active_profile, retrieved_memories, current_domain)
        
        # 组装用户侧输入（拼接短期对话历史）
        user_prompt = (
            f"【短期对话记录】\n{self._format_short_history_for_prompt(session)}"
            f"\n\n【当前问题】\n{user_input}"
        )
        
        # 5. 调用大模型生成结构化结果
        raw_response = self.llm_adapter.generate(system_prompt, user_prompt)

        from utils.json_parser import JSONParser
        parsed_res = JSONParser.parse_dual_tags(raw_response)
        
        thought = parsed_res.get("thought", {})
        final_answer = parsed_res.get("final_answer", "")

        quality_probe = assess_sample_quality(
            retrieval_input,
            final_answer,
            domain=current_domain
        )
        if self._needs_quality_retry(quality_probe):
            if DEBUG_MODE:
                print(f"🧯 [质量纠偏] {quality_probe['quality_flags']}，禁用长期记忆重试当前问题。")
            retry_system_prompt = self.build_system_prompt(active_profile, [], current_domain)
            retry_system_prompt += (
                "\n\n【本轮纠偏】上一版回答疑似被历史记忆或模板带偏。"
                "请只回答【当前问题】和短期对话中直接指向的上一轮问题，忽略所有长期历史记忆。"
                "如果当前领域不是 Python 或网络工程，且用户未明确要求代码，严禁输出代码块、代码实现、运行环境、输入/输出类型约束、测试用例调用。"
                "请用当前领域的自然交付物收敛回答，避免复制通用大纲和重复段落。"
            )
            retry_raw_response = self.llm_adapter.generate(retry_system_prompt, user_prompt, temperature=0.4)
            retry_parsed = JSONParser.parse_dual_tags(retry_raw_response)
            retry_answer = retry_parsed.get("final_answer", "")
            retry_quality = assess_sample_quality(
                retrieval_input,
                retry_answer,
                domain=current_domain
            )
            if retry_answer and not self._needs_quality_retry(retry_quality):
                raw_response = retry_raw_response
                parsed_res = retry_parsed
                thought = parsed_res.get("thought", {})
                final_answer = retry_answer
                retrieved_memories = []
                system_prompt = retry_system_prompt

        updated_profile = current_profile
        energy_trace = {}
        
        # 打印调试信息
        if DEBUG_MODE:
            print(f"\n🔍 领域识别: {current_domain}")
            print(f"🧠 画像注入: {list(active_profile.values())}")
            print(f"🔹 决策推理: {thought.get('strategy', 'N/A')}")

        # 在 process_cycle 函数末尾增加反思逻辑
        reflect_interval = PROFILE_PARAMS.get("reflect_interval", 5)

        if current_turn_count > 0 and current_turn_count % reflect_interval == 0:
            print(f"\n⏳ [系统] 检测到交互已达 {current_turn_count} 轮，触发画像反思...")

            # 注意：由于会话记录还没写入，这里需要手动把当前问答临时拼进去。
            # 简化处理：让反思器多看一轮对话。
            temp_dialogue = session.get_recent_dialogues(k=reflect_interval - 1)
            temp_dialogue.append({"role": "user", "content": user_input})
            temp_dialogue.append({"role": "assistant", "content": final_answer})
            temp_dialogue = self._clip_dialogues_for_reflection(temp_dialogue)

            reflection_domains = self._recent_reflection_domains(temp_dialogue, current_domain)
            for domain_idx, reflection_domain in enumerate(reflection_domains):
                if hasattr(self.memory_store, "get_reflection_context"):
                    reflection_memories = self.memory_store.get_reflection_context(
                        user_id=current_user,
                        current_domain=reflection_domain,
                        current_total_turns=current_turn_count
                    )
                else:
                    reflection_memories = retrieved_memories

                reflect_result = self.reflector.update_profile(
                    current_profile=updated_profile,
                    recent_dialogues=temp_dialogue, # 使用包含了当前轮次的临时对话
                    retrieved_memories=reflection_memories,
                    current_domain=reflection_domain,
                    allow_lifestyle_update=(domain_idx == 0),
                )

                if isinstance(reflect_result, tuple):
                    updated_profile, domain_energy = reflect_result
                    energy_trace.update(domain_energy)
                else:
                    updated_profile = reflect_result

            

        return {
            "final_answer": final_answer,
            "raw_response": raw_response,
            "thought": thought,
            "domain": current_domain,
            "retrieved": retrieved_memories,
            "active_profile": active_profile,
            "system_prompt": system_prompt,
            "updated_profile": updated_profile,
            "energy_trace": energy_trace
        }

    def _recent_reflection_domains(self, recent_dialogues, current_domain):
        """画像反思不只看当前轮，避免专业域刚好落在 General/短反馈轮时被错过。"""
        domains = []

        def add_domain(domain):
            if domain in self.allowed_domains and domain not in domains:
                domains.append(domain)

        add_domain(current_domain or "General")
        for item in recent_dialogues:
            if not isinstance(item, dict) or item.get("role") != "user":
                continue
            domain = self._keyword_domain_fallback(item.get("content", ""))
            if domain != "General":
                add_domain(domain)

        # 有专业域证据时由专业域反思同时更新全局风格，避免同一窗口重复投票。
        if any(domain != "General" for domain in domains):
            domains = [domain for domain in domains if domain != "General"]
        elif not domains:
            domains.append("General")
        return domains
    
