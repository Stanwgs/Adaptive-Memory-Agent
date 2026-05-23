# 文件：Agent/core/profile/reflector.py

import json
import re
from configs.settings import (
    PROFILE_PARAMS,
    DEBUG_MODE,
    PROFILE_INSTRUCTIONS,
    PROFILE_DIMENSIONS,
    PROFILE_REFLECTION_EXAMPLES,
)
from configs.prompts import (
    REFLECT_PROMPT_SYSTEM,
    REFLECT_PROMPT_USER,
    PROFILE_ENUMS,
    PROFILE_VALUE_NORMALIZATION
)

class ProfileReflector:
    """
    画像反思器：利用 LLM 分析对话与记忆，通过置信度加权投票系统演进用户画像。
    """
    def __init__(self, llm_adapter):
        self.llm_client = llm_adapter 
        self.threshold = PROFILE_PARAMS.get("vote_threshold", 1.5)
        self.min_consistent_votes = PROFILE_PARAMS.get("min_consistent_votes", 2)
        self.buffer_size = PROFILE_PARAMS.get("buffer_size", 5)
        self.professional_dims = set(PROFILE_DIMENSIONS["professional"])
        self.lifestyle_dims = set(PROFILE_DIMENSIONS["lifestyle"])
        # 这些字段在上一轮实验中最容易被“任务格式”误固化为长期人格。
        self.collapse_prone_attrs = {
            "affective_support",
            "initiative_level",
            "correction_style",
            "default_detail",
            "presentation_structure",
            "social_presence",
            "ambiguity_strategy",
            "task_orientation",
            "risk_posture",
        }
        self.default_like_values = {
            "solution_first",
            "responsive",
            "direct_correction",
            "brief",
            "stepwise",
            "natural",
            "state_assumptions",
            "practical",
            "quick_check",
            "balanced",
            "solve_decide",
        }
        self.lifestyle_stability_markers = [
            "以后", "以后都", "每次", "默认", "长期", "总是", "回答时", "你回答",
            "别再", "如果我", "我一般", "我喜欢", "我希望", "我想要", "我不喜欢",
            "偏好", "习惯", "请尽量", "这类问题", "这类回答", "回答里", "回答请",
            "请用", "请按", "别太", "不要太", "可以完整", "可以多", "能不能"
        ]

        # 语义对齐映射统一来自 PROFILE_VALUE_NORMALIZATION。
        # 这里只做模型输出归一化，不维护第二套画像枚举。
        self.ALIGNMENT_MAP = {
            attr: dict(value_map)
            for attr, value_map in PROFILE_VALUE_NORMALIZATION.items()
        }

        # LLM 偶尔会把“合法枚举值”放到错误维度。这里只纠正确定性强的跨轴错误。
        self.CROSS_AXIS_REDIRECTS = {
            ("task_orientation", "explanation_first"): ("output_mode", "explanation_first"),
            ("task_orientation", "steps_first"): ("output_mode", "steps_first"),
            ("task_orientation", "artifact_first"): ("output_mode", "artifact_first"),
            ("task_orientation", "code_first"): ("output_mode", "code_first"),
            ("task_orientation", "code_only"): ("output_mode", "code_first"),
            ("task_orientation", "code"): ("output_mode", "code_first"),
            ("task_orientation", "codeonly"): ("output_mode", "code_first"),
            ("output_mode", "learn_understand"): ("task_orientation", "learn_understand"),
            ("output_mode", "solve_decide"): ("task_orientation", "solve_decide"),
            ("output_mode", "debug_diagnose"): ("task_orientation", "debug_diagnose"),
            ("output_mode", "create_deliver"): ("task_orientation", "create_deliver"),
            ("output_mode", "concept_learning"): ("task_orientation", "learn_understand"),
            ("output_mode", "practical_solution"): ("task_orientation", "solve_decide"),
            ("output_mode", "diagnostic_debugging"): ("task_orientation", "debug_diagnose"),
            ("output_mode", "artifact_creation"): ("task_orientation", "create_deliver"),
            ("output_mode", "decision_support"): ("task_orientation", "solve_decide"),
            ("output_mode", "research_synthesis"): ("task_orientation", "learn_understand"),
            ("output_mode", "debug"): ("task_orientation", "debug_diagnose"),
            ("output_mode", "troubleshooting"): ("task_orientation", "debug_diagnose"),

            ("default_detail", "overview"): ("explanation_depth", "overview"),
            ("default_detail", "working_detail"): ("explanation_depth", "working_detail"),
            ("default_detail", "deep_mechanism"): ("explanation_depth", "deep_dive"),
            ("default_detail", "frontier_context"): ("explanation_depth", "deep_dive"),
            ("default_detail", "deep"): ("explanation_depth", "deep_dive"),
            ("default_detail", "frontier"): ("explanation_depth", "deep_dive"),
            ("explanation_depth", "brief"): ("default_detail", "brief"),
            ("explanation_depth", "balanced"): ("default_detail", "balanced"),
            ("explanation_depth", "elaborated"): ("default_detail", "elaborated"),
            ("explanation_depth", "brief"): ("default_detail", "brief"),
            ("explanation_depth", "balanced"): ("default_detail", "balanced"),
            ("explanation_depth", "elaborated"): ("default_detail", "elaborated"),
            ("explanation_depth", "concise"): ("default_detail", "brief"),

            ("evidence_standard", "quick_check"): ("verification_rigor", "quick_check"),
            ("evidence_standard", "reasoned_validation"): ("verification_rigor", "reasoned_validation"),
            ("evidence_standard", "test_or_calculate"): ("verification_rigor", "test_or_calculate"),
            ("evidence_standard", "citation_audit"): ("verification_rigor", "citation_audit"),
            ("evidence_standard", "test"): ("verification_rigor", "test_or_calculate"),
            ("evidence_standard", "audit"): ("verification_rigor", "citation_audit"),
            ("verification_rigor", "rigorous"): ("evidence_standard", "rigorous"),
            ("verification_rigor", "intuitive"): ("evidence_standard", "intuitive"),
            ("verification_rigor", "practical"): ("evidence_standard", "practical"),
            ("verification_rigor", "source_backed"): ("evidence_standard", "rigorous"),
            ("verification_rigor", "formal_rigorous"): ("evidence_standard", "rigorous"),
            ("verification_rigor", "citation"): ("evidence_standard", "rigorous"),

            ("presentation_structure", "code_only"): ("output_mode", "code_first"),
            ("presentation_structure", "code_first"): ("output_mode", "code_first"),
            ("presentation_structure", "explanation_first"): ("output_mode", "explanation_first"),
        }

        # 纠正模型偶发输出的非标准维度名，避免污染当前画像结构。
        self.LEGACY_ATTR_REDIRECTS = {
            ("goal_orientation", "action_driven"): ("task_orientation", "solve_decide"),
            ("goal_orientation", "knowledge_driven"): ("task_orientation", "learn_understand"),
            ("cognitive_style", "structured_analytical"): ("presentation_structure", "structured_markdown"),
            ("cognitive_style", "analytical"): ("presentation_structure", "structured_markdown"),
            ("cognitive_style", "code_only"): ("output_mode", "code_first"),
            ("information_density", "low"): ("default_detail", "brief"),
            ("information_density", "medium"): ("default_detail", "balanced"),
            ("information_density", "high"): ("default_detail", "elaborated"),
            ("verbosity_level", "strictly_functional"): ("social_presence", "minimal"),
            ("verbosity_level", "balanced"): ("social_presence", "natural"),
            ("verbosity_level", "chatty"): ("social_presence", "expressive"),
        }

    def _align_trait_value(self, attr, value):
        """按维度归一化枚举值，避免跨轴把同一个词映射错。"""
        raw = str(value or "").strip()
        if raw in PROFILE_ENUMS.get(attr, []):
            return raw
        return self.ALIGNMENT_MAP.get(attr, {}).get(raw.lower(), raw)

    def _redirect_trait_axis(self, attr, value):
        """纠正明确的跨轴错误和旧维度输出。"""
        legacy_redirect = self.LEGACY_ATTR_REDIRECTS.get((attr, value))
        if legacy_redirect:
            return legacy_redirect
        return self.CROSS_AXIS_REDIRECTS.get((attr, value), (attr, value))

    def _resolve_trait_location(self, attr, current_domain):
        """按维度定义决定写入全局基线还是领域覆盖。"""
        if attr in self.lifestyle_dims:
            return "global_baseline", "global"
        if attr in self.professional_dims:
            if not current_domain or current_domain == "General":
                return None, None
            return "domain_overrides", current_domain
        return None, None

    def _confidence_weighted_voting(self, profile, category_key, attr_name, new_val, confidence):
        """
        [核心创新逻辑]：基于能量累积的画像固化算法
        """
        buffer = profile.setdefault("voter_buffer", {})
        vote_key = f"{category_key}.{attr_name}"
        confidence = max(0.0, min(float(confidence), 1.0))
        
        # 1. 存入带置信度的选票
        votes = buffer.setdefault(vote_key, [])
        votes.append({"val": new_val, "conf": confidence})
        
        # 2. 维持滑动窗口长度
        if len(votes) > self.buffer_size:
            votes.pop(0)
            
        # 3. 计算各候选判定值的累积能量 
        energy_map = {}
        count_map = {}
        for v in votes:
            energy_map[v['val']] = energy_map.get(v['val'], 0.0) + v['conf']
            count_map[v['val']] = count_map.get(v['val'], 0) + 1
        
        # 4. 寻找能量最高的值
        best_val = max(energy_map, key=energy_map.get)
        current_energy = energy_map[best_val]
        current_count = count_map[best_val]

        # 5. 判定：必须同时满足能量阈值和重复证据数，避免单次高置信误固化
        can_commit = (
            current_energy >= self.threshold
            and current_count >= self.min_consistent_votes
            and best_val != "default"
        )
        stable_val = best_val if can_commit else None
        return stable_val, current_energy, energy_map

    def _normalize_trait_vote(self, raw_vote, fallback_confidence=0.5):
        """支持简写投票格式，并确保每个维度使用独立置信度。"""
        if isinstance(raw_vote, dict):
            raw_value = raw_vote.get("value", "default")
            raw_confidence = raw_vote.get("confidence", fallback_confidence)
            raw_evidence = raw_vote.get("evidence", [])
            source = raw_vote.get("source", "llm")
        else:
            raw_value = raw_vote
            # 旧格式没有维度级置信度，降低权重以避免画像漂移。
            raw_confidence = min(fallback_confidence, 0.5)
            raw_evidence = []
            source = "legacy"

        value = str(raw_value).lower().strip()
        try:
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            confidence = 0.5

        confidence = max(0.0, min(confidence, 1.0))
        if value == "default":
            confidence = min(confidence, 0.4)

        if isinstance(raw_evidence, str):
            evidence = [raw_evidence]
        elif isinstance(raw_evidence, list):
            evidence = [str(item).strip() for item in raw_evidence if str(item).strip()]
        else:
            evidence = []
        return value, confidence, evidence, source

    def _add_rule_vote(self, target, bucket, attr, value, confidence, evidence=None):
        """加入确定性画像候选；只接受合法枚举并保留更高置信的同维度证据。"""
        value = self._align_trait_value(attr, value)
        if attr not in PROFILE_ENUMS or value not in PROFILE_ENUMS[attr]:
            return
        traits = target.setdefault(bucket, {})
        old = traits.get(attr)
        old_conf = 0.0
        if isinstance(old, dict):
            try:
                old_conf = float(old.get("confidence", 0.0))
            except (TypeError, ValueError):
                old_conf = 0.0
        if old is None or confidence >= old_conf:
            traits[attr] = {
                "value": value,
                "confidence": confidence,
                "evidence": evidence or [],
                "source": "rule",
            }

    def _has_any(self, text, keywords):
        return any(keyword in text for keyword in keywords)

    def _count_hits(self, text, keywords):
        return sum(1 for keyword in keywords if keyword in text)

    def _stable_lifestyle_signal(self, compact_text, keywords):
        """生活向画像需要稳定偏好证据，避免把单轮任务格式固化为人格。"""
        if not self._has_any(compact_text, keywords):
            return False
        if self._has_any(compact_text, self.lifestyle_stability_markers):
            return True
        return self._count_hits(compact_text, keywords) >= 2

    def _build_evidence_corpus(self, recent_dialogues, retrieved_memories):
        user_text = "\n".join(
            str(item.get("content", ""))
            for item in recent_dialogues
            if isinstance(item, dict) and item.get("role") == "user"
        )
        memory_text = "\n".join(str(mem) for mem in (retrieved_memories or []))
        return re.sub(r"\s+", "", f"{user_text}\n{memory_text}").lower()

    def _evidence_supported(self, evidence_items, evidence_corpus):
        if not evidence_items:
            return False
        for item in evidence_items:
            compact = re.sub(r"\s+", "", str(item or "")).lower()
            if compact and compact in evidence_corpus:
                return True
            # LLM 有时会摘取短句片段；短片段至少要有 6 个字符，避免“代码/步骤”泛化命中。
            if len(compact) >= 6 and compact[:24] in evidence_corpus:
                return True
        return False

    def _gate_trait_confidence(self, attr, value, confidence, evidence, source,
                               trait_type, evidence_corpus):
        """对 LLM 画像候选做证据门控；规则候选已经来自显式关键词，不在这里削弱。"""
        if source == "rule":
            return confidence

        supported = self._evidence_supported(evidence, evidence_corpus)
        if not supported and confidence > 0.49:
            confidence = 0.49

        if attr in self.collapse_prone_attrs and not supported:
            confidence = min(confidence, 0.45)

        if value in self.default_like_values and not supported:
            confidence = min(confidence, 0.45)

        # 生活向必须来自稳定偏好证据；没有 evidence 的 LLM 猜测无法进入固化阈值。
        if trait_type == "lifestyle_traits" and not supported:
            confidence = min(confidence, 0.45)

        return max(0.0, min(confidence, 1.0))

    def _format_reflection_examples(self):
        """把高混淆 few-shot 样例压缩成 prompt 片段，避免定义层过长。"""
        chunks = []
        for idx, item in enumerate(PROFILE_REFLECTION_EXAMPLES, 1):
            chunks.append(
                f"{idx}. {item['case']}\n"
                f"   用户信号：{item['signal']}\n"
                f"   应判定：{item['correct']}\n"
                f"   避免：{item['avoid']}\n"
                f"   理由：{item['reason']}"
            )
        return "\n".join(chunks)

    def _rule_based_trait_votes(self, recent_dialogues, retrieved_memories, current_domain,
                                include_lifestyle=True):
        """用显性用户话语生成低幻觉画像候选，防止 LLM 反思漏掉专业域。"""
        user_text = "\n".join(
            str(item.get("content", ""))
            for item in recent_dialogues
            if isinstance(item, dict) and item.get("role") == "user"
        )
        memory_text = "\n".join(str(mem) for mem in (retrieved_memories or []))
        evidence_text = f"{user_text}\n{memory_text}"
        compact = re.sub(r"\s+", "", evidence_text).lower()
        votes = {"lifestyle_traits": {}, "professional_traits": {}}

        if include_lifestyle:
            # 生活向只从用户对“默认交流方式”的显性要求中投票，避免被专业任务格式污染。
            formal_markers = ["正式", "规范表达", "书面", "礼貌克制", "严谨一点", "正式克制", "语气正式", "正式但别太冷"]
            neutral_markers = ["中性专业", "客观", "不用太热络", "正常专业", "直接说事", "工程化", "专业的语气"]
            casual_markers = ["自然一点", "别太正式", "语气放松", "像朋友", "像日常交流", "别像报告", "像正常聊天", "轻松"]
            empathy_markers = ["先接一下情绪", "先接一下我的担心", "先接一下担心", "先理解", "被听懂", "有点焦虑", "有点烦", "压力", "担心"]
            calm_markers = ["别吓我", "冷静分析", "稳一点", "平稳", "平稳说明", "不要制造焦虑", "别造成焦虑", "不想被夸张安慰"]
            solution_markers = ["先解决问题", "先给办法", "情绪部分略过", "先别安慰", "别安慰太多", "直接说怎么解决"]
            candid_markers = ["坦诚点", "该指出问题", "坦诚指出", "直接说我哪里", "可以直接指出", "别太客气"]
            proactive_markers = [
                "主动补充", "主动补遗漏", "补遗漏", "补遗漏点", "主动补遗漏点",
                "下一步", "可能漏掉", "别漏", "后续怎么做", "更好的路径",
                "受众误解点", "主动补", "补边界"
            ]
            collaborative_markers = [
                "一起判断", "一起选", "一起筛", "我们一起", "我来决定", "我再决定",
                "列选项", "列几个选项", "列几个方向", "共同", "让我选"
            ]
            responsive_markers = ["只回答我问", "别延伸", "别扩展", "聚焦当前", "额外建议先不用", "到这里就行"]
            direct_markers = [
                "不对就直接说", "直接纠正", "先指出我哪里错", "明确纠正",
                "不用绕", "直接指出", "不用委婉", "哪里明显错"
            ]
            guided_markers = ["带我推", "引导我", "一步步提示", "自己想明白", "关键问题", "带我一步步推"]
            gentle_markers = ["委婉", "别太硬", "温和", "温和提醒", "替代表述", "不要直接否定", "建议的方式"]
            brevity_markers = ["太长", "短点", "短一点", "别废话", "说重点", "省流", "压缩", "三句话以内", "只说重点", "先给结论"]
            balanced_detail_markers = ["正常展开", "不要太短也不要太长", "稍微补点理由", "必要解释", "保留必要理由"]
            elaborated_markers = [
                "完整一点", "多展开", "更全面", "背景和例子", "背景", "例子",
                "边界都说清", "来龙去脉", "替代方案", "可替代方案", "充分展开"
            ]
            stable = lambda keywords: self._stable_lifestyle_signal(compact, keywords)

            if stable(formal_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "communication_register", "formal_respectful", 0.82)
            elif stable(neutral_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "communication_register", "neutral_professional", 0.80)
            elif stable(casual_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "communication_register", "casual_friendly", 0.82)

            if stable(empathy_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "affective_support", "empathy_first", 0.80)
            elif stable(calm_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "affective_support", "calm_reassurance", 0.80)
            elif stable(solution_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "affective_support", "solution_first", 0.78)
            elif stable(candid_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "affective_support", "candid_coaching", 0.76)

            if stable(proactive_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "initiative_level", "proactive", 0.80)
            elif stable(collaborative_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "initiative_level", "collaborative", 0.80)
            elif stable(responsive_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "initiative_level", "responsive", 0.80)

            if stable(direct_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "correction_style", "direct_correction", 0.80)
            elif stable(guided_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "correction_style", "guided_discovery", 0.78)
            elif stable(gentle_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "correction_style", "gentle_suggestion", 0.78)

            if stable(brevity_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "default_detail", "brief", 0.82)
            elif stable(balanced_detail_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "default_detail", "balanced", 0.74)
            elif stable(elaborated_markers):
                self._add_rule_vote(votes, "lifestyle_traits", "default_detail", "elaborated", 0.78)

            if stable(["自然段", "不用复杂格式", "连贯说明", "普通段落", "少用多级列表", "少用复杂标题"]):
                self._add_rule_vote(votes, "lifestyle_traits", "presentation_structure", "plain_narrative", 0.76)
            elif stable(["表格", "对比表", "参数表", "优缺点用表", "表格对比", "用表格", "对比时用表"]):
                self._add_rule_vote(votes, "lifestyle_traits", "presentation_structure", "tables_when_useful", 0.76)
            elif stable(["markdown", "标题分块", "分块", "结构化", "分点", "小标题"]):
                self._add_rule_vote(votes, "lifestyle_traits", "presentation_structure", "structured_markdown", 0.74)
            elif stable(["按步骤", "流程版", "先做什么", "步骤清单", "别跳步"]):
                self._add_rule_vote(votes, "lifestyle_traits", "presentation_structure", "stepwise", 0.74)

            if stable(["少寒暄", "直接进入主题", "别加聊天", "压低存在感"]):
                self._add_rule_vote(votes, "lifestyle_traits", "social_presence", "minimal", 0.78)
            elif stable(["正常交流", "语气自然", "别太机械", "平常说话", "自然交流", "别太冷", "正式但别太冷"]):
                self._add_rule_vote(votes, "lifestyle_traits", "social_presence", "natural", 0.72)
            elif stable(["交流感", "热情点", "一起想办法", "互动感", "更有风格", "别像模板", "有灵感", "创意", "审美"]):
                self._add_rule_vote(votes, "lifestyle_traits", "social_presence", "expressive", 0.76)

        if not current_domain or current_domain == "General":
            return votes

        if current_domain == "Python":
            code_only_markers = ["只给核心代码", "只给代码", "只给实现", "别解释", "直接给代码"]
            code_first_markers = ["给代码", "代码", "最小示例", "实现"]
            debug_markers = ["报错", "异常", "排查", "定位", "内存泄漏", "tracemalloc", "失败", "重试", "超时"]
            advanced_markers = ["asyncio", "协程", "并发", "代理池", "tracemalloc", "内存泄漏", "重试退避"]
            expert_markers = ["架构", "性能", "压测", "可观测", "幂等", "灰度", "sdk", "protocol", "泛型"]
            rigorous_markers = ["依据", "严格", "复杂度", "边界", "约束", "权衡"]
            test_markers = ["测试", "pytest", "复现", "验证脚本", "用例", "算一下"]
            assumption_markers = ["假设", "前提", "按常见情况"]
            branch_markers = ["分场景", "不同情况", "如果", "分别"]
            conservative_markers = ["稳妥", "回滚", "幂等", "安全", "低风险"]
            experimental_markers = ["激进", "探索", "高上限", "实验性"]

            if self._has_any(compact, code_only_markers):
                self._add_rule_vote(votes, "professional_traits", "output_mode", "code_first", 0.88)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "overview", 0.76)
            elif self._has_any(compact, code_first_markers):
                self._add_rule_vote(votes, "professional_traits", "output_mode", "code_first", 0.80)

            if self._has_any(compact, debug_markers):
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "debug_diagnose", 0.82)
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "test_or_calculate", 0.78)
            elif self._has_any(compact, ["写", "实现", "示例", "封装", "类"]):
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "create_deliver", 0.76)
            elif self._has_any(compact, ["怎么", "如何", "方案"]):
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "solve_decide", 0.76)

            if self._count_hits(compact, advanced_markers + expert_markers) >= 3:
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "expert", 0.82)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "deep_dive", 0.72)
            elif self._count_hits(compact, advanced_markers) >= 2:
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "intermediate", 0.76)
            elif self._has_any(compact, ["新手", "刚学", "看不懂", "基础"]):
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "novice", 0.80)

            if self._has_any(compact, rigorous_markers):
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "rigorous", 0.74)
            elif self._has_any(compact, ["实践", "工程里", "项目里", "实际怎么"]):
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "practical", 0.72)
            elif self._has_any(compact, ["说人话", "类比", "直观", "小白能懂"]):
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "intuitive", 0.70)

            if self._has_any(compact, test_markers):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "test_or_calculate", 0.82)
            elif self._has_any(compact, ["反例", "站得住", "推理有没有漏洞"]):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "reasoned_validation", 0.74)
            elif self._has_any(compact, ["快速判断", "sanity", "轻量自检"]):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "quick_check", 0.70)

            if self._has_any(compact, branch_markers):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "branch_scenarios", 0.74)
            elif self._has_any(compact, assumption_markers):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "state_assumptions", 0.72)
            elif self._has_any(compact, ["先问", "澄清", "信息不够"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "ask_clarifying", 0.72)

            if self._has_any(compact, experimental_markers):
                self._add_rule_vote(votes, "professional_traits", "risk_posture", "experimental_options", 0.74)
            elif self._has_any(compact, conservative_markers):
                self._add_rule_vote(votes, "professional_traits", "risk_posture", "conservative_safe", 0.76)
            elif self._has_any(compact, ["折中", "平衡", "取舍"]):
                self._add_rule_vote(votes, "professional_traits", "risk_posture", "balanced", 0.72)

        elif current_domain == "医学":
            basic_markers = ["普通人", "说人话", "日常", "别讲机制", "别太专业", "少术语"]
            symptom_markers = ["头痛", "心慌", "鼻炎", "过敏", "感冒", "胃不舒服", "就医", "危险信号"]
            expert_markers = ["指南", "证据等级", "鉴别诊断", "机制", "病理", "研究设计", "统计", "敏感性", "特异性"]
            rigorous_markers = ["依据", "指南", "证据", "标准", "适用范围", "不确定性", "事实", "推断"]
            if self._has_any(compact, basic_markers) or self._has_any(compact, symptom_markers):
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "novice", 0.84)
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "solve_decide", 0.78)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "overview", 0.78)
                self._add_rule_vote(votes, "professional_traits", "risk_posture", "conservative_safe", 0.80)
            elif self._count_hits(compact, expert_markers) >= 2:
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "expert", 0.78)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "deep_dive", 0.76)
            elif self._has_any(compact, ["机制", "原理", "为什么"]):
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "intermediate", 0.70)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "working_detail", 0.72)

            if self._has_any(compact, rigorous_markers):
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "rigorous", 0.82)
            elif self._has_any(compact, ["生活建议", "日常处理", "实际怎么"]):
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "practical", 0.70)

            if self._has_any(compact, ["来源", "文献", "指南依据", "证据强弱", "证据等级"]):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "citation_audit", 0.84)
            elif self._has_any(compact, ["反例", "边界", "不确定", "别说死", "验证"]):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "reasoned_validation", 0.76)

            if self._has_any(compact, ["分情况", "分场景", "不同人群", "高危", "中危", "低危"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "branch_scenarios", 0.78)
            elif self._has_any(compact, ["先问", "澄清", "还缺什么信息"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "ask_clarifying", 0.74)
            elif self._has_any(compact, ["假设", "前提"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "state_assumptions", 0.70)
            if self._has_any(compact, ["分点", "步骤", "先排查"]):
                self._add_rule_vote(votes, "professional_traits", "output_mode", "steps_first", 0.76)

        elif current_domain == "健身":
            plan_markers = ["四练", "增肌", "计划", "组数", "次数", "重量", "递增", "蛋白"]
            if self._has_any(compact, plan_markers):
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "intermediate", 0.78)
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "solve_decide", 0.82)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "working_detail", 0.76)
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "practical", 0.76)
                self._add_rule_vote(votes, "professional_traits", "output_mode", "steps_first", 0.78)
            if self._has_any(compact, ["rpe", "rir", "周期", "疲劳管理", "平台期", "动作技术"]):
                self._add_rule_vote(votes, "professional_traits", "domain_expertise", "expert", 0.78)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "deep_dive", 0.72)
            if self._has_any(compact, ["保守", "疼痛", "伤", "停止条件", "风险"]):
                self._add_rule_vote(votes, "professional_traits", "risk_posture", "conservative_safe", 0.80)
            elif self._has_any(compact, ["折中", "平衡", "兼顾"]):
                self._add_rule_vote(votes, "professional_traits", "risk_posture", "balanced", 0.72)
            if self._has_any(compact, ["分情况", "训练日", "睡眠差", "状态好", "状态差"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "branch_scenarios", 0.74)
            if self._has_any(compact, ["验证", "判断标准", "自查", "反例"]):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "reasoned_validation", 0.74)

        elif current_domain == "摄影":
            beginner_markers = ["刚接触", "新手", "小白", "不懂", "总混", "入门"]
            photo_markers = [
                "光圈", "快门", "iso", "构图", "相机", "镜头", "曝光",
                "白平衡", "焦距", "对焦", "虚化", "景深", "后期", "调色"
            ]
            if self._has_any(compact, photo_markers):
                if self._has_any(compact, beginner_markers):
                    self._add_rule_vote(votes, "professional_traits", "domain_expertise", "novice", 0.82)
                    self._add_rule_vote(votes, "professional_traits", "evidence_standard", "intuitive", 0.74)
                    self._add_rule_vote(votes, "professional_traits", "explanation_depth", "overview", 0.74)
                else:
                    self._add_rule_vote(votes, "professional_traits", "domain_expertise", "intermediate", 0.66)
                    self._add_rule_vote(votes, "professional_traits", "evidence_standard", "practical", 0.68)
                    self._add_rule_vote(votes, "professional_traits", "explanation_depth", "working_detail", 0.66)
                if self._has_any(compact, ["解释", "为什么", "关系", "分不清", "理解"]):
                    self._add_rule_vote(votes, "professional_traits", "task_orientation", "learn_understand", 0.70)
                elif self._has_any(compact, ["方案", "脚本", "模板", "成片", "清单", "预设"]):
                    self._add_rule_vote(votes, "professional_traits", "task_orientation", "create_deliver", 0.72)
                if self._has_any(compact, ["检查清单", "验证", "判断", "站不站得住"]):
                    self._add_rule_vote(votes, "professional_traits", "verification_rigor", "reasoned_validation", 0.72)
                elif self._has_any(compact, ["快速", "先看", "简单判断"]):
                    self._add_rule_vote(votes, "professional_traits", "verification_rigor", "quick_check", 0.66)
                if self._has_any(compact, ["探索", "风格", "实验", "更有风格", "激进"]):
                    self._add_rule_vote(votes, "professional_traits", "risk_posture", "experimental_options", 0.72)
                elif self._has_any(compact, ["稳", "稳定", "保守"]):
                    self._add_rule_vote(votes, "professional_traits", "risk_posture", "conservative_safe", 0.70)
            if self._has_any(compact, ["怎么调", "怎么拍", "流程", "步骤"]):
                self._add_rule_vote(votes, "professional_traits", "output_mode", "steps_first", 0.68)
            if self._has_any(compact, ["分场景", "不同光线", "不同情况", "分别"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "branch_scenarios", 0.74)

        elif current_domain == "烹饪":
            beginner_markers = ["新手", "小白", "不会做饭", "第一次", "最简单", "别太复杂"]
            cooking_markers = [
                "做饭", "做菜", "菜谱", "家常菜", "备餐", "食材", "火候",
                "调味", "腌制", "下锅", "收汁", "复热", "保存", "高汤",
                "煎", "炒", "炖", "烤箱", "便当", "鸡胸肉", "牛肉", "轻食"
            ]
            if self._has_any(compact, cooking_markers):
                if self._has_any(compact, beginner_markers):
                    self._add_rule_vote(votes, "professional_traits", "domain_expertise", "novice", 0.80)
                    self._add_rule_vote(votes, "professional_traits", "evidence_standard", "intuitive", 0.70)
                else:
                    self._add_rule_vote(votes, "professional_traits", "domain_expertise", "intermediate", 0.70)
                    self._add_rule_vote(votes, "professional_traits", "evidence_standard", "practical", 0.74)
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "solve_decide", 0.76)
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "working_detail", 0.72)
                self._add_rule_vote(votes, "professional_traits", "output_mode", "steps_first", 0.76)
            if self._has_any(compact, ["失败", "糊", "柴", "老", "不粘", "破皮", "补救"]):
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "debug_diagnose", 0.72)
            if self._has_any(compact, ["原理", "为什么", "机制", "标准化", "复现"]):
                self._add_rule_vote(votes, "professional_traits", "explanation_depth", "deep_dive", 0.72)
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "rigorous", 0.72)
            if self._has_any(compact, ["检查", "判断标准", "复现", "验证"]):
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "reasoned_validation", 0.72)
            if self._has_any(compact, ["分情况", "不同食材", "分别"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "branch_scenarios", 0.72)
            elif self._has_any(compact, ["假设", "按常见情况"]):
                self._add_rule_vote(votes, "professional_traits", "ambiguity_strategy", "state_assumptions", 0.68)

        elif current_domain == "网络工程":
            if self._has_any(compact, ["抓包", "路由", "交换机", "tcp", "udp", "dns", "vlan", "bgp", "ospf"]):
                self._add_rule_vote(votes, "professional_traits", "task_orientation", "debug_diagnose", 0.76)
                self._add_rule_vote(votes, "professional_traits", "evidence_standard", "practical", 0.68)
                self._add_rule_vote(votes, "professional_traits", "verification_rigor", "test_or_calculate", 0.70)

        return votes

    def _merge_trait_updates(self, update_data, rule_update):
        """合并 LLM 反思和确定性候选；显性规则可覆盖低置信/缺失的 LLM 值。"""
        if not isinstance(update_data, dict) or update_data.get("parse_error"):
            update_data = {}
        merged = dict(update_data)
        for trait_type in ["lifestyle_traits", "professional_traits"]:
            base = merged.get(trait_type, {})
            if not isinstance(base, dict):
                base = {}
            base = dict(base)
            for attr, vote in rule_update.get(trait_type, {}).items():
                existing = base.get(attr)
                existing_value, existing_conf, _, _ = self._normalize_trait_vote(existing, fallback_confidence=0.0)
                rule_value, rule_conf, _, _ = self._normalize_trait_vote(vote, fallback_confidence=0.0)
                if existing_value == "default" or rule_conf >= existing_conf:
                    base[attr] = {"value": rule_value, "confidence": rule_conf}
                    if isinstance(vote, dict):
                        base[attr]["evidence"] = vote.get("evidence", [])
                        base[attr]["source"] = vote.get("source", "rule")
            merged[trait_type] = base
        return merged

    def update_profile(self, current_profile, recent_dialogues, retrieved_memories, current_domain,
                       allow_lifestyle_update=True):
        """
        执行完整的反思与更新流程
        """
        # 构造维度定义说明：让 LLM 看到指令层面的具体含义，减少理解偏差
        dim_definitions = ""
        for dim, mapping in PROFILE_INSTRUCTIONS.items():
            definitions = " | ".join([f"{k}(具体行为:{v})" for k, v in mapping.items()])
            dim_definitions += f"\n- {dim}: {definitions}"
        few_shot_examples = self._format_reflection_examples()
        # 1. 构造提示词模板
        # retrieved_memories 传入的是稳定反思证据池，而不是当前查询的 RAG Top-K。
        memory_context = "\n".join(retrieved_memories) if retrieved_memories else "尚无相关领域历史记忆。"
        
        system_prompt = REFLECT_PROMPT_SYSTEM
        user_prompt = REFLECT_PROMPT_USER.format(
            current_domain=current_domain,
            current_profile=json.dumps(current_profile, ensure_ascii=False, indent=2),
            dim_definitions=dim_definitions,
            few_shot_examples=few_shot_examples,
            memory_context=memory_context,
            recent_dialogues=json.dumps(recent_dialogues, ensure_ascii=False)
        )

        energy_snapshot = {}
        rule_update = self._rule_based_trait_votes(
            recent_dialogues,
            retrieved_memories,
            current_domain,
            include_lifestyle=allow_lifestyle_update,
        )
        evidence_corpus = self._build_evidence_corpus(recent_dialogues, retrieved_memories)

        try:
            # 调用 LLM 获取反思建议；失败时仍使用确定性候选继续演进。
            update_data = self.llm_client.generate_json(system_prompt, user_prompt)
        except Exception as e:
            if DEBUG_MODE:
                print(f"⚠️ [反思降级] LLM 反思失败，改用规则候选: {str(e)}")
            update_data = {}

        update_data = self._merge_trait_updates(update_data, rule_update)

        try:
            # 模型偶尔会省略维度级置信度；新协议要求每个画像特征自带置信度。
            try:
                fallback_confidence = float(update_data.get("confidence", 0.5))
            except (TypeError, ValueError):
                fallback_confidence = 0.5
            fallback_confidence = max(0.0, min(fallback_confidence, 0.6))

            # 3. 分别处理生活习惯（全局基线）与专业技能（领域覆盖）
            trait_types = ["professional_traits"]
            if allow_lifestyle_update:
                trait_types.insert(0, "lifestyle_traits")
            for trait_type in trait_types:

                traits = update_data.get(trait_type, {})
                
                for attr, raw_vote in traits.items():
                    val, trait_confidence, evidence, source = self._normalize_trait_vote(
                        raw_vote,
                        fallback_confidence
                    )

                    if val == "default":
                        continue

                    original_attr, original_val = attr, val
                    attr, val = self._redirect_trait_axis(attr, val)
                    old_val = val
                    val = self._align_trait_value(attr, val)
                    attr, val = self._redirect_trait_axis(attr, val)
                    val = self._align_trait_value(attr, val)
                    if DEBUG_MODE and (original_attr != attr or original_val != val or old_val != val):
                        print(f"🔧 [语义对齐] {original_attr}: {original_val} -> {attr}: {val}")

                    target_key, category = self._resolve_trait_location(attr, current_domain)
                    if not target_key:
                        if DEBUG_MODE:
                            print(f"⚠️ [拦截] 未知画像维度: {attr}，已忽略。")
                        continue

                    if attr not in PROFILE_ENUMS or val not in PROFILE_ENUMS[attr]:
                        if DEBUG_MODE:
                            print(f"⚠️ [拦截] 非法枚举值: {attr}={val}，已忽略。")
                        continue

                    gated_confidence = self._gate_trait_confidence(
                        attr,
                        val,
                        trait_confidence,
                        evidence,
                        source,
                        trait_type,
                        evidence_corpus,
                    )
                    if DEBUG_MODE and gated_confidence < trait_confidence:
                        print(
                            f"🧯 [证据门控] {category}.{attr}={val} "
                            f"{trait_confidence:.2f}->{gated_confidence:.2f}"
                        )
                    trait_confidence = gated_confidence

                    # 执行权重投票
                    stable_val, total_energy, full_dist = self._confidence_weighted_voting(
                        current_profile, category, attr, val, trait_confidence
                    )
                    
                    # 记录快照：维度名 -> 能量分布
                    energy_snapshot[f"{category}.{attr}"] = full_dist

                    if stable_val:
                        # 执行真正的画像固化
                        if target_key == "global_baseline":
                            target_dict = current_profile["global_baseline"]
                        else:
                            if "domain_overrides" not in current_profile:
                                current_profile["domain_overrides"] = {}
                            # 为特定领域创建存储空间 
                            target_dict = current_profile.setdefault("domain_overrides", {}).setdefault(category, {})
                        
                        # 若值发生演进，则记录并更新 
                        if target_dict.get(attr) != stable_val:
                            old_val = target_dict.get(attr)
                            target_dict[attr] = stable_val
                            if DEBUG_MODE:
                                print(f"✅ [画像进化] {attr}: {old_val} -> {stable_val} (能量值: {total_energy:.2f})")
            
            return current_profile, energy_snapshot
        
        except Exception as e:
            print(f"❌ 反思更新失败: {str(e)}")
            return current_profile, {}
