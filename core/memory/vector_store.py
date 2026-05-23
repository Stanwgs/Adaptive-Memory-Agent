# 文件：Agent/core/memory/vector_store.py

import os
import math
import json
import re
from datetime import datetime
import numpy as np
import faiss  # 需要安装：pip install faiss-cpu

from configs.settings import FADEMEM_PARAMS, EMBEDDING_MODEL_NAME, PATH_CONFIG, DEBUG_MODE, HF_ENDPOINT
from sentence_transformers import SentenceTransformer
from configs.prompts import (
    AUDIT_PROMPT_SYSTEM, AUDIT_PROMPT_USER,
    COMPRESS_PROMPT_SYSTEM, COMPRESS_PROMPT_USER,
    FUSION_PROMPT_SYSTEM, FUSION_PROMPT_USER
)
from utils.quality import assess_sample_quality, is_feedback_only_query, is_model_error_output

class FadeMemStore:
    def __init__(self, llm_adapter):
        """
        FadeMem 向量存储核心：实现生物启发式记忆衰减与演化 
        """
        # 初始化嵌入模型
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        # 初始化 FAISS 索引：使用内积并支持 ID 映射
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dimension))
        
        # 内存数据存储
        self.data = [] 
        self.llm_adapter = llm_adapter

        # 加载 FadeMem 核心超参数 
        self.params = FADEMEM_PARAMS
        self._last_maintenance_turn = -1

        self.preference_keywords = [
            "多给代码", "不要解释", "用表格", "简单说明", "详细一点", "省流",
            "别太啰嗦", "太长", "短点", "别废话", "说重点", "压缩",
            "只给核心", "直接给代码", "只给代码", "说人话", "一步一步",
            "重新写", "重答", "换个说法", "依据", "出处", "标准",
            "验证", "测试", "复现", "风险", "边界", "保守"
        ]
        self.correction_keywords = [
            "不对", "错了", "不是", "太粗略", "太专业", "没讲清楚",
            "太长", "短点", "别废话", "重新写", "重答", "你理解错", "纠正",
            "应该是", "按刚才"
        ]
        self.knowledge_keywords = [
            "步骤", "原理", "机制", "原因", "对比", "方案", "代码",
            "配置", "参数", "诊断", "排查", "架构", "算法", "公式"
        ]
        self.evidence_keywords = ["依据", "出处", "论文", "标准", "证据", "来源", "严谨", "证明"]
        self.verification_keywords = ["验证", "测试", "复现", "跑一下", "算一下", "检查", "验收", "审计"]
        self.risk_keywords = ["风险", "边界", "危险信号", "保守", "回滚", "失败", "不确定", "停止条件"]
        self.ambiguity_keywords = [
            "不确定", "没想清楚", "信息不全", "先假设", "按假设", "分场景",
            "两种可能", "先问", "先确认", "澄清", "条件不完整"
        ]
        self.reversal_keywords = ["等下", "等等", "算了", "还是", "改一下", "换成", "反悔", "重新限定"]
        self.task_signature_keywords = [
            "代理池", "asyncio", "并发", "超时", "取消", "重试", "退避",
            "熔断", "pytest", "内存", "日志", "ConnectionResetError",
            "aiohttp", "爬虫", "重构", "迁移", "回滚", "验收", "测试",
            "监控", "显示器", "椅子", "睡眠", "头痛", "心慌", "过敏",
            "鼻炎", "增肌", "卧推", "蛋白", "推荐", "地方",
            "摄影", "相机", "镜头", "光圈", "快门", "iso", "构图", "调色",
            "烹饪", "做饭", "做菜", "菜谱", "备餐", "食材", "火候",
            "调味", "腌制", "收汁", "复热", "便当"
        ]
        self.profile_evidence_keywords = {
            "communication_register": [
                "正式", "克制", "中性专业", "自然一点", "别太正式", "口语",
                "像正常聊天", "正式但别太冷", "语气"
            ],
            "affective_support": [
                "先接一下", "担心", "焦虑", "别安慰", "先给办法", "先解决",
                "平稳说明", "别吓我", "不要制造焦虑", "坦诚点"
            ],
            "initiative_level": [
                "主动补", "补遗漏", "下一步", "只回答我问", "别延伸",
                "别扩展", "列几个选项", "一起筛", "我再决定", "共同判断"
            ],
            "correction_style": [
                "直接指出", "直接纠正", "温和提醒", "替代表述", "带我",
                "一步步推", "不要直接否定", "如果我错"
            ],
            "default_detail": [
                "短点", "短一点", "先给结论", "省流", "别铺", "完整一点",
                "多给例子", "背景", "边界都说清", "正常展开"
            ],
            "presentation_structure": [
                "结构化", "分点", "小标题", "表格", "对比", "按步骤",
                "清单", "自然段", "少用复杂标题"
            ],
            "social_presence": [
                "少寒暄", "直接进入主题", "自然交流", "别太机械",
                "互动感", "交流感", "更有风格", "别像模板", "别太冷"
            ],
            "evidence_standard": [
                "依据", "标准", "指南", "证据", "适用范围", "事实", "推断"
            ],
            "verification_rigor": [
                "验证", "校验", "复现", "计算", "反例", "检查", "来源强度"
            ],
            "risk_posture": [
                "保守", "低风险", "停止条件", "风险边界", "失败代价",
                "探索性", "激进", "折中"
            ],
            "ambiguity_strategy": [
                "信息不够", "先问", "关键问题", "先声明前提", "假设",
                "分场景", "分情况", "不要乱猜"
            ],
            "output_mode": [
                "先给代码", "核心代码", "先给步骤", "先给成品",
                "可直接用", "解释放后面", "先解释"
            ],
            "task_orientation": [
                "理解", "判断", "取舍", "定位", "排查", "修复", "产出",
                "模板", "脚本", "方案"
            ],
            "explanation_depth": [
                "机制", "原理", "因果链", "深一点", "只讲核心", "最小背景",
                "落地细节", "易错点"
            ],
        }

    def _is_feedback_query(self, query):
        """只识别“反馈-only”追问，避免把“压缩计划”这类正常任务误锚到上一轮。"""
        return is_feedback_only_query(query)

    def _build_effective_query(self, query, previous_query=""):
        """把短反馈锚定到上一条实质问题，供审计、压缩、检索和融合使用。"""
        query_text = " ".join(str(query or "").split())
        previous_text = " ".join(str(previous_query or "").split())
        if previous_text and self._is_feedback_query(query_text):
            return f"上一轮用户问题：{previous_text}\n用户本轮反馈：{query_text}"
        return query_text

    def _encode_text(self, text):
        """将记忆文本编码为归一化向量，供 FAISS 内积检索使用。"""
        vec = self.model.encode([text])[0].astype('float32')
        faiss.normalize_L2(vec.reshape(1, -1))
        return vec

    def _fallback_event(self, user_input):
        """LLM 压缩不可信时使用的确定性摘要。"""
        cleaned = " ".join(str(user_input).split())
        return f"用户询问了关于 {cleaned[:32]} 的问题。"

    def _build_index_text(self, event_text, query):
        """组合事件摘要与原始问题，降低单点压缩失真的检索影响。"""
        query = " ".join(str(query).split())
        return f"{event_text}\n原始问题：{query[:120]}" if query else event_text

    def _parse_memory_timestamp(self, timestamp):
        """解析历史记忆时间；坏数据回退到当前时间，避免检索中断。"""
        if isinstance(timestamp, datetime):
            return timestamp

        raw = str(timestamp or "").strip()
        if not raw:
            return datetime.now()

        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw, fmt)
            except ValueError:
                continue

        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            if DEBUG_MODE:
                print(f"⚠️ [记忆时间] 非法 timestamp 已按当前时间处理: {raw}")
            return datetime.now()

    def _compute_decay_features(self, memory_item, current_total_turns=0, now=None):
        """计算 FadeMem 活性特征，供检索重排和软遗忘维护共用。"""
        now = now or datetime.now()

        mem_time = self._parse_memory_timestamp(memory_item.get("timestamp"))
        delta_days = max(0.0, (now - mem_time).total_seconds() / 86400)

        mem_turn = int(memory_item.get("turn_id", 0) or 0)
        delta_turns_raw = max(0, current_total_turns - mem_turn)
        delta_turns = delta_turns_raw / self.params.get("turn_scale", 50.0)

        alpha = self.params.get("alpha_smooth", 0.4)
        t_hat = (alpha * delta_days) + ((1 - alpha) * delta_turns)

        fusion_count = max(1, int(memory_item.get("fusion_count", 1) or 1))
        importance = float(memory_item.get("importance", 0.5))
        adj_lambda = self.params["lambda_base"] / (1 + math.log(fusion_count))
        lambda_i = adj_lambda * math.exp(-self.params["mu"] * importance)

        beta = 0.8 if memory_item.get("layer") == "LML" else 1.2
        vitality = math.exp(-lambda_i * (t_hat ** beta))

        return {
            "delta_days": delta_days,
            "delta_turns": delta_turns_raw,
            "t_hat": t_hat,
            "lambda_i": lambda_i,
            "beta": beta,
            "vitality": vitality
        }

    def _update_decay_metadata(self, memory_item, decay_features):
        """把当前活性写回元数据，使 FadeMem 不只是检索时的临时公式。"""
        memory_item["vitality"] = round(decay_features["vitality"], 6)
        memory_item["decay_meta"] = {
            "delta_days": round(decay_features["delta_days"], 4),
            "delta_turns": decay_features["delta_turns"],
            "t_hat": round(decay_features["t_hat"], 4),
            "lambda_i": round(decay_features["lambda_i"], 6),
            "beta": decay_features["beta"]
        }

    def _should_archive_memory(self, memory_item, decay_features):
        """判断一条活跃记忆是否应进入软遗忘归档。"""
        if memory_item.get("archived"):
            return False
        if memory_item.get("layer") == "LML":
            return False
        if float(memory_item.get("importance", 0.5)) >= self.params.get("forget_importance_threshold", 0.7):
            return False
        if decay_features["delta_turns"] < self.params.get("forget_grace_turns", 10):
            return False
        return decay_features["vitality"] < self.params.get("forget_vitality_threshold", 0.15)

    def _rebuild_active_index(self):
        """根据未归档记忆重建 FAISS 活跃索引，保留 data 下标作为向量 ID。"""
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dimension))

        for idx, memory_item in enumerate(self.data):
            if memory_item.get("archived"):
                continue

            index_text = self._build_index_text(
                memory_item.get("response", ""),
                memory_item.get("effective_query", memory_item.get("raw_query", memory_item.get("query", "")))
            )
            if not index_text.strip():
                continue

            vec = self._encode_text(index_text)
            self.index.add_with_ids(vec.reshape(1, -1), np.array([idx]).astype('int64'))

    def maintain_memory_lifecycle(self, user_id=None, current_total_turns=0, force=False):
        """执行 FadeMem 生命周期维护：持久化活性并将低价值旧 SML 软归档。"""
        interval = self.params.get("maintenance_interval", 5)
        if not force and current_total_turns > 0:
            if self._last_maintenance_turn >= 0 and current_total_turns - self._last_maintenance_turn < interval:
                return 0

        now = datetime.now()
        archived_count = 0

        for memory_item in self.data:
            if memory_item.get("archived"):
                continue
            if user_id and memory_item.get("user_id") != user_id:
                continue

            decay_features = self._compute_decay_features(
                memory_item,
                current_total_turns=current_total_turns,
                now=now
            )
            self._update_decay_metadata(memory_item, decay_features)

            if self._should_archive_memory(memory_item, decay_features):
                memory_item["archived"] = True
                memory_item["archived_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
                memory_item["archive_reason"] = (
                    f"vitality {decay_features['vitality']:.4f} "
                    f"< threshold {self.params.get('forget_vitality_threshold', 0.15)}"
                )
                archived_count += 1

        if archived_count:
            self._rebuild_active_index()
            if DEBUG_MODE:
                print(f"🫥 [FadeMem] 已软遗忘 {archived_count} 条低活性短期记忆，并重建活跃索引。")

        self._last_maintenance_turn = current_total_turns
        return archived_count

    def _count_domain_memories(self, user_id, domain):
        """统计当前用户在同领域下已有多少条可用记忆。"""
        if not domain:
            return 0
        return sum(
            1 for item in self.data
            if item.get("user_id") == user_id
            and item.get("domain") == domain
            and not item.get("archived")
        )

    def _allowed_retrieval_domains(self, current_domain):
        """返回当前问题允许检索的领域集合，阻断专业领域之间的记忆串扰。"""
        domain = str(current_domain or "General").strip() or "General"
        if domain == "General":
            return {"General"}
        return {domain, "General"}

    def _can_fuse_memory(self, memory_item, user_id, domain):
        """融合比检索更严格：只允许同一用户、同一领域的事件互相融合。"""
        if not memory_item:
            return False
        if memory_item.get("archived"):
            return False
        return (
            memory_item.get("user_id") == user_id
            and memory_item.get("domain", "General") == domain
        )

    def _score_reflection_evidence(self, memory_item, current_domain, current_total_turns=0):
        """为画像反思证据排序：长期、反复融合、高重要性、同领域证据优先。"""
        importance = float(memory_item.get("importance", 0.5))
        fusion_count = max(1, int(memory_item.get("fusion_count", 1)))
        layer_bonus = 0.35 if memory_item.get("layer") == "LML" else 0.0

        mem_domain = memory_item.get("domain", "General")
        if current_domain and mem_domain == current_domain:
            domain_bonus = 0.25
        elif mem_domain == "General":
            domain_bonus = 0.10
        else:
            domain_bonus = 0.0

        turn_id = int(memory_item.get("turn_id", 0) or 0)
        turn_gap = max(0, current_total_turns - turn_id)
        turn_recency = math.exp(-turn_gap / self.params.get("turn_scale", 50.0))

        timestamp = self._parse_memory_timestamp(memory_item.get("timestamp"))
        day_gap = max(0.0, (datetime.now() - timestamp).total_seconds() / 86400)
        time_recency = math.exp(-0.03 * day_gap)

        return (
            importance
            + min(0.35, math.log1p(fusion_count) * 0.12)
            + layer_bonus
            + domain_bonus
            + 0.10 * turn_recency
            + 0.05 * time_recency
        )

    def _extract_profile_evidence(self, memory_item, max_items=2):
        """从原始用户话语中抽取画像证据，避免压缩事件抹掉偏好信号。"""
        source_parts = [
            memory_item.get("effective_query", ""),
            memory_item.get("last_effective_query", ""),
            memory_item.get("raw_query", ""),
            memory_item.get("last_query", ""),
            memory_item.get("query", ""),
            memory_item.get("previous_query", ""),
        ]
        source_text = "\n".join(
            str(part).strip()
            for part in source_parts
            if str(part or "").strip()
        )
        if not source_text:
            return [], []

        axes = []
        compact = re.sub(r"\s+", "", source_text).lower()
        for axis, keywords in self.profile_evidence_keywords.items():
            if any(re.sub(r"\s+", "", keyword).lower() in compact for keyword in keywords):
                axes.append(axis)

        if not axes:
            return [], []

        segments = []
        for segment in re.split(r"[\n。！？!?；;]", source_text):
            segment = " ".join(str(segment).split()).strip(" ，,、:：")
            if not segment:
                continue
            segment_compact = re.sub(r"\s+", "", segment).lower()
            if any(
                re.sub(r"\s+", "", keyword).lower() in segment_compact
                for keywords in self.profile_evidence_keywords.values()
                for keyword in keywords
            ):
                segments.append(segment[:90])

        if not segments:
            segments = [" ".join(source_text.split())[:90]]

        deduped_segments = []
        for segment in segments:
            if segment not in deduped_segments:
                deduped_segments.append(segment)
            if len(deduped_segments) >= max_items:
                break
        return deduped_segments, axes

    def get_reflection_context(self, user_id, current_domain, limit=12, current_total_turns=0):
        """构造画像反思证据池，不依赖当前查询的 Top-K 检索结果。"""
        allowed_domains = self._allowed_retrieval_domains(current_domain)
        scored = []

        for memory_item in self.data:
            if user_id and memory_item.get("user_id") != user_id:
                continue

            mem_domain = memory_item.get("domain", "General")
            if mem_domain not in allowed_domains:
                continue

            event = str(memory_item.get("response", "")).strip()
            if not event:
                continue

            score = self._score_reflection_evidence(
                memory_item,
                current_domain,
                current_total_turns=current_total_turns
            )
            scored.append((score, memory_item))

        scored.sort(key=lambda item: item[0], reverse=True)

        if current_domain and current_domain != "General":
            primary = [item for item in scored if item[1].get("domain", "General") == current_domain]
            general = [item for item in scored if item[1].get("domain", "General") == "General"]
            primary_limit = max(1, int(limit * 0.7))
            selected = primary[:primary_limit] + general[:max(0, limit - primary_limit)]
            if len(selected) < limit:
                seen_ids = {id(item[1]) for item in selected}
                selected.extend(item for item in scored if id(item[1]) not in seen_ids)
                selected = selected[:limit]
        else:
            selected = scored[:limit]

        context = []
        for score, memory_item in selected[:limit]:
            event = str(memory_item.get("response", "")).strip()
            evidence_items, profile_axes = self._extract_profile_evidence(memory_item)
            context_line = (
                "[{layer}|{domain}|importance={importance:.2f}|fusion={fusion}|score={score:.2f}] "
                "事件: {event}".format(
                    layer=memory_item.get("layer", "SML"),
                    domain=memory_item.get("domain", "General"),
                    importance=float(memory_item.get("importance", 0.5)),
                    fusion=memory_item.get("fusion_count", 1),
                    score=score,
                    event=event
                )
            )
            if evidence_items:
                context_line += "\n用户证据: " + "；".join(evidence_items)
                context_line += "\n画像信号: " + ", ".join(profile_axes)
            context.append(context_line)

        if DEBUG_MODE:
            domain_scope = "、".join(sorted(allowed_domains))
            print(f"🧾 [反思证据池] 当前领域[{current_domain or 'General'}]，允许证据领域[{domain_scope}]，汇总 {len(context)} 条稳定证据。")

        return context

    def _extract_audit_features(self, query, response):
        """用确定性规则提取审计特征，避免提示词准则悬空。"""
        query_text = str(query or "")
        response_text = str(response or "")
        combined = f"{query_text}\n{response_text}"

        preference_hits = [kw for kw in self.preference_keywords if kw in combined]
        correction_hits = [kw for kw in self.correction_keywords if kw in query_text]
        knowledge_hits = [kw for kw in self.knowledge_keywords if kw in combined]
        evidence_hits = [kw for kw in self.evidence_keywords if kw in combined]
        verification_hits = [kw for kw in self.verification_keywords if kw in combined]
        risk_hits = [kw for kw in self.risk_keywords if kw in combined]
        ambiguity_hits = [kw for kw in self.ambiguity_keywords if kw in combined]
        reversal_hits = [kw for kw in self.reversal_keywords if kw in query_text]
        profile_axis_signals = []
        if evidence_hits:
            profile_axis_signals.append("evidence_standard")
        if verification_hits:
            profile_axis_signals.append("verification_rigor")
        if risk_hits:
            profile_axis_signals.append("risk_posture")
        if ambiguity_hits or reversal_hits:
            profile_axis_signals.append("ambiguity_strategy")

        token_like_count = len(re.findall(r"[\w\u4e00-\u9fff]+", combined))
        structure_bonus = 10 if re.search(r"(\n\s*[-*]\s+|\n\s*\d+[\.、])", response_text) else 0
        code_bonus = 15 if "```" in response_text or re.search(r"\b(def|class|import|return|pip|conda)\b", response_text) else 0
        length_score = min(35, token_like_count // 12)
        keyword_score = min(35, len(knowledge_hits) * 7)
        knowledge_density_score = min(100, length_score + keyword_score + structure_bonus + code_bonus)

        return {
            "preference_signal": bool(preference_hits),
            "preference_hits": preference_hits,
            "correction_signal": bool(correction_hits),
            "correction_hits": correction_hits,
            "knowledge_hits": knowledge_hits,
            "knowledge_density_score": knowledge_density_score,
            "profile_axis_signals": sorted(set(profile_axis_signals)),
            "evidence_hits": evidence_hits,
            "verification_hits": verification_hits,
            "risk_hits": risk_hits,
            "ambiguity_hits": ambiguity_hits,
            "reversal_hits": reversal_hits,
            "distributional_signal": bool(ambiguity_hits or reversal_hits),
            "dialogue_token_like_count": token_like_count
        }

    def _compact_text(self, text):
        return re.sub(r"\s+", "", str(text or "").lower())

    def _is_model_error_response(self, response):
        return is_model_error_output(response)

    def _is_low_value_recommendation_loop(self, query):
        text = self._compact_text(query)
        loop_markers = ["还有别", "别的地方", "别的简单推荐", "简单说一个", "再推荐"]
        return any(marker in text for marker in loop_markers) and ("推荐" in text or "地方" in text)

    def _is_generic_confirmation(self, query):
        text = self._compact_text(query)
        if not text.startswith(("好的", "好", "嗯", "明白了", "知道了", "对", "没错")):
            return False
        task_markers = ["怎么", "如何", "给", "分析", "修复", "规划", "计划", "测试", "验证", "代码", "就医", "训练"]
        return not any(marker in text for marker in task_markers)

    def _memory_task_signature(self, query):
        text = self._compact_text(query)
        noisy_phrases = [
            "上一轮用户问题：", "用户本轮反馈：", "这代码对了但如果我想", "这代码对了",
            "直接给我核心代码", "直接给代码", "只给核心代码", "别解释太多", "别解释",
            "短点", "说人话", "上次那个", "之前那个", "前面说过的", "沿用之前",
            "如果我想", "并且还要", "还有", "可以吗", "怎么", "如何", "给我", "一个"
        ]
        for phrase in noisy_phrases:
            text = text.replace(phrase.lower(), "")

        hits = [kw.lower() for kw in self.task_signature_keywords if kw.lower() in text]
        if hits:
            return "|".join(sorted(set(hits)))
        return text[:32]

    def _recent_signature_count(self, signature, user_id, domain, limit=12):
        if not signature:
            return 0
        count = 0
        candidates = [
            item for item in self.data
            if item.get("user_id") == user_id
            and item.get("domain", "General") == domain
            and not item.get("archived")
        ][-limit:]
        for item in candidates:
            old_query = item.get("effective_query", item.get("raw_query", item.get("query", "")))
            if self._memory_task_signature(old_query) == signature:
                count += 1
        return count

    def _quality_guard_audit(self, query, response, user_id, domain, features):
        """在 LLM 审计前拦截明显会污染记忆/微调的低价值样本。"""
        if self._is_model_error_response(response):
            return {
                "is_keep": False,
                "score": 0,
                "reason": "质量闸门：助手输出为模型调用异常，不入库。",
                "raw": {"source": "quality_guard", "features": features, "guard": "model_error_output"},
                "sample_status": "negative_model_error",
                "quality_flags": ["model_error_output"],
                "train_eligible": False
            }

        quality_meta = assess_sample_quality(query, response, domain=domain)
        if quality_meta["sample_status"].startswith("negative_"):
            reason_map = {
                "negative_noise": "质量闸门：低价值闲聊/情绪噪声，不入库。",
                "negative_offtopic": "质量闸门：检测到答非所问或历史记忆串扰，不入库。",
                "negative_code_invalid": "质量闸门：代码样本存在占位符、语法或依赖缺陷，不入库。",
                "negative_protocol_leak": "质量闸门：输出泄露内部标签协议，不入库。",
                "negative_model_error": "质量闸门：助手输出为模型调用异常，不入库。",
                "negative_template_pollution": "质量闸门：检测到跨领域模板污染或过度复读，不入库。",
            }
            return {
                "is_keep": False,
                "score": min(25, features["knowledge_density_score"]),
                "reason": reason_map.get(quality_meta["sample_status"], "质量闸门：样本不满足入库要求。"),
                "raw": {"source": "quality_guard", "features": features, "quality": quality_meta},
                **quality_meta
            }

        if self._is_low_value_recommendation_loop(query):
            return {
                "is_keep": False,
                "score": min(20, features["knowledge_density_score"]),
                "reason": "质量闸门：检测到“还有别的吗/再推荐一个”式低价值推荐循环。",
                "raw": {"source": "quality_guard", "features": features, "guard": "recommendation_loop"},
                "sample_status": "negative_recommendation_loop",
                "quality_flags": ["low_value_recommendation_loop"],
                "train_eligible": False
            }

        if (
            self._is_generic_confirmation(query)
            and not features["preference_signal"]
            and not features["correction_signal"]
            and features["knowledge_density_score"] < 60
        ):
            return {
                "is_keep": False,
                "score": min(25, features["knowledge_density_score"]),
                "reason": "质量闸门：普通确认/复述缺少可进化偏好、纠错或知识密度。",
                "raw": {"source": "quality_guard", "features": features, "guard": "generic_confirmation"},
                "sample_status": "negative_generic_confirmation",
                "quality_flags": ["generic_confirmation"],
                "train_eligible": False
            }

        signature = self._memory_task_signature(query)
        repeated_count = self._recent_signature_count(signature, user_id, domain)
        repeated_scaffold = any(marker in self._compact_text(query) for marker in ["这代码对了", "还有别", "再确认一下"])
        if (
            (repeated_count >= 2 or (repeated_scaffold and repeated_count >= 1))
            and not features["correction_signal"]
            and features["knowledge_density_score"] < 80
        ):
            return {
                "is_keep": False,
                "score": min(35, features["knowledge_density_score"]),
                "reason": f"质量闸门：同领域近似任务签名已出现 {repeated_count} 次，避免复读样本污染。",
                "raw": {
                    "source": "quality_guard",
                    "features": features,
                    "guard": "duplicate_task_signature",
                    "signature": signature,
                    "recent_signature_count": repeated_count
                },
                "sample_status": "negative_duplicate",
                "quality_flags": ["duplicate_task_signature"],
                "train_eligible": False
            }

        return None

    def _attach_sample_status(self, audit_res, query, response, domain):
        """把记忆入库状态和训练集资格分开记录。"""
        if not isinstance(audit_res, dict):
            return audit_res

        quality_meta = assess_sample_quality(
            query,
            response,
            domain=domain,
            audit_score=int(audit_res.get("score", 0) or 0)
        )

        if quality_meta["sample_status"].startswith("negative_"):
            audit_res["is_keep"] = False
            audit_res.setdefault("reason", "质量闸门：样本不满足入库要求。")
            audit_res.update(quality_meta)
            return audit_res

        if audit_res.get("is_keep"):
            score = int(audit_res.get("score", 0) or 0)
            status = "train_keep" if score >= 50 else "memory_keep"
        else:
            status = "negative_low_quality"

        audit_res["sample_status"] = status
        audit_res["quality_flags"] = quality_meta.get("quality_flags", [])
        audit_res["train_eligible"] = status == "train_keep"
        return audit_res

    def _rule_based_audit(self, features, domain_memory_count):
        """LLM 审计失败或边界冲突时的确定性兜底。"""
        if features["preference_signal"] or features["correction_signal"]:
            return {
                "is_keep": True,
                "score": max(75, features["knowledge_density_score"]),
                "reason": "规则命中用户偏好或纠错信号，强制保留。",
                "raw": {"source": "rule", "features": features}
            }

        if features.get("profile_axis_signals"):
            return {
                "is_keep": True,
                "score": max(45, min(65, features["knowledge_density_score"] + 20)),
                "reason": (
                    "规则命中深层画像信号 "
                    f"{features.get('profile_axis_signals')}，作为记忆证据保留；"
                    "是否进入训练集由分数和质量状态另行决定。"
                ),
                "raw": {"source": "rule_profile_axis", "features": features}
            }

        if features.get("distributional_signal") and domain_memory_count < 10:
            return {
                "is_keep": True,
                "score": max(35, min(45, features["knowledge_density_score"] + 10)),
                "reason": "规则命中真实低信号分布（犹豫/反悔/信息不完整），冷启动期作为 memory_keep 证据保留。",
                "raw": {"source": "rule_distributional", "features": features}
            }

        if features["knowledge_density_score"] >= 80:
            return {
                "is_keep": True,
                "score": features["knowledge_density_score"],
                "reason": "规则判定知识密度达到特赦阈值，强制保留。",
                "raw": {"source": "rule", "features": features}
            }

        threshold = 30 if domain_memory_count < 10 else 40
        score = features["knowledge_density_score"]
        return {
            "is_keep": score >= threshold,
            "score": score,
            "reason": f"规则兜底审计：同领域记忆数 {domain_memory_count}，阈值 {threshold}。",
            "raw": {"source": "rule", "features": features}
        }

    # def _is_worth_remembering(self, query, response, thought_trace=None):
    #     """利用 LLM 审计记忆的长期存入价值 [cite: 12]"""
    #     system_prompt = AUDIT_PROMPT_SYSTEM
    #     thought_context = f"\n模型意图: {json.dumps(thought_trace, ensure_ascii=False)}" if thought_trace else ""
    #     user_prompt = AUDIT_PROMPT_USER.format(
    #         query=query + thought_context,
    #         response_preview=str(response)[:300]
    #     )
        
    #     analysis = self.llm_adapter.generate_json(system_prompt, user_prompt)

    #     # 兼容性处理：如果解析器返回的是 parse_dual_tags 的结果，审计结果可能在 thought 里
    #     if "thought" in analysis and isinstance(analysis["thought"], dict):
    #         result = analysis["thought"]
    #     else:
    #         result = analysis
            
    #     is_keep = result.get("decision") == "Keep"
        
    #     if not is_keep and DEBUG_MODE:
    #         print(f"🗑️ [记忆过滤] 分数: {analysis.get('score')} | 原因: {analysis.get('reason')}") 
    #     return is_keep 

    def _compress_to_event(self, user_input, response):
        """将冗长对话压缩为结构化事件；低置信度时回退到规则摘要。"""
        system_prompt = COMPRESS_PROMPT_SYSTEM
        user_prompt = COMPRESS_PROMPT_USER.format(
            user_input=user_input, 
            response=response
        )

        fallback_event = self._fallback_event(user_input)
        min_confidence = self.params.get("min_compression_confidence", 0.65)

        try:
            result = self.llm_adapter.generate_json(system_prompt, user_prompt, temperature=0.2)
            event = str(result.get("event", "")).strip()
            confidence = float(result.get("confidence", 0.0))
            preference_signal = bool(result.get("preference_signal", False))
            risk_flags = result.get("risk_flags", [])

            if not event or result.get("parse_error") or confidence < min_confidence:
                return {
                    "event": fallback_event,
                    "confidence": 0.0,
                    "preference_signal": False,
                    "risk_flags": ["compression_fallback"],
                    "source": "fallback"
                }

            return {
                "event": event[:50],
                "confidence": confidence,
                "preference_signal": preference_signal,
                "risk_flags": risk_flags if isinstance(risk_flags, list) else [],
                "source": "llm"
            }
        except Exception:
            return {
                "event": fallback_event,
                "confidence": 0.0,
                "preference_signal": False,
                "risk_flags": ["compression_exception"],
                "source": "fallback"
            }
    
    def _audit_memory_detailed(self, query, response, thought_trace=None, user_id="default", domain="General"):
        """利用 LLM 审计记忆，并返回详细的评分和理由"""
        system_prompt = AUDIT_PROMPT_SYSTEM
        # 将模型当时的思考链也作为审计背景，判断其行为是否符合进化目标
        thought_context = f"\n模型意图: {json.dumps(thought_trace, ensure_ascii=False)}" if thought_trace else ""
        domain_memory_count = self._count_domain_memories(user_id, domain)
        is_cold_start = domain_memory_count < 10
        heuristic_features = self._extract_audit_features(query, response)
        quality_guard = self._quality_guard_audit(query, response, user_id, domain, heuristic_features)
        if quality_guard:
            return quality_guard
        
        user_prompt = AUDIT_PROMPT_USER.format(
            domain=domain,
            domain_memory_count=domain_memory_count,
            is_cold_start=is_cold_start,
            heuristic_features=json.dumps(heuristic_features, ensure_ascii=False),
            query=query + thought_context,
            response_preview=str(response)[:300]
        )
        # 获取完整的 JSON 解析结果
        analysis = self.llm_adapter.generate_json(system_prompt, user_prompt)

        # 兼容性处理：处理可能存在的双标签（thought/json）解析情况
        if "thought" in analysis and isinstance(analysis["thought"], dict):
            result = analysis["thought"]
        else:
            result = analysis
        
        if not isinstance(result, dict) or result.get("parse_error"):
            return self._attach_sample_status(
                self._rule_based_audit(heuristic_features, domain_memory_count),
                query,
                response,
                domain
            )

        try:
            score = int(float(result.get("score", 0)))
        except (TypeError, ValueError):
            score = 0

        rule_res = self._rule_based_audit(heuristic_features, domain_memory_count)
        llm_keep = result.get("decision") == "Keep"

        if rule_res["is_keep"] and not llm_keep:
            rule_res["reason"] = f"{rule_res['reason']} LLM 判定为 Discard，已由确定性规则覆盖。"
            rule_res["raw"] = {"source": "rule_override", "llm": result, "features": heuristic_features}
            return self._attach_sample_status(rule_res, query, response, domain)

        threshold = 30 if is_cold_start else 40
        if llm_keep and score < threshold:
            return {
                "is_keep": False,
                "score": score,
                "reason": f"LLM 判定 Keep，但分数低于当前阈值 {threshold}，已拦截。",
                "raw": {"source": "score_guard", "llm": result, "features": heuristic_features},
                "sample_status": "negative_low_score",
                "quality_flags": ["low_audit_score"],
                "train_eligible": False
            }

        result["heuristic_features"] = heuristic_features
        result["domain_memory_count"] = domain_memory_count
        return self._attach_sample_status({
            "is_keep": llm_keep,
            "score": score,
            "reason": result.get("reason", "未提供理由"),
            "raw": result
        }, query, response, domain)

    def add(self, item, current_total_turns=0):
        """添加记忆：包含语义去重、事件融合与层级晋升逻辑"""
        query = item.get("query", "")
        previous_query = item.get("previous_query", "")
        raw_response = item.get("response", "")
        user_id = item.get("user_id", "default")
        domain = item.get("domain", "General")
        thought_trace = item.get("thought", {})
        timestamp = item.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        if not query:
            return 

        self.maintain_memory_lifecycle(
            user_id=user_id,
            current_total_turns=current_total_turns
        )

        effective_query = self._build_effective_query(query, previous_query)
        audit_res = self._audit_memory_detailed(effective_query, raw_response, thought_trace, user_id, domain)

        if not audit_res["is_keep"]:
            if audit_res.get("sample_status") == "negative_model_error":
                if DEBUG_MODE:
                    print(f"🧹 [记忆过滤] 模型调用失败样本已跳过负样本写入: {audit_res['reason']}")
                return audit_res

            # 构造负样本条目用于论文消融实验 [cite: 106, 107]
            negative_entry = {
                "timestamp": timestamp,
                "user_id": user_id,
                "query": query,
                "previous_query": previous_query,
                "effective_query": effective_query,
                "response": raw_response,
                "audit_score": audit_res["score"],
                "discard_reason": audit_res["reason"],
                "sample_status": audit_res.get("sample_status", "negative_low_quality"),
                "quality_flags": audit_res.get("quality_flags", []),
                "train_eligible": audit_res.get("train_eligible", False),
                "domain": domain,
                "internal_thought": thought_trace
            }

            neg_log_path = os.path.join(PATH_CONFIG["logs"], f"negatives_{user_id}.jsonl")
            with open(neg_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(negative_entry, ensure_ascii=False) + "\n")

            if DEBUG_MODE:
                print(f"🗑️ [记忆过滤] 分数: {audit_res['score']} | 原因: {audit_res['reason']}")    

            return audit_res
        
        # 1. 记忆压缩 
        compression_meta = self._compress_to_event(effective_query, raw_response)
        event_response = compression_meta["event"]
        new_vec = self._encode_text(self._build_index_text(event_response, effective_query))

        # 2. 相似度去重与融合。融合必须限定在同用户、同领域，避免跨域相似文本互相污染。
        if self.index.ntotal > 0:
            fusion_candidate_count = min(
                self.index.ntotal,
                max(self.params.get("top_k_coarse", 15), 10)
            )
            D, I = self.index.search(new_vec.reshape(1, -1), fusion_candidate_count)

            for sim, faiss_id in zip(D[0], I[0]):
                if faiss_id == -1 or sim <= self.params["sim_threshold"]:
                    continue

                idx = int(faiss_id)
                if idx < 0 or idx >= len(self.data):
                    continue

                d = self.data[idx]
                if not self._can_fuse_memory(d, user_id, domain):
                    if DEBUG_MODE:
                        print(
                            "🚧 [融合跳过] "
                            f"候选领域/用户不匹配: memory_user={d.get('user_id')} "
                            f"memory_domain={d.get('domain', 'General')} "
                            f"current_user={user_id} current_domain={domain}"
                        )
                    continue

                # 记录融合次数并调用大模型融合新旧事件 
                d["fusion_count"] = d.get("fusion_count", 1) + 1
                d["turn_id"] = current_total_turns
                system_prompt = FUSION_PROMPT_SYSTEM
                user_prompt = FUSION_PROMPT_USER.format(old_event=d["response"], new_event=event_response)
                
                fused_response = self.llm_adapter.generate(system_prompt, user_prompt)
                if fused_response and "出错" not in fused_response:
                    d["response"] = fused_response.strip()
                else:
                    d["response"] = event_response
                    compression_meta["risk_flags"].append("fusion_fallback")

                d["last_query"] = query
                d["last_effective_query"] = effective_query
                d["previous_query"] = previous_query
                d["compression_meta"] = compression_meta
                d["sample_status"] = audit_res.get("sample_status", d.get("sample_status", "memory_keep"))
                d["train_eligible"] = audit_res.get("train_eligible", d.get("train_eligible", False))
                d["quality_flags"] = audit_res.get("quality_flags", d.get("quality_flags", []))
                fused_vec = self._encode_text(self._build_index_text(d["response"], effective_query))
                
                # 记忆演进：增加重要性并判断是否晋升长期记忆 (LML) 
                d["importance"] = min(1.0, d.get("importance", 0.5) + 0.1)
                if d["importance"] >= self.params["theta_promote"]:
                    d["layer"] = "LML" 
                
                d["timestamp"] = timestamp
                self._update_decay_metadata(
                    d,
                    self._compute_decay_features(
                        d,
                        current_total_turns=current_total_turns,
                        now=datetime.now()
                    )
                )
                # 更新 FAISS 索引中的向量（先删后加） 
                self.index.remove_ids(np.array([idx]).astype('int64'))
                self.index.add_with_ids(fused_vec.reshape(1, -1), np.array([idx]).astype('int64'))
                
                if DEBUG_MODE:
                    print(f"✅ 记忆融合进化: {d['layer']} | 重要性: {d['importance']:.2f}") 
                return audit_res

        # 3. 新记忆入库 
        current_idx = len(self.data)
        self.data.append({
            "query": query,
            "raw_query": query,
            "previous_query": previous_query,
            "effective_query": effective_query,
            "raw_response": raw_response,
            "response": event_response,
            "compression_meta": compression_meta,
            "timestamp": timestamp,
            "user_id": user_id,
            "domain": domain,
            "turn_id": current_total_turns,
            "importance": 0.5,
            "fusion_count": 1,
            "sample_status": audit_res.get("sample_status", "memory_keep"),
            "train_eligible": audit_res.get("train_eligible", False),
            "quality_flags": audit_res.get("quality_flags", []),
            "layer": "SML",  # 初始默认为短期记忆层
            "vitality": 1.0,
            "archived": False,
            "decay_meta": {
                "delta_days": 0.0,
                "delta_turns": 0,
                "t_hat": 0.0,
                "lambda_i": 0.0,
                "beta": 1.2
            }
        })
        self.index.add_with_ids(new_vec.reshape(1, -1), np.array([current_idx]).astype('int64')) 

        if DEBUG_MODE:
            print(f"💾 存入新记忆: {query[:15]}... [Audit Score: {audit_res['score']}]")
            
        return audit_res
    
    def search(self, query, user_id=None, current_domain=None, top_k=3, current_total_turns=0):
        """领域门控两段式检索：语义粗排 + FadeMem 时间衰减精排"""
        self.maintain_memory_lifecycle(
            user_id=user_id,
            current_total_turns=current_total_turns
        )

        if self.index.ntotal == 0:
            return []

        q_vec = self.model.encode([query])[0].astype('float32')
        faiss.normalize_L2(q_vec.reshape(1, -1)) 
        
        # 第一阶段：粗排筛选。领域门控是后置过滤，因此适当扩大候选池，避免同领域记忆被跨域高相似候选挤掉。
        allowed_domains = self._allowed_retrieval_domains(current_domain)
        base_candidate_count = self.params["top_k_coarse"]
        if current_domain:
            base_candidate_count = max(base_candidate_count, top_k * 10)
        candidate_count = min(self.index.ntotal, base_candidate_count)
        D, I = self.index.search(q_vec.reshape(1, -1), candidate_count)

        scored = []
        now = datetime.now()

        min_relevance_score = self.params.get("min_relevance_score", 0.35)
        
        # 第二阶段：结合 FadeMem 物理属性的精排 
        for sim, idx in zip(D[0], I[0]):
            if idx == -1: continue
            d = self.data[idx]
            if d.get("archived"): continue
            if user_id and d["user_id"] != user_id: continue 
            if current_domain and d.get("domain", "General") not in allowed_domains: continue

            decay_features = self._compute_decay_features(d, current_total_turns=current_total_turns, now=now)
            self._update_decay_metadata(d, decay_features)
            v_t = decay_features["vitality"]

            # 层级偏置：给 LML 基础分加成，确保即便时间极近，高质量经验也排在碎片信息前
            layer_bias = 1.1 if d.get("layer") == "LML" else 1.0
            
            final_score = sim * v_t * layer_bias

            if final_score >= min_relevance_score:
                scored.append((final_score, f"[{d['layer']}|{d.get('domain', 'General')}|{d['timestamp']}] {d['response']}"))

        scored.sort(reverse=True, key=lambda x: x[0])

        final_top_k = scored[:top_k]

        if DEBUG_MODE and final_top_k:
            domain_scope = "、".join(sorted(allowed_domains))
            print(f"\n🎯 [情景检索] 当前领域[{current_domain or 'General'}]，允许检索领域[{domain_scope}]，已筛选 {len(final_top_k)} 条相关记忆：")
            for score, content in final_top_k:
                print(f"Score: {score:.4f} | {content}")
        elif DEBUG_MODE:
            domain_scope = "、".join(sorted(allowed_domains))
            print(f"\n🎯 [情景检索] 当前领域[{current_domain or 'General'}]，允许检索领域[{domain_scope}]，未发现超过阈值 {min_relevance_score:.2f} 的相关记忆。")
            
        return [x[1] for x in final_top_k]

    def save_to_disk(self, user_id):
        """持久化存储元数据与索引"""
        try:
            user_dir = os.path.join(PATH_CONFIG["memories"], user_id)
            if not os.path.exists(user_dir):
                    os.makedirs(user_dir, exist_ok=True)
                    if DEBUG_MODE:
                        print(f"📁 [系统] 检测到新用户，已自动创建目录: {user_dir}")
            path_prefix = os.path.join(user_dir, "memory")
            
            meta_path = f"{path_prefix}_meta.json"
            index_path = f"{path_prefix}_faiss.index"

            latest_turn = max(
                [int(d.get("turn_id", 0) or 0) for d in self.data if d.get("user_id") == user_id],
                default=0
            )
            self.maintain_memory_lifecycle(
                user_id=user_id,
                current_total_turns=latest_turn,
                force=True
            )
            self._rebuild_active_index()

            user_data = [
                memory_item
                for memory_item in self.data
                if memory_item.get("user_id") == user_id
            ]
            user_index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dimension))
            for local_idx, memory_item in enumerate(user_data):
                if memory_item.get("archived"):
                    continue

                index_text = self._build_index_text(
                    memory_item.get("response", ""),
                    memory_item.get(
                        "effective_query",
                        memory_item.get("raw_query", memory_item.get("query", ""))
                    )
                )
                if not index_text.strip():
                    continue

                vec = self._encode_text(index_text)
                user_index.add_with_ids(
                    vec.reshape(1, -1),
                    np.array([local_idx]).astype("int64")
                )
            
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(user_data, f, ensure_ascii=False, indent=2) 
            faiss.write_index(user_index, index_path)
            
            if DEBUG_MODE:
                active_count = sum(1 for d in user_data if not d.get("archived"))
                archived_count = sum(1 for d in user_data if d.get("archived"))
                print(
                    f"💾 [归档] 用户 {user_id} 的 {active_count} 条活跃记忆、"
                    f"{archived_count} 条软遗忘记忆已存入磁盘。"
                )
        except Exception as e:
            print(f"❌ [IO错误] 无法保存记忆文件: {e}")

    def load_from_disk(self, user_id):
        """从磁盘恢复用户记忆"""
        user_dir = os.path.join(PATH_CONFIG["memories"], user_id)
        path_prefix = os.path.join(user_dir, "memory")
        meta_path = f"{path_prefix}_meta.json"
        index_path = f"{path_prefix}_faiss.index"

        if os.path.exists(meta_path) and os.path.exists(index_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                loaded_data = json.load(f) 
            self.index = faiss.read_index(index_path) 
            
            # 重新加载数据并对齐字段 [cite: 25, 65]
            self.data = []
            for d in loaded_data:
                d.setdefault("fusion_count", 1)
                d.setdefault("layer", "SML")
                d.setdefault("raw_query", d.get("query", ""))
                d.setdefault("previous_query", "")
                d.setdefault("effective_query", d.get("raw_query", d.get("query", "")))
                d.setdefault("raw_response", "")
                d.setdefault("domain", "General")
                d.setdefault("archived", False)
                d.setdefault("vitality", 1.0)
                d.setdefault("decay_meta", {})
                d.setdefault("sample_status", "memory_keep")
                d.setdefault("train_eligible", False)
                d.setdefault("quality_flags", [])
                d.setdefault("compression_meta", {
                    "event": d.get("response", ""),
                    "confidence": 0.0,
                    "preference_signal": False,
                    "risk_flags": ["legacy_memory"],
                    "source": "legacy"
                })
                self.data.append(d)

            self._rebuild_active_index()
            self._last_maintenance_turn = -1
                
            if DEBUG_MODE:
                active_count = sum(1 for d in self.data if not d.get("archived"))
                archived_count = len(self.data) - active_count
                print(f"✅ 加载用户 {user_id} 的 {active_count} 条活跃记忆、{archived_count} 条软遗忘记忆。")
        else:
            # 路径不存在时，保持 data 为空列表即可 [cite: 16]
            self.data = []
            self._rebuild_active_index()
            if DEBUG_MODE:
                print(f"ℹ️ 用户 {user_id} 尚无历史记忆，已初始化新空间。")
