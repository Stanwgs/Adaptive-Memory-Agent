# 文件：Agent/utils/logger.py

import json
import os
from datetime import datetime
from configs.settings import PATH_CONFIG
from utils.redaction import redact_text, sanitize_value

class InteractionLogger:
    """
    交互日志系统：负责记录对话全生命周期数据，为后续 LoRA 微调及实验分析提供语料。 [cite: 63, 64]
    """
    def __init__(self, user_id):
        self.user_id = user_id
        # 使用全局配置的日志路径
        self.log_dir = PATH_CONFIG["logs"]
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, f"interaction_{user_id}.jsonl")

    def build_entry(self, user_input, response, system_prompt, user_prompt, 
                    active_profile, retrieved, domain, mem_snapshot, thought_trace=None,
                    audit_score=0, audit_reason="N/A", sample_status="unknown",
                    quality_flags=None, train_eligible=False):
        """
        组装完整的交互条目
        """
        system_prompt_text = str(system_prompt or "")
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": self.user_id,
            "input": redact_text(user_input),
            "output": redact_text(response),
            "context": {
                "system_prompt_preview": redact_text(system_prompt_text[:500]),
                "system_prompt_char_count": len(system_prompt_text),
                "user_prompt": redact_text(user_prompt),
                "active_profile": sanitize_value(active_profile),
                "retrieved_memories": sanitize_value(retrieved)
            },
            "memory_health": mem_snapshot,  # 记录 LML/SML 数量快照 [cite: 63, 68]
            "reasoning_trace": sanitize_value(thought_trace or {}),  # 显性推理轨迹 [cite: 64]
            "audit": {
                "score": audit_score,       # 审计得分
                "reason": redact_text(audit_reason)      # 审计理由
            },
            "quality": {
                "sample_status": sample_status,
                "quality_flags": sanitize_value(quality_flags or []),
                "train_eligible": bool(train_eligible)
            },
            "evaluation_metrics": {
                "char_count": len(str(response)),
                "domain": domain
            }
        }
        return entry

    def log(self, entry):
        """
        将条目以 JSONL 格式追加到磁盘 [cite: 69]
        """
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except IOError as e:
            print(f"❌ 日志写入失败: {e}")

    def save_eval_data(self, eval_entry):
        """
        专门用于导出论文实验图表的评估日志 
        """
        eval_path = os.path.join(self.log_dir, f"eval_{self.user_id}.jsonl")
        try:
            with open(eval_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(eval_entry, ensure_ascii=False) + "\n")
        except IOError as e:
            print(f"❌ 评估数据保存失败: {e}")
