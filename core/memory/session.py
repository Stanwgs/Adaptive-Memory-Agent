# 文件：Agent/core/memory/session.py

from configs.settings import PROFILE_PARAMS

class SessionMemory:
    """
    短期工作记忆模块：负责维护当前会话的上下文，并支持滑动窗口裁剪。
    """
    def __init__(self, max_len=None):
        # 优先使用配置文件中的参数，若无则使用 PROFILE_PARAMS 里的定义
        self.max_len = max_len or PROFILE_PARAMS.get("max_history_len", 20)
        self.history = []
        self.total_turns = 0

    def add(self, role, content):
        """
        向会话历史中添加一条记录。
        :param role: 角色名称 ("user" 或 "assistant")
        :param content: 对话内容
        """
        role_name = str(role or "").lower()
        self.history.append({"role": role, "content": content})
        if role_name == "assistant":
            self.total_turns += 1

        # 执行滑动窗口裁剪：保持历史列表长度不超过 max_len 的两倍（即一对问答为一轮）
        if len(self.history) > self.max_len * 2:
            self.history = self.history[-self.max_len * 2:]

    def get(self, limit=None):
        """
        获取格式化后的对话历史。
        :param limit: 取最近的 N 条记录。如果为 None，则返回全量。
        """
        # 1. 确定要处理的数据范围
        target_history = self.history[-limit:] if limit else self.history

        formatted_lines = []
        for h in target_history:
            # 2. 防御性检查：确保 h 是字典，防止类型错误
            if isinstance(h, dict):
                role = h.get('role', 'unknown')
                content = h.get('content', '')
                formatted_lines.append(f"{role}: {content}")
            else:
                # 如果是字符串，直接添加，防止崩溃
                formatted_lines.append(str(h))

        return "\n".join(formatted_lines)

    def clear(self):
        """
        清空当前会话记录。
        """
        self.history = []
        self.total_turns = 0

    def get_recent_dialogues(self, k=5):
        """
        获取最近的 K 轮对话，常用于画像反思器的输入素材。
        :param k: 轮数（1轮包含一问一答）
        """
        recent_count = k * 2
        return self.history[-recent_count:] if len(self.history) >= recent_count else self.history
    
    def get_turn_count(self):
        """返回当前会话的轮数（一问一答为一轮）"""
        return self.total_turns
