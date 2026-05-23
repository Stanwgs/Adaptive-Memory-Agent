# 文件：Agent/core/llm/adapter.py

import dashscope
from dashscope import Generation
import os
import random
import re
import json
import time
from configs.settings import DASH_SCOPE_API_KEY, LLM_MODEL_NAME
from utils.json_parser import JSONParser

class LLMAdapter:
    """
    LLM 适配器：负责与大模型服务通信及输出结果的初步解析
    """
    RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
    RETRYABLE_CODE_MARKERS = (
        "throttl",
        "too many",
        "rate",
        "limit",
        "timeout",
        "temporar",
        "internalerror",
        "serviceunavailable",
        "systembusy",
    )

    def __init__(self, api_key=None, model_name=None):
        # 从全局配置中心读取 API 密钥

        self.api_key = api_key if api_key else DASH_SCOPE_API_KEY
        self.model = model_name if model_name else LLM_MODEL_NAME
        self.max_retries = self._env_int("DASHSCOPE_MAX_RETRIES", 3, min_value=0)
        self.retry_base_delay = self._env_float("DASHSCOPE_RETRY_BASE_DELAY", 1.0, min_value=0.0)
        self.retry_max_delay = self._env_float("DASHSCOPE_RETRY_MAX_DELAY", 20.0, min_value=0.0)

        if self.api_key:
            dashscope.api_key = self.api_key

    def _env_int(self, name, default, min_value=None):
        try:
            value = int(os.getenv(name, default))
        except (TypeError, ValueError):
            value = default
        if min_value is not None:
            value = max(min_value, value)
        return value

    def _env_float(self, name, default, min_value=None):
        try:
            value = float(os.getenv(name, default))
        except (TypeError, ValueError):
            value = default
        if min_value is not None:
            value = max(min_value, value)
        return value

    def _is_retryable_response(self, response):
        status_code = int(getattr(response, "status_code", 0) or 0)
        if status_code in self.RETRYABLE_STATUS_CODES:
            return True

        code = str(getattr(response, "code", "") or "")
        message = str(getattr(response, "message", "") or "")
        combined = f"{code} {message}".lower()
        return any(marker in combined for marker in self.RETRYABLE_CODE_MARKERS)

    def _sleep_before_retry(self, attempt):
        if self.retry_base_delay <= 0:
            return
        delay = self.retry_base_delay * (2 ** max(0, attempt - 1))
        delay = min(delay, self.retry_max_delay)
        delay *= random.uniform(0.8, 1.25)
        time.sleep(delay)

    def generate(self, system_prompt, user_prompt, temperature=0.7):
        """
        统一生成接口：严格区分系统指令与用户输入
        """
        if not self.api_key:
            print("❌ LLM 调用失败: 未设置环境变量 DASH_SCOPE_API_KEY")
            return "调用模型出错"

        max_attempts = self.max_retries + 1
        for attempt in range(1, max_attempts + 1):
            try:
                response = Generation.call(
                    model=self.model,
                    api_key=self.api_key,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=temperature,
                    result_format="message"
                )
                
                if response.status_code == 200:
                    # 返回模型生成的文本内容
                    return response.output.choices[0]["message"]["content"]

                retryable = self._is_retryable_response(response)
                code = getattr(response, "code", "Unknown")
                message = getattr(response, "message", "Unknown")
                print(
                    f"❌ LLM 调用失败({attempt}/{max_attempts}): "
                    f"{code} - {message}"
                )
                if retryable and attempt < max_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                return "调用模型出错"
            except Exception as e:
                print(f"❌ LLM 接口异常({attempt}/{max_attempts}): {str(e)}")
                if attempt < max_attempts:
                    self._sleep_before_retry(attempt)
                    continue
                return "调用模型异常"
        
    def parse_json(self, text):
        # 如果文本包含标签协议
        if re.search(r"<\s*/?\s*(thought|final_answer)\s*>", str(text or ""), re.IGNORECASE):
            return JSONParser.parse_dual_tags(text)
        
        # 否则，调用通用的 JSON 提取逻辑（该功能保留在工具模块中）
        return JSONParser.extract_json_from_text(text)

    def generate_json(self, system_prompt, user_prompt, temperature=0.2):
        """
        便捷接口：直接获取并解析 JSON 结果
        """
        raw_text = self.generate(system_prompt, user_prompt, temperature)
        return self.parse_json(raw_text)
