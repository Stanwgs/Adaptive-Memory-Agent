import re
import json

class JSONParser:
    """
    重构后的解析器：支持 <THOUGHT> 和 <FINAL_ANSWER> 标签分离协议。
    即使响应被截断，也能最大限度提取已生成的内容。
    """
    @staticmethod
    def _try_parse_json(text):
        try:
            return json.loads(text)
        except Exception:
            return None

    @staticmethod
    def _scan_first_json(text):
        decoder = json.JSONDecoder()
        for idx, char in enumerate(text):
            if char not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                return obj
            except json.JSONDecodeError:
                continue
        return None

    @staticmethod
    def parse_dual_tags(text):
        """
        解析双标签协议内容
        """
        if not text:
            return {"thought": {}, "final_answer": "空输出"}

        # 1. 提取思考部分（逻辑推理）
        thought_content = {}
        thought_match = re.search(
            r'<\s*thought\s*>(.*?)(?:<\s*/\s*thought\s*>|$)',
            text,
            re.DOTALL | re.IGNORECASE
        )
        if thought_match:
            raw_thought = thought_match.group(1).strip()
            # 尝试将思考内容作为 JSON 解析（如果模型输出了结构化思考）
            parsed_thought = JSONParser.extract_json_from_text(raw_thought)
            if isinstance(parsed_thought, dict) and not parsed_thought.get("parse_error"):
                thought_content = parsed_thought
            elif parsed_thought is not None and not isinstance(parsed_thought, dict):
                thought_content = {"parsed": parsed_thought}
            else:
                thought_content = {"raw_logic": raw_thought}

        # 2. 提取最终回答部分（正式回复）
        # 匹配开始标签后的所有内容，直到结束标签或文本末尾（应对截断）
        answer_match = re.search(
            r'<\s*final_answer\s*>(.*?)(?:<\s*/\s*final_answer\s*>|$)',
            text,
            re.DOTALL | re.IGNORECASE
        )
        if answer_match:
            answer_content = answer_match.group(1).strip()
        else:
            cleaned_text = re.sub(
                r'<\s*thought\s*>.*?(?:<\s*/\s*thought\s*>|$)',
                '',
                text,
                flags=re.DOTALL | re.IGNORECASE
            )
            cleaned_text = re.sub(
                r'<\s*/?\s*(thought|final_answer)\s*>',
                '',
                cleaned_text,
                flags=re.IGNORECASE
            )
            answer_content = cleaned_text.strip()
        return {"thought": thought_content, "final_answer": answer_content}

    @staticmethod
    def extract_json_from_text(text):
        """
        通用 JSON 提取方法：用于解析审计引擎返回的 JSON 结果。
        """
        if not text:
            return {"score": 0, "decision": "Discard", "parse_error": True}

        try:
            text = text.strip()
            parsed = JSONParser._try_parse_json(text)
            if parsed is not None:
                return parsed

            fenced_blocks = re.findall(r'```(?:json)?\s*(.*?)```', text, re.DOTALL | re.IGNORECASE)
            for block in fenced_blocks:
                parsed = JSONParser._try_parse_json(block.strip())
                if parsed is not None:
                    return parsed

            parsed = JSONParser._scan_first_json(text)
            if parsed is not None:
                return parsed
        except Exception:
            pass
        return {"raw_text": text, "parse_error": True}
