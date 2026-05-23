# 文件：Agent/core/profile/manager.py

import json
import os
from configs.settings import GENERAL_DOMAIN, PATH_CONFIG, PROFESSIONAL_DOMAINS, PROFILE_DIMENSIONS
from configs.prompts import PROFILE_ENUMS, PROFILE_VALUE_NORMALIZATION

class UserProfileManager:
    """
    画像管理器：负责用户画像的磁盘读写与物理隔离。
    """
    def __init__(self, user_id):
        # 1. 初始化时强制绑定用户 ID
        self.user_id = user_id
        
        # 2. 构建物理隔离的专属文件夹路径
        self.user_storage_dir = os.path.join(PATH_CONFIG["profiles"], user_id)
        os.makedirs(self.user_storage_dir, exist_ok=True)
        
        # 3. 锁定该用户的画像文件路径
        self.profile_path = os.path.join(self.user_storage_dir, "profile.json")
        
        # 4. 基于全局配置生成的初始模板 [cite: 485]
        self.DEFAULT_TEMPLATE = {
            "global_baseline": {
                attr: "default" for attr in PROFILE_DIMENSIONS["lifestyle"]
            },
            "domain_overrides": {},
            "voter_buffer": {} 
        }

    def _normalize_profile_value(self, attr, value):
        """将 LLM 近义词或枚举变体映射到当前标准画像值。"""
        raw = str(value or "").strip()
        if not raw or raw == "default":
            return "default"
        if raw in PROFILE_ENUMS.get(attr, []):
            return raw
        return PROFILE_VALUE_NORMALIZATION.get(attr, {}).get(raw.lower(), raw)

    def get_profile(self):
        """
        修改点：移除 user_id 参数。直接操作初始化时绑定的 profile_path。 
        """
        if os.path.exists(self.profile_path):
            try:
                with open(self.profile_path, 'r', encoding='utf-8') as f:
                    profile = json.load(f)
                    # 自动执行结构校验，确保字段落入当前画像枚举空间。
                    return self.validate_profile(profile)
            except (json.JSONDecodeError, IOError) as e:
                print(f"⚠️ 用户 {self.user_id} 画像读取失败，将重建默认画像: {e}")
        
        # 文件不存在或损坏则保存并返回默认值 
        self.save_profile(self.DEFAULT_TEMPLATE)
        return self.DEFAULT_TEMPLATE

    def save_profile(self, profile_data):
        """
        修改点：移除 user_id 参数。直接保存到初始化时确定的专属路径。 [cite: 488]
        """
        try:
            profile_data = self.validate_profile(profile_data)
            with open(self.profile_path, 'w', encoding='utf-8') as f:
                json.dump(profile_data, f, ensure_ascii=False, indent=2) 
        except IOError as e:
            print(f"❌ 无法保存用户 {self.user_id} 的画像: {e}")

    def validate_profile(self, profile):
        """
        校验结构：确保画像字段落入当前定义的维度与枚举空间。
        """
        if "global_baseline" not in profile:
            profile["global_baseline"] = self.DEFAULT_TEMPLATE["global_baseline"]

        legacy_lifestyle_attr_targets = {
            "communication_tone": "communication_register",
            "emotional_support_style": "affective_support",
            "task_initiative": "initiative_level",
            "feedback_pattern": "correction_style",
            "information_density": "default_detail",
            "verbosity_level": "social_presence",
        }
        legacy_lifestyle_special_cases = {
            ("communication_tone", "cheerleader"): ("social_presence", "expressive"),
        }

        global_profile = profile["global_baseline"]
        for old_attr, new_attr in legacy_lifestyle_attr_targets.items():
            old_val = global_profile.get(old_attr)
            if not old_val or old_val == "default":
                continue
            old_val_key = str(old_val).strip().lower()
            migrated = legacy_lifestyle_special_cases.get((old_attr, old_val_key))
            if migrated:
                new_attr, new_val = migrated
            else:
                new_val = self._normalize_profile_value(new_attr, old_val)
                if new_val not in PROFILE_ENUMS.get(new_attr, []):
                    continue
            if global_profile.get(new_attr, "default") == "default":
                global_profile[new_attr] = new_val
        
        profile["global_baseline"] = {
            attr: global_profile.get(attr, "default")
            for attr in PROFILE_DIMENSIONS["lifestyle"]
        }

        for attr in PROFILE_DIMENSIONS["lifestyle"]:
            if attr not in profile["global_baseline"]:
                profile["global_baseline"][attr] = "default"
            profile["global_baseline"][attr] = self._normalize_profile_value(
                attr,
                profile["global_baseline"][attr]
            )
            if profile["global_baseline"][attr] not in PROFILE_ENUMS.get(attr, []):
                profile["global_baseline"][attr] = "default"
        
        for key in ["domain_overrides", "voter_buffer"]:
            if key not in profile:
                profile[key] = {}

        # General 只表示通用场景，不应该承载专业向覆盖策略。
        # General 只表示通用场景，不应该承载专业向覆盖策略。
        professional_dims = set(PROFILE_DIMENSIONS["professional"])
        allowed_domain_keys = set(PROFESSIONAL_DOMAINS)
        clean_domain_overrides = {}
        for domain, traits in profile["domain_overrides"].items():
            if domain == GENERAL_DOMAIN or domain not in allowed_domain_keys or not isinstance(traits, dict):
                continue
            clean_traits = {}
            for attr, val in traits.items():
                normalized_val = self._normalize_profile_value(attr, val)
                if (
                    attr in professional_dims
                    and normalized_val in PROFILE_ENUMS.get(attr, [])
                    and normalized_val != "default"
                ):
                    clean_traits[attr] = normalized_val
            if clean_traits:
                clean_domain_overrides[domain] = clean_traits
        profile["domain_overrides"] = clean_domain_overrides

        clean_buffer = {}
        for key, votes in profile["voter_buffer"].items():
            key_str = str(key)
            if key_str.startswith(f"{GENERAL_DOMAIN}.") or "." not in key_str or not isinstance(votes, list):
                continue
            category, attr = key_str.rsplit(".", 1)
            if category == "global":
                allowed_attr = attr in PROFILE_DIMENSIONS["lifestyle"]
            else:
                allowed_attr = category in allowed_domain_keys and attr in professional_dims
            if not allowed_attr or attr not in PROFILE_ENUMS:
                continue

            clean_votes = []
            for vote in votes:
                if not isinstance(vote, dict):
                    continue
                val = self._normalize_profile_value(attr, vote.get("val"))
                if val not in PROFILE_ENUMS[attr]:
                    continue
                try:
                    conf = float(vote.get("conf", 0.0))
                except (TypeError, ValueError):
                    continue
                clean_votes.append({"val": val, "conf": max(0.0, min(conf, 1.0))})
            if clean_votes:
                clean_buffer[key_str] = clean_votes
        profile["voter_buffer"] = clean_buffer
                
        return profile
