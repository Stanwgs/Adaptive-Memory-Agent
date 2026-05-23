# 文件：Agent/main.py

import os
import traceback
from datetime import datetime

# 导入配置与核心组件
from configs.settings import PATH_CONFIG, DEBUG_MODE, DEFAULT_USER_ID
from core.controller import AgentController             
from core.memory.session import SessionMemory         
from core.profile.manager import UserProfileManager 
from core.profile.reflector import ProfileReflector
from utils.logger import InteractionLogger  
from core.llm.adapter import LLMAdapter                
from core.memory.vector_store import FadeMemStore      

def init_environment():
    """初始化必要的本地数据目录"""
    for path in PATH_CONFIG.values():
        os.makedirs(path, exist_ok=True)

def init_user_space(user_id):
    """确保用户的物理存储空间已就绪"""
    user_mem_path = os.path.join(PATH_CONFIG["memories"], user_id)
    user_prof_path = os.path.join(PATH_CONFIG["profiles"], user_id) # 如果画像也按用户分文件夹
    
    os.makedirs(user_mem_path, exist_ok=True)
    os.makedirs(user_prof_path, exist_ok=True) 
    return user_mem_path, user_prof_path

def main():
    # 0. 环境与配置初始化
    init_environment()

    # 模拟当前登录用户信息；默认使用中性本地用户，实验用户需显式指定/切换。
    current_user = (os.getenv("AGENT_USER_ID") or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
    init_user_space(current_user)
    
    # 1. 实例化核心组件
    llm_adapter = LLMAdapter()
    session = SessionMemory()
    profile_manager = UserProfileManager(current_user)
    memory_store = FadeMemStore(llm_adapter)
    # 加载该用户的历史记忆
    memory_store.load_from_disk(current_user)
    reflector = ProfileReflector(llm_adapter)
    logger = InteractionLogger(current_user)
    
    # 核心调度中心
    controller = AgentController(
        llm_adapter=llm_adapter,
        memory_store=memory_store,
        profile_reflector=reflector
    )
    
    # 加载用户画像，若不存在则创建默认画像
    user_profile = profile_manager.get_profile() 
    save_counter = 0
    
    print(f"🚀 [系统] 进化智能体已就绪 | 用户: {current_user} ")
    print("----------------------------------------------------------------")

    try:
        while True:
            # 阶段 A：获取用户输入
            user_input = input("\n👤 用户: ").strip()

            if user_input.startswith("切换用户"):
                try:
                    new_user = user_input.replace("切换用户", "").strip()
                    if not new_user:
                        print("⚠️ 请提供有效的用户名，例如：切换用户 local_user 或 切换用户 research_user")
                        continue
                    
                    # --- 核心修复：重新实例化所有与 ID 相关的组件 ---
                    print(f"🔄 正在保存当前状态并切换至用户: {new_user}...")
                    
                    # 保存旧用户数据
                    memory_store.save_to_disk(current_user)
                    # 更新当前用户 ID
                    current_user = new_user
                    init_user_space(current_user) # 确保新用户文件夹瞬间生成
                    # 重新绑定路径和实例（物理隔离的关键）[cite: 200, 201]
                    profile_manager = UserProfileManager(current_user)
                    user_profile = profile_manager.get_profile()
                    
                    memory_store = FadeMemStore(llm_adapter)
                    memory_store.load_from_disk(current_user)
                    
                    logger = InteractionLogger(current_user)
                    session.clear()
                    
                    # 重新注入调度中心
                    controller = AgentController(
                        llm_adapter=llm_adapter,
                        memory_store=memory_store,
                        profile_reflector=reflector
                    )
                    
                    print(f"✅ 已成功切换至用户 {current_user}。")
                    continue
                    
                except Exception as e:
                    print(f"❌ 切换失败: {e}")
                    continue
                
            if user_input.lower() in ['exit', 'quit', '退出']:
                print("👋 状态已保存，程序退出。")
                break
            if not user_input:
                continue

            if user_input.lower() == 'clear':
                session.clear()
                print("🧹 当前会话已清空。")
                continue

            # 阶段 B：执行核心逻辑（感知、检索、决策、生成）
            # 执行 controller.process，该方法内部已包含：
            # 1. 画像合成 2. 增强检索 3. 构造提示词 4. 调用 LLM 5. 解析推理链
            result = controller.process_cycle(
                user_input=user_input,
                session=session,
                current_user=current_user,
                current_profile=user_profile
            )

            # 获取处理结果
            final_answer = result.get("final_answer", "未能生成回答")
            thought_process = result.get("thought", {})
            retrieved_mems = result.get("retrieved", [])
            energy_trace = result.get("energy_trace", {})

            # 阶段 C：输出响应与推理链
            if DEBUG_MODE and thought_process:
                print(f"\n🧠 [思考链]: {thought_process}")
            print(f"\n🤖 助手: {final_answer}")

            previous_user_query = controller._previous_substantive_user_input(session)
            session.add(role="user", content=user_input)
            session.add(role="assistant", content=final_answer)

            if "updated_profile" in result:
                updated_data = result["updated_profile"]
                if isinstance(updated_data, tuple):
                    # 如果是元组，说明包含（画像, 能量快照）
                    user_profile, energy_trace = updated_data 
                else:
                    user_profile = updated_data
                profile_manager.save_profile(user_profile)
                if (session.get_turn_count()) % 5 == 0:
                    print("🔄 [系统] 画像自适应进化已完成并固化。")

            #存入长期向量记忆库，触发 FadeMem 演化逻辑
            item_to_save = {
                "query": user_input,
                "previous_query": previous_user_query,
                "response": result["final_answer"],
                "user_id": current_user,
                "domain": result.get("domain", "General"),
                "thought": result.get("thought", {}), # 传入思考链
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

            audit_info = memory_store.add(item_to_save, current_total_turns=session.get_turn_count())
             
            save_counter += 1
            if save_counter >= 5:
                memory_store.save_to_disk(current_user)
                save_counter = 0 # 重置计数器
                if DEBUG_MODE:
                    print(f"💾 [系统] 交互已达 5 轮，执行自动存档（检查点）。")
            # 阶段 D：交互日志固化（使用 utils/logger.py）
            # 记录用于后续分析和论文支撑的数据
            mem_snapshot = {
                "lml_count": len(retrieved_mems),
                "sml_turns": session.get_turn_count(),
                "total_vector_nodes": len(memory_store.data)
            }

            entry = logger.build_entry(
                user_input=user_input,
                response=result["final_answer"],
                system_prompt=result["system_prompt"],
                user_prompt=user_input,
                active_profile=result["active_profile"],
                retrieved=result["retrieved"],
                mem_snapshot=mem_snapshot,
                domain=result["domain"],
                thought_trace=result["thought"],
                audit_score=audit_info.get("score", 0) if audit_info else 0,
                audit_reason=audit_info.get("reason", "N/A") if audit_info else "N/A",
                sample_status=audit_info.get("sample_status", "unknown") if audit_info else "unknown",
                quality_flags=audit_info.get("quality_flags", []) if audit_info else [],
                train_eligible=audit_info.get("train_eligible", False) if audit_info else False
            )
            logger.log(entry)    

    except KeyboardInterrupt:
        print("\n⚠️ 收到强制停止信号，安全退出中...")
        memory_store.save_to_disk(current_user)

    except Exception as e:
        print(f"\n❌ 程序运行崩溃: {str(e)}")
        traceback.print_exc()
    finally:
        # 退出前最后的清理动作
        print("💾 正在执行最后的数据同步...")
        try:
            memory_store.save_to_disk(current_user)
        except Exception as e:
            print(f"❌ 最后同步失败: {e}")

if __name__ == "__main__":
    main()
