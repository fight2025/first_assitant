import streamlit as st
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import EconomicsQAAssistant, initialize_assistant

# 页面配置
st.set_page_config(
    page_title="经济问答助手 (带记忆)",
    page_icon="🧠",
    layout="wide"
)


# 初始化助手
@st.cache_resource
def load_assistant():
    try:
        assistant = initialize_assistant()
        return assistant
    except Exception as e:
        st.error(f"助手初始化失败: {e}")
        return None


def main():
    st.title("🧠 经济领域智能问答助手 (带记忆功能)")
    st.markdown("基于 DeepSeek-R1 1.5B 模型 + RAG 技术 + 对话记忆")

    # 初始化会话状态
    if "assistant_initialized" not in st.session_state:
        st.session_state.assistant_initialized = False
    if "memory_enabled" not in st.session_state:
        st.session_state.memory_enabled = True

    # 侧边栏
    with st.sidebar:
        st.header("配置")
        st.info("确保 Ollama 服务正在运行")

        # 记忆设置
        st.subheader("记忆设置")
        memory_enabled = st.toggle("启用对话记忆", value=True, key="memory_enabled")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("清空记忆"):
                if "assistant" in st.session_state:
                    st.session_state.assistant.clear_memory()
                    st.success("对话记忆已清空!")
                    st.rerun()
        with col2:
            if st.button("重新加载"):
                st.cache_resource.clear()
                st.session_state.assistant_initialized = False
                st.rerun()

        # 记忆统计
        if "assistant" in st.session_state:
            stats = st.session_state.assistant.get_memory_stats()
            st.metric("对话轮数", f"{stats['total_turns']}/{stats['max_turns']}")

        st.markdown("---")
        st.subheader("使用说明")
        st.write("""
        - 💬 启用记忆可获得连贯对话体验
        - 🧹 可随时清空对话记忆
        - 📚 基于经济学知识库回答
        """)

    # 主界面
    assistant = load_assistant()
    if assistant is None:
        st.error("无法初始化助手，请检查控制台错误信息")
        return

    # 保存助手实例到会话状态
    if not st.session_state.assistant_initialized:
        st.session_state.assistant = assistant
        st.session_state.assistant_initialized = True

    # 显示对话历史
    st.subheader("💬 当前对话")

    # 获取并显示记忆内容
    if st.session_state.memory_enabled:
        chat_history = st.session_state.assistant.format_chat_history()
        if chat_history != "暂无对话历史":
            with st.expander("查看对话记忆", expanded=True):
                st.text_area("记忆内容", chat_history, height=200, label_visibility="collapsed")
        else:
            st.info("暂无对话记忆，开始对话后记忆功能将自动记录")
    else:
        st.warning("对话记忆功能已禁用")

    st.markdown("---")

    # 问题输入区域
    st.subheader("💭 提问")

    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input(
            "请输入经济学问题:",
            placeholder="例如：请解释通货膨胀的成因...",
            key="question_input"
        )
    with col2:
        st.write("")  # 垂直间距
        ask_button = st.button("提问", type="primary", use_container_width=True)

    # 示例问题
    st.markdown("**💡 示例问题:**")
    example_cols = st.columns(4)
    example_questions = [
        "什么是通货膨胀？",
        "GDP如何计算？",
        "货币政策工具有哪些？",
        "解释供需关系"
    ]

    for col, example_q in zip(example_cols, example_questions):
        with col:
            if st.button(example_q, use_container_width=True):
                st.session_state.question_input = example_q
                st.rerun()

    # 处理提问
    if ask_button and question:
        with st.spinner("正在检索知识并生成回答..."):
            try:
                # 使用记忆设置
                use_memory = st.session_state.memory_enabled
                result = st.session_state.assistant.ask_economics_question(question, use_memory=use_memory)

                # 显示回答
                st.markdown("---")
                st.subheader("🤖 助手回答")
                st.write(result["answer"])

                # 显示参考信息
                with st.expander("📚 参考信息"):
                    if result["context_sources"]:
                        st.write(f"参考了 {result['context_count']} 个相关知识片段")
                        for i, source in enumerate(result["context_sources"]):
                            source_name = source.get('source', '未知来源')
                            st.write(f"来源 {i + 1}: {os.path.basename(source_name)}")
                    else:
                        st.info("本次回答主要基于模型的通用知识")

                    if result["used_memory"]:
                        st.success(f"💭 使用了 {result['memory_turns']} 轮对话记忆")
                    else:
                        st.info("🔒 本次回答未使用对话记忆")

            except Exception as e:
                st.error(f"处理问题时出错: {e}")
                st.info("请确保: 1) Ollama服务正在运行 2) 模型已下载")


if __name__ == "__main__":
    main()