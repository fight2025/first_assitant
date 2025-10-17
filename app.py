import os
import logging
import requests
from typing import List, Dict
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.schema import HumanMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader, TextLoader, PDFPlumberLoader
# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EconomicsQAAssistant:
    def __init__(self, model_name: str = "deepseek-r1:1.5b", persist_directory: str = "./vector_store", memory_window: int = 5):
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.vector_store = None
        self.embeddings = None
        self.ollama_url = "http://localhost:11434/api/generate"
        self.memory_window = memory_window
        self.chat_history = ChatMessageHistory()  # 使用ChatMessageHistory管理记忆

        # 初始化嵌入模型
        self._initialize_embeddings()

        # 经济领域特定的prompt模板（带记忆）
        self.qa_prompt_with_memory = PromptTemplate(
            input_variables=["context", "question", "chat_history"],
            template="""你是一个专业的经济学助手，专门回答经济学相关的问题。请根据提供的背景信息和对话历史，用专业但易懂的语言回答用户的经济学问题。
            背景信息：
{context}

对话历史：
{chat_history}

当前问题：{question}

请按照以下要求回答：
1. 基于背景信息和对话历史提供准确的经济学解释
2. 如果当前问题与对话历史相关，请保持回答的连贯性
3. 如果问题涉及经济概念，请给出清晰的定义
4. 如果涉及数据分析，请提供逻辑推理过程
5. 如果背景信息不足，请基于你的经济学知识回答，但要说明这一点

请确保回答与之前的对话保持连贯，如果用户的问题是基于之前讨论的延续，请相应地进行回应。

专业回答："""
        )

    def _initialize_embeddings(self):
        """初始化嵌入模型"""
        try:
            model_path = "./all-MiniLM-L6-v2"
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_path,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': False}
            )
        except Exception as e:
            logger.error(f"嵌入模型初始化失败: {e}")
            raise

    def load_documents(self, knowledge_base_path: str = "./knowledge_base"):
        """加载知识库文档"""
        documents = []

        if not os.path.exists(knowledge_base_path):
            os.makedirs(knowledge_base_path)
            logger.info(f"创建知识库目录: {knowledge_base_path}")
            return documents

        for file_name in os.listdir(knowledge_base_path):
            file_path = os.path.join(knowledge_base_path, file_name)
            file_ext = os.path.splitext(file_name)[1].lower()

            try:
                if file_ext == '.pdf':
                    # 优先使用PDFPlumberLoader
                    try:
                        loader = PDFPlumberLoader(file_path)
                        docs = loader.load()
                        logger.info(f"使用PDFPlumberLoader加载: {file_name}, 得到 {len(docs)} 页")
                    except Exception as e:
                        logger.warning(f"PDFPlumberLoader失败: {e}, 尝试PyPDFLoader")
                        loader = PyPDFLoader(file_path)
                        docs = loader.load()

                    if docs and len(docs) > 0:
                        total_text_length = sum(len(doc.page_content) for doc in docs)
                        logger.info(f"文档 {file_name} 提取的总文本长度: {total_text_length} 字符")
                        documents.extend(docs)

                elif file_ext == '.txt':
                    loader = TextLoader(file_path, encoding='utf-8')
                    docs = loader.load()
                    documents.extend(docs)
                    logger.info(f"加载文本文档: {file_name}")

            except Exception as e:
                logger.error(f"加载文档 {file_name} 时出错: {e}")
                continue

        return documents

    def create_vector_store(self, documents: List[Document]):
        """创建向量数据库"""
        if not documents:
            logger.warning("没有文档可处理")
            return None

        # 文本分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", "、", ""]
        )

        splits = text_splitter.split_documents(documents)
        logger.info(f"文档分割完成，共 {len(splits)} 个片段")

        # 创建向量存储
        self.vector_store = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        self.vector_store.persist()
        logger.info(f"向量数据库创建完成，保存至 {self.persist_directory}")

        return self.vector_store

    def load_vector_store(self):
        """加载现有的向量数据库"""
        if os.path.exists(self.persist_directory):
            self.vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
            collection_count = self.vector_store._collection.count()
            logger.info(f"向量数据库加载成功，包含 {collection_count} 个向量")
            return self.vector_store
        else:
            logger.warning("向量数据库不存在，请先创建")
            return None


    def query_ollama(self, prompt: str) -> str:
        """查询Ollama模型"""
        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False
            }

            response = requests.post(
                self.ollama_url,
                json=payload,
                timeout=600
            )
            response.raise_for_status()

            result = response.json()
            return result.get("response", "抱歉，我没有得到有效的回复。")

        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API请求失败: {e}")
            return f"请求模型时出错: {e}"
        except Exception as e:
            logger.error(f"处理模型响应时出错: {e}")
            return f"处理响应时出错: {e}"

    def retrieve_relevant_documents(self, query: str, k: int = 5) -> List[Document]:
        """检索相关文档"""
        if not self.vector_store:
            logger.warning("向量数据库未初始化")
            return []

        try:
            docs = self.vector_store.similarity_search(query, k=k)
            return docs
        except Exception as e:
            logger.error(f"文档检索失败: {e}")
            return []
    def format_context(self, documents: List[Document]) -> str:
        """格式化检索到的文档为上下文"""
        context_parts = []
        for i, doc in enumerate(documents):
            content = doc.page_content.replace('\n', ' ').strip()
            if content:
                context_parts.append(f"[文档{i+1}] {content}")

        return "\n".join(context_parts) if context_parts else "暂无相关背景信息"

    def format_chat_history(self) -> str:
        """格式化对话历史"""
        if not self.chat_history.messages:
            return "暂无对话历史"

        formatted_history = []
        # 只保留最近 memory_window 轮对话
        messages = self.chat_history.messages[-self.memory_window*2:]
        for message in messages:
            if isinstance(message, HumanMessage):
                formatted_history.append(f"用户: {message.content}")
            elif isinstance(message, AIMessage):
                formatted_history.append(f"助手: {message.content}")

        return "\n".join(formatted_history)

    def ask_economics_question(self, question: str, use_memory: bool = True) -> Dict:
        """回答经济学问题"""
        logger.info(f"处理问题: {question}")

        # 检索相关文档
        relevant_docs = self.retrieve_relevant_documents(question)
        context = self.format_context(relevant_docs)

        # 构建prompt
        if use_memory:
            chat_history = self.format_chat_history()
            formatted_prompt = self.qa_prompt_with_memory.format(
                context=context,
                chat_history=chat_history,
                question=question
            )
        else:
            formatted_prompt = self.qa_prompt.format(
                context=context,
                question=question
            )

        # 调用模型
        logger.info("调用Ollama模型生成回答...")
        answer = self.query_ollama(formatted_prompt)

        # 保存到记忆
        if use_memory:
            try:
                self.chat_history.add_user_message(question)
                self.chat_history.add_ai_message(answer)
            except Exception as e:
                logger.error(f"保存对话记忆失败: {e}")

        # 返回结果
        return {
            "question": question,
            "answer": answer,
            "context_sources": [doc.metadata for doc in relevant_docs],
            "context_count": len(relevant_docs),
            "used_memory": use_memory,
            "memory_turns": len(self.chat_history.messages) // 2
        }

    def clear_memory(self):
        """清空对话记忆"""
        self.chat_history.clear()
        logger.info("对话记忆已清空")

    def get_memory_stats(self) -> Dict:
        """获取记忆统计信息"""
        human_count = len([m for m in self.chat_history.messages if isinstance(m, HumanMessage)])
        ai_count = len([m for m in self.chat_history.messages if isinstance(m, AIMessage)])

        return {
            "total_turns": min(human_count, ai_count),
            "max_turns": self.memory_window,
            "human_messages": human_count,
            "ai_messages": ai_count
        }

def initialize_assistant():
    """初始化助手"""
    assistant = EconomicsQAAssistant()

    # 尝试加载现有的向量数据库
    vector_store = assistant.load_vector_store()

    if not vector_store:
        logger.info("开始构建知识库...")
        documents = assistant.load_documents()
        if documents:
            assistant.create_vector_store(documents)
        else:
            logger.warning("知识库目录中没有找到文档，将仅使用模型的基础知识")

    return assistant

def main():
    """主函数 - 命令行交互界面"""
    print("=" * 60)
    print("       经济领域智能问答助手 (带记忆功能)")
    print("       基于 DeepSeek-R1 1.5B")
    print("=" * 60)

    try:
        assistant = initialize_assistant()
        print("✅ 助手初始化完成！")
        print(f"🗣️  记忆窗口: {assistant.memory_window} 轮对话")
        print("\n命令说明:")
        print("  - 输入 'clear' 或 '清空' 来清除对话记忆")
        print("  - 输入 'memory' 或 '记忆' 查看当前记忆状态")
        print("  - 输入 'quit' 或 '退出' 结束对话")
        print("\n您可以开始提问经济学相关的问题了...\n")

        while True:
            question = input("🙋 您的问题: ").strip()

            if question.lower() in ['quit', '退出', 'exit']:
                print("再见！")
                break
            elif question.lower() in ['clear', '清空']:
                assistant.clear_memory()
                print("✅ 对话记忆已清空")
                continue
            elif question.lower() in ['memory', '记忆']:
                stats = assistant.get_memory_stats()
                print(f"📊 记忆统计: {stats['total_turns']}/{stats['max_turns']} 轮对话")
                history = assistant.format_chat_history()
                print("📝 对话历史:")
                print(history if history != "暂无对话历史" else "  暂无历史记录")
                continue

            if not question:
                continue

            # 处理问题
            result = assistant.ask_economics_question(question)

            print(f"\n🤖 助手回答:")
            print(f"{result['answer']}")
            print(f"\n📚 参考了 {result['context_count']} 个相关知识片段")
            if result['used_memory']:
                print(f"💭 使用了 {result['memory_turns']} 轮对话记忆")
            print("-" * 50)

    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        print("请确保:")
        print("1. Ollama 服务正在运行 (ollama serve)")
        print("2. DeepSeek-R1 1.5B 模型已下载 (ollama pull deepseek-r1:1.5b)")

if __name__ == "__main__":
    main()