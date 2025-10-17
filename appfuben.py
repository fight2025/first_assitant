import os
import logging
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader, PDFPlumberLoader, UnstructuredPDFLoader,TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.prompts import PromptTemplate
from langchain.schema import Document
import requests
import json
import shutil  # 新增导入
from langchain.memory import ConversationBufferWindowMemory


# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EconomicsQAAssistant:
    def __init__(self, model_name: str = "deepseek-r1:1.5b", persist_directory: str = "./vector_store",memory_window: int = 5):
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.vector_store = None
        self.embeddings = None
        self.ollama_url = "http://localhost:11434/api/generate"
        self.memory_window = memory_window

        # 初始化嵌入模型
        self._initialize_embeddings()
        # 初始化记忆模块
        self.memory = ConversationBufferWindowMemory(
            k=memory_window,  # 保留最近5轮对话
            return_messages=True,
            memory_key="chat_history",
            output_key="answer"
        )

        # 经济领域特定的prompt模板
        self.qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""你是一个专业的经济学助手，专门回答经济学相关的问题。请根据提供的背景信息，用专业但易懂的语言回答用户的经济学问题。
            背景信息：
            {这是一个基于图书馆的智能问答助手}
            
            对话历史：
            {history}
            
            用户问题：{question}
            1. 基于背景信息和对话历史提供准确的经济学解释
            2. 如果当前问题与对话历史相关，请保持回答的连贯性
            3. 如果问题涉及经济概念，请给出清晰的定义
            4. 如果涉及数据分析，请提供逻辑推理过程
            5. 如果背景信息不足，请基于你的经济学知识回答，但要说明这一点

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

        # 支持的文件类型
        supported_extensions = ['.pdf', '.txt', '.md','.docx']

        for file_name in os.listdir(knowledge_base_path):
            file_path = os.path.join(knowledge_base_path, file_name)
            file_ext = os.path.splitext(file_name)[1].lower()

            if file_ext not in supported_extensions:
                continue

            try:
                logger.info(f"正在加载文件: {file_name}")

                if file_ext == '.pdf':
                    # 尝试不同的PDF加载器
                    try:
                        # 方法1: 使用PyPDFLoader
                        loader = PyPDFLoader(file_path)
                        docs = loader.load()
                        logger.info(f"PyPDFLoader 加载 {len(docs)} 页")
                    except Exception as e1:
                        try:
                            # 方法2: 使用PDFPlumberLoader
                            loader = PDFPlumberLoader(file_path)
                            docs = loader.load()
                            logger.info(f"PDFPlumberLoader 加载 {len(docs)} 页")
                        except Exception as e2:
                            # 方法3: 使用UnstructuredPDFLoader
                            loader = UnstructuredPDFLoader(file_path)
                            docs = loader.load()
                            logger.info(f"UnstructuredPDFLoader 加载 {len(docs)} 个元素")

                elif file_ext == '.docx':
                    # 使用Docx2txtLoader加载Word文档
                    loader = Docx2txtLoader(file_path)
                    docs = loader.load()
                    logger.info(f"Docx2txtLoader 加载完成")
                elif file_ext == '.txt':
                    loader = TextLoader(file_path, encoding='utf-8')
                    docs = loader.load()
                    logger.info(f"TextLoader 加载完成")

                # 检查文档内容
                if docs:
                    total_text_length = sum(len(doc.page_content.strip()) for doc in docs)
                    logger.info(f"文件 {file_name} 提取到 {total_text_length} 字符")

                    if total_text_length == 0:
                        logger.warning(f"文件 {file_name} 没有提取到文本内容")
                        # 跳过空文档
                        continue

                    # 添加元数据
                    for doc in docs:
                        doc.metadata['source'] = file_name
                        doc.metadata['file_type'] = file_ext

                    documents.extend(docs)
                    logger.info(f"成功添加文件 {file_name}, 当前总文档数: {len(documents)}")
                else:
                    logger.warning(f"文件 {file_name} 没有加载到任何内容")

            except Exception as e:
                logger.error(f"加载文档 {file_name} 时出错: {e}")
                continue

        logger.info(f"总共加载 {len(documents)} 个文档")
        return documents

    def create_vector_store(self, documents: List[Document]):
        """创建向量数据库"""
        if not documents:
            logger.warning("没有文档可处理")
            return None

        # 先删除现有的向量数据库（如果存在）
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
            logger.info(f"删除旧的向量数据库: {self.persist_directory}")

        # 文本分割
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )

        splits = text_splitter.split_documents(documents)
        logger.info(f"文档分割完成，共 {len(splits)} 个片段")

        # 检查分割后的内容
        for i, split in enumerate(splits[:3]):  # 只检查前3个
            logger.info(f"片段 {i + 1}: {split.page_content[:100]}...")

        # 创建向量存储
        try:
            self.vector_store = Chroma.from_documents(
                documents=splits,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
            self.vector_store.persist()

            # 验证创建结果
            collection_count = self.vector_store._collection.count()
            logger.info(f"向量数据库创建完成，包含 {collection_count} 个向量")

            return self.vector_store

        except Exception as e:
            logger.error(f"创建向量数据库失败: {e}")
            return None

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

    def retrieve_relevant_documents(self, query: str, k: int = 3) -> List[Document]:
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
                context_parts.append(f"[文档{i + 1}] {content}")

        return "\n".join(context_parts) if context_parts else "暂无相关背景信息"

    def format_chat_history(self) -> str:
        """格式化对话历史"""
        try:
            chat_history = self.memory.load_memory_variables({}).get("chat_history", [])
            if not chat_history:
                return "暂无对话历史"

            formatted_history = []
            for i, message in enumerate(chat_history):
                role = "用户" if message.type == "human" else "助手"
                content = message.content
                formatted_history.append(f"{role}: {content}")

            return "\n".join(formatted_history[-self.memory_window * 2:])  # 保留最近N轮

        except Exception as e:
            logger.error(f"格式化对话历史失败: {e}")
            return "对话历史格式化错误"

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

        if use_memory:
            try:
                self.memory.save_context({"question": question}, {"answer": answer})
            except Exception as e:
                logger.error(f"保存对话记忆失败: {e}")

        # 返回结果
        return {
            "question": question,
            "answer": answer,
            "context_sources": [doc.metadata for doc in relevant_docs],
            "context_count": len(relevant_docs),
            "used_memory": use_memory,
            "memory_turns": len(self.memory.chat_history.messages) // 2 if use_memory else 0
        }

    def clear_memory(self):
        """清空对话记忆"""
        try:
            # 重新初始化记忆模块
            self.memory = ConversationBufferWindowMemory(
                k=self.memory_window,
                return_messages=True,
                memory_key="chat_history",
                output_key="answer"
            )
            logger.info("对话记忆已清空")
        except Exception as e:
            logger.error(f"清空记忆失败: {e}")

    def get_memory_stats(self) -> Dict:
        """获取记忆统计信息"""
        try:
            chat_history = self.memory.load_memory_variables({}).get("chat_history", [])
            return {
                "total_turns": len(chat_history) // 2,
                "max_turns": self.memory_window,
                "human_messages": len([m for m in chat_history if m.type == "human"]),
                "ai_messages": len([m for m in chat_history if m.type == "ai"])
            }
        except Exception as e:
            logger.error(f"获取记忆统计失败: {e}")
            return {"total_turns": 0, "max_turns": self.memory_window}

def initialize_assistant():
    """初始化助手"""
    assistant = EconomicsQAAssistant()

    # 检查向量数据库是否存在且不为空
    vector_store = None
    if os.path.exists(assistant.persist_directory):
        try:
            vector_store = assistant.load_vector_store()
            collection_count = vector_store._collection.count()
            if collection_count == 0:
                logger.warning("向量数据库为空，重新构建...")
                vector_store = None
        except Exception as e:
            logger.warning(f"加载向量数据库失败: {e}")
            vector_store = None

    if not vector_store:
        logger.info("开始构建知识库...")
        # 加载文档并创建向量数据库
        documents = assistant.load_documents()
        if documents:
            assistant.create_vector_store(documents)
            # 重新加载向量数据库
            assistant.load_vector_store()
        else:
            logger.warning("知识库目录中没有找到可用的文档")

    return assistant


def main():
    """主函数 - 命令行交互界面"""
    print("=" * 60)
    print("       经济领域智能问答助手")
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
        print("\n您可以开始提问经济学相关的问题了...")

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