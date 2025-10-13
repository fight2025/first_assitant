import os
import logging
from typing import List, Dict
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.schema import Document
import requests
import json

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EconomicsQAAssistant:
    def __init__(self, model_name: str = "deepseek-r1:1.5b", persist_directory: str = "./vector_store"):
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.vector_store = None
        self.embeddings = None
        self.ollama_url = "http://localhost:11434/api/generate"

        # 初始化嵌入模型
        self._initialize_embeddings()

        # 经济领域特定的prompt模板
        self.qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""你是一个专业的经济学助手，专门回答经济学相关的问题。请根据提供的背景信息，用专业但易懂的语言回答用户的经济学问题。
            背景信息：
            {context}
            用户问题：{question}
            
            请按照以下要求回答：
            1. 基于背景信息提供准确的经济学解释
            2. 如果问题涉及经济概念，请给出清晰的定义
            3. 如果涉及数据分析，请提供逻辑推理过程
            4. 如果背景信息不足，请基于你的经济学知识回答，但要说明这一点
            
            专业回答："""
        )

    def _initialize_embeddings(self):
        """初始化嵌入模型"""
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            logger.info("嵌入模型初始化成功")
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
        supported_extensions = ['.pdf', '.txt', '.md']

        for file_name in os.listdir(knowledge_base_path):
            file_path = os.path.join(knowledge_base_path, file_name)
            file_ext = os.path.splitext(file_name)[1].lower()

            try:
                if file_ext == '.pdf':
                    loader = PyPDFLoader(file_path)
                    docs = loader.load()
                    documents.extend(docs)
                    logger.info(f"加载PDF文档: {file_name}, 包含 {len(docs)} 页")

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
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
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
            logger.info("向量数据库加载成功")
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
                timeout=120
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
                timeout=120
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

    def ask_economics_question(self, question: str) -> Dict:
        """回答经济学问题"""
        logger.info(f"处理问题: {question}")

    def ask_economics_question(self, question: str) -> Dict:
        """回答经济学问题"""
        logger.info(f"处理问题: {question}")

        # 检索相关文档
        relevant_docs = self.retrieve_relevant_documents(question)
        context = self.format_context(relevant_docs)

        # 构建prompt
        formatted_prompt = self.qa_prompt.format(
            context=context,
            question=question
        )

        # 调用模型
        logger.info("调用Ollama模型生成回答...")
        answer = self.query_ollama(formatted_prompt)

        # 返回结果
        return {
            "question": question,
            "answer": answer,
            "context_sources": [doc.metadata for doc in relevant_docs],
            "context_count": len(relevant_docs)
        }


def initialize_assistant():
    """初始化助手"""
    assistant = EconomicsQAAssistant()

    # 尝试加载现有的向量数据库
    vector_store = assistant.load_vector_store()

    if not vector_store:
        logger.info("开始构建知识库...")
        # 加载文档并创建向量数据库
        documents = assistant.load_documents()
        if documents:
            assistant.create_vector_store(documents)
        else:
            logger.warning("知识库目录中没有找到文档，将仅使用模型的基础知识")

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
        print("\n您可以开始提问经济学相关的问题了...")
        print("输入 'quit' 或 '退出' 结束对话\n")

        while True:
            question = input("🙋 您的问题: ").strip()

            if question.lower() in ['quit', '退出', 'exit']:
                print("再见！")
                break

            if not question:
                continue

            # 处理问题
            result = assistant.ask_economics_question(question)

            print(f"\n🤖 助手回答:")
            print(f"{result['answer']}")
            print(f"\n📚 参考了 {result['context_count']} 个相关知识片段")
            print("-" * 50)

    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        print("请确保:")
        print("1. Ollama 服务正在运行 (ollama serve)")
        print("2. DeepSeek-R1 1.5B 模型已下载 (ollama pull deepseek-r1:1.5b)")


if __name__ == "__main__":
    main()