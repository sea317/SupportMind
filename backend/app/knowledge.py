"""Sample corpus ingestion, chunking and two explicit retrieval modes."""
# 导入 dataclass 装饰器，用于定义不可变的数据载体
from dataclasses import dataclass
# 导入 sha256，用于根据语料与模型生成稳定的集合名摘要
from hashlib import sha256
# 导入 Path，用于目录遍历与文件读取
from pathlib import Path
# 导入正则模块，用于按标题切分、提取词元
import re
# 导入 Counter，用于统计词频特征
from collections import Counter
# 导入数学模块，用于计算向量范数
import math
# 导入 Protocol，用于定义检索器的结构化接口
from typing import Protocol

# 导入 LangChain 递归字符文本切分器，用于把长文切成小块
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 导入配置类，MilvusRetriever 需要读取嵌入与连接参数
from .config import Settings


# 文档块数据结构；frozen=True 保证不可变
@dataclass(frozen=True)
class Chunk:
    # 文档块唯一 ID，格式为 “文件名:序号”
    chunk_id: str
    # 所属文档标题
    title: str
    # 来源文件名
    filename: str
    # 文档块正文
    text: str


# 检索命中结果：文档块 + 相似度分数
@dataclass(frozen=True)
class Hit:
    # 命中的文档块
    chunk: Chunk
    # 相似度分数，越大越相关
    score: float


# 检索器接口协议：只需实现 search 与 close 两个方法即可互换
class Retriever(Protocol):
    # 根据问题检索前 k 条命中结果
    def search(self, question: str, k: int) -> list[Hit]: ...
    # 释放检索器持有的资源
    def close(self) -> None: ...


# 加载目录下所有 Markdown 文档并切分为文档块
def load_chunks(directory: Path) -> list[Chunk]:
    """Preserve heading-level context; split long sections further."""
    # 创建递归字符切分器：每块约 500 字符、相邻块重叠 60 字符
    splitter = RecursiveCharacterTextSplitter(
        # 块大小与重叠长度
        chunk_size=500, chunk_overlap=60,
        # 切分优先级：段落 > 换行 > 中文句号/分号/逗号 > 空格 > 逐字符
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    # 创建用于收集全部文档块的列表
    chunks = []
    # 遍历目录下按文件名排序的所有 .md 文件
    for path in sorted(directory.glob("*.md")):
        # 读取文件内容（兼容 BOM），并去除首尾空白
        raw = path.read_text(encoding="utf-8-sig").strip()
        # 跳过空文件
        if not raw:
            # 空文件不产生任何块
            continue
        # 按行拆分原始内容
        lines = raw.splitlines()
        # 第一行（去掉 # 前缀）作为文档标题
        title = lines[0].lstrip("# ").strip()
        # 去除标题行后，按二级标题（##）切分成多个小节
        sections = re.split(r"(?m)^##\s+", "\n".join(lines[1:]))
        # 每个文件内部的块序号计数器
        index = 0
        # 逐个处理小节
        for section in sections:
            # 跳过纯空白的小节
            if not section.strip():
                # 空小节不产生任何块
                continue
            # 把标题与正文拼接后，再按块大小与分隔符进一步切分
            for text in splitter.split_text(f"{title}\n{section.strip()}"):
                # 序号自增，保证同一文件内块 ID 唯一
                index += 1
                # 生成块并加入列表：ID 由“文件名:序号”构成
                chunks.append(Chunk(f"{path.stem}:{index}", title, path.name, text))
    # 若没有加载到任何块，说明数据目录为空或格式不对
    if not chunks:
        # 抛出错误提示检查数据目录
        raise ValueError("No knowledge chunks found")
    # 返回全部文档块
    return chunks


# 文本特征提取：英文/数字按词，中文按相邻两字组成 bigram
def features(text: str) -> Counter:
    """Tiny lexical baseline: Latin words and Chinese character bigrams."""
    # 提取小写英文单词和数字串
    words = re.findall(r"[a-z0-9]+", text.lower())
    # 提取连续中文片段
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        # 把每个中文片段拆成相邻两字的组合（bigram）
        words.extend(run[i:i + 2] for i in range(len(run) - 1))
        # 单字片段没有 bigram，单独作为一个特征保留
        if len(run) == 1:
            # 追加该单字
            words.append(run)
    # 返回词频统计（词 -> 出现次数）
    return Counter(words)


# 演示用检索器：基于词频余弦相似度，纯离线，不依赖模型与向量库
class DemoRetriever:
    """Offline baseline for validating API flow; not semantic vector search."""
    # 初始化：预先计算每个文档块的特征，避免每次检索重复计算
    def __init__(self, chunks: list[Chunk]):
        # 保存 (文档块, 特征 Counter) 列表
        self.items = [(chunk, features(chunk.text)) for chunk in chunks]

    # 检索：计算问题与每个块的特征余弦相似度并取前 k 条
    def search(self, question: str, k: int) -> list[Hit]:
        # 计算问题的词频特征
        query = features(question)
        # 计算问题特征向量的欧氏范数
        norm_q = math.sqrt(sum(value ** 2 for value in query.values()))
        # 问题没有任何有效特征时，直接返回空结果
        if not norm_q:
            # 无法计算相似度，返回空列表
            return []
        # 收集命中的结果
        hits = []
        # 遍历每个文档块及其特征
        for chunk, terms in self.items:
            # 计算点积（问题与文档共现特征的加权乘积）
            overlap = sum(count * terms[term] for term, count in query.items())
            # 计算文档块特征向量的欧氏范数
            norm_d = math.sqrt(sum(value ** 2 for value in terms.values()))
            # 仅在既有共现特征、文档范数又非零时计算余弦相似度
            if overlap and norm_d:
                # 余弦相似度 = 点积 / (两向量范数之积)，加入结果
                hits.append(Hit(chunk, overlap / (norm_q * norm_d)))
        # 按分数降序排序，截取前 k 条
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]

    # 演示检索器无需释放资源，提供空实现以统一接口
    def close(self) -> None:
        # 无资源可释放
        pass


# Milvus 检索器：真实语义向量检索，按语料与模型生成稳定集合名
class MilvusRetriever:
    """Real dense retrieval. Reuses the index for identical corpus/model."""
    # 初始化：构建嵌入客户端与 Milvus 客户端，并确保集合已就绪
    def __init__(self, chunks: list[Chunk], settings: Settings):
        # 延迟导入 OpenAI 兼容嵌入客户端（仅在 milvus 模式需要）
        from langchain_openai import OpenAIEmbeddings
        # 延迟导入 Milvus 客户端（仅在 milvus 模式需要）
        from pymilvus import MilvusClient

        # 创建嵌入客户端，指向配置中的嵌入服务
        self.embeddings = OpenAIEmbeddings(
            # 使用的嵌入模型名称
            model=settings.embedding_model,
            # 嵌入服务 API Key
            api_key=settings.embedding_api_key,
            # 嵌入服务基础地址（OpenAI 兼容）
            base_url=settings.embedding_base_url,
            # 关闭按上下文长度自动分批的检查，避免与部分兼容服务冲突
            check_embedding_ctx_length=False,
            # 每次请求最多嵌入 10 条文本，降低单次负载
            chunk_size=10,
            # 单次请求超时 30 秒
            request_timeout=30,
            # 失败最多重试 1 次
            max_retries=1,
        )
        # 组装 Milvus 客户端参数：地址与超时
        options = {"uri": settings.milvus_uri, "timeout": 30}
        # 若配置了令牌，则加入鉴权参数
        if settings.milvus_token:
            # 带上 Milvus 访问令牌
            options["token"] = settings.milvus_token
        # 创建 Milvus 客户端连接
        self.client = MilvusClient(**options)
        # 用嵌入地址、嵌入模型和全部块内容计算摘要，保证同一语料/模型复用同一索引
        digest = sha256((settings.embedding_base_url + "\0" + settings.embedding_model + "\0" +
                         # 将每个块的 ID 与正文拼接，作为摘要输入的一部分
                         "\n".join(f"{c.chunk_id}\0{c.text}" for c in chunks)).encode()).hexdigest()[:16]
        # 以摘要为后缀生成集合名，避免不同语料/模型互相污染
        self.collection = f"supportmind_day1_{digest}"
        # 准备集合并处理异常，确保失败时释放连接
        try:
            # 仅当集合不存在时才进行向量化与建库
            if not self.client.has_collection(self.collection):
                # 批量计算全部文档块的嵌入向量
                vectors = self.embeddings.embed_documents([c.text for c in chunks])
                # 校验返回向量数量与内容是否异常
                if len(vectors) != len(chunks) or not vectors or not vectors[0]:
                    # 向量不完整或为空时立即报错，避免写入脏数据
                    raise RuntimeError("Embedding service returned unexpected vectors")
                # 创建集合：向量维度取首条向量长度
                self.client.create_collection(
                    # 集合名称
                    collection_name=self.collection,
                    # 向量维度
                    dimension=len(vectors[0]), metric_type="COSINE", auto_id=False,
                    # 强一致性，保证写入后可立即检索到
                    consistency_level="Strong", enable_dynamic_field=True,
                )
                # 写入数据；若写入失败则回滚删除刚创建的集合
                try:
                    # 插入全部文档块及其向量；id 从 1 开始编号
                    self.client.insert(collection_name=self.collection, data=[
                        # 每条记录包含主键、向量及块的元数据与正文
                        {"id": n, "vector": vec, "chunk_id": c.chunk_id,
                         "title": c.title, "filename": c.filename, "text": c.text}
                        # 将文档块、向量与从 1 开始的序号一一对应
                        for n, (c, vec) in enumerate(zip(chunks, vectors), start=1)
                    ])
                    # 刷新集合，确保数据落盘并可被检索
                    self.client.flush(self.collection)
                # 插入或刷新失败时执行清理
                except Exception:
                    # 只清理本次新建的集合，避免误删已存在的索引
                    self.client.drop_collection(self.collection)
                    # 重新抛出异常，交由上层处理
                    raise
            # 把集合加载到内存，准备响应检索请求
            self.client.load_collection(self.collection)
        # 初始化过程中出现任何异常时，先关闭客户端再抛出
        except Exception:
            # 释放 Milvus 客户端连接
            self.client.close()
            # 向上抛出原始异常，便于定位问题
            raise

    # 检索：把问题向量化后到 Milvus 中做近邻搜索
    def search(self, question: str, k: int) -> list[Hit]:
        # 计算问题的查询向量
        vector = self.embeddings.embed_query(question)
        # 在集合中按余弦相似度检索前 k 条
        results = self.client.search(
            # 检索目标集合
            collection_name=self.collection, data=[vector], limit=k,
            # 相似度度量方式为余弦
            search_params={"metric_type": "COSINE", "params": {}},
            # 需要返回的元数据字段
            output_fields=["chunk_id", "title", "filename", "text"],
            # 强一致性，保证读到最新写入的数据
            consistency_level="Strong",
        )
        # 把 Milvus 返回的实体字段转换为 Chunk，并封装为 Hit 列表
        return [Hit(Chunk(**{key: item["entity"][key] for key in ("chunk_id", "title", "filename", "text")}),
                    # 把距离/相似度转为 float 作为分数
                    float(item["distance"])) for item in results[0]]

    # 关闭客户端连接，释放资源
    def close(self) -> None:
        # 调用 Milvus 客户端的关闭方法
        self.client.close()
