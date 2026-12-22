"""MySQL 售后工单数据访问层：校验字段、精确查询、幂等创建。"""
from datetime import datetime  # 用于判断查询结果中的时间字段并格式化
import re  # 用正则校验 request_key 是否为 64 位十六进制
from uuid import uuid4  # 生成工单编号中的随机部分，保证唯一

from pydantic import BaseModel, ConfigDict, Field, field_validator  # 声明输入模型并加字段级约束

from .database import DatabaseSettings, connect_db  # 数据库连接配置与统一的连接函数

# 工单状态码 → 中文展示文案；库内仍存英文枚举，对外返回时附带中文标签
STATUS_LABELS = {
    "pending": "待处理", "processing": "处理中",  # 新建工单默认 pending；人工受理后为 processing
    "waiting_info": "待补充", "resolved": "已解决",  # 等待用户补充资料 / 工单已完结
}


class TicketDraft(BaseModel):
    """工单参数校验：模型不能自行设定工单 ID、状态或创建时间。"""
    # 去除首尾空白；禁止未声明字段，防止模型自行塞入 ticket_id/status 等
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    model: str = Field(min_length=1, max_length=32)  # 产品型号，必填，1~32 字符
    issue: str = Field(min_length=2, max_length=1000)  # 问题描述，2~1000 字符
    attempted_steps: str = Field(min_length=2, max_length=1500)  # 已尝试的排查步骤，2~1500 字符
    contact: str = Field(min_length=2, max_length=200)  # 联系方式，2~200 字符

    @field_validator("model")  # 只针对 model 字段做一次规范化
    @classmethod
    def normalize_model(cls, value: str) -> str:
        return " ".join(value.upper().split())  # 转大写并压缩连续空白，统一型号写法以便与产品表精确匹配


def init_ticket_table(settings: DatabaseSettings | None = None) -> None:
    """创建工单表；产品表应已经由 app.database 初始化。"""
    conn = connect_db(settings)  # 建立连接（未传配置则使用默认配置）
    try:
        with conn.cursor() as cursor:  # 游标作为上下文管理器，退出时自动关闭
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    -- 主键：SM- 前缀 + 32 位大写十六进制，共 35 字符
                    ticket_id VARCHAR(35) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
                    -- 幂等键：工具调用参数的 SHA-256（64 位十六进制），唯一约束保证重复提交不新增工单
                    request_key CHAR(64) CHARACTER SET ascii COLLATE ascii_bin NOT NULL UNIQUE,
                    -- 产品型号：ascii 精确比较，并通过外键关联产品表 model
                    product_model VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
                    issue VARCHAR(1000) NOT NULL,  -- 问题描述
                    attempted_steps VARCHAR(1500) NOT NULL,  -- 用户已尝试的排查步骤
                    contact VARCHAR(200) NOT NULL,  -- 联系方式（对外不返回，仅存库留档）
                    status ENUM('pending','processing','waiting_info','resolved') NOT NULL DEFAULT 'pending',  -- 工单状态，默认待处理
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,  -- 创建时间由数据库生成，模型无法伪造
                    CONSTRAINT fk_ticket_product FOREIGN KEY (product_model) REFERENCES products(model)  -- 只能为已存在的产品开单
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4  -- InnoDB 支持事务与外键，中文内容用 utf8mb4
            """)
        conn.commit()  # DDL 执行成功后提交
    except Exception:
        conn.rollback()  # 出错回滚，避免留下半成品
        raise  # 继续向上抛出，让调用方感知初始化失败
    finally:
        conn.close()  # 无论成功与否都关闭连接，归还资源


def public_ticket(row: dict) -> dict:
    """查询结果只暴露工单业务状态，不回传联系方式和内部幂等键。"""
    result = {key: row[key] for key in ("ticket_id", "product_model", "status", "created_at")}  # 按白名单挑出对外字段
    if isinstance(result["created_at"], datetime):
        result["created_at"] = result["created_at"].isoformat(sep=" ")  # datetime 转成 "YYYY-MM-DD HH:MM:SS" 字符串
    result["status_label"] = STATUS_LABELS.get(result["status"], result["status"])  # 附带中文状态；未知状态原样返回
    return result  # 返回可直接序列化为 JSON 的字典


def get_ticket(ticket_id: str, settings: DatabaseSettings | None = None) -> dict:
    normalized_id = ticket_id.strip().upper()  # 去空白并转大写，容忍用户输入的大小写差异
    conn = connect_db(settings)  # 建立连接
    try:
        with conn.cursor() as cursor:  # 独立游标，语句结束自动关闭
            cursor.execute("""
                SELECT ticket_id, product_model, status, created_at  -- 只查对外可见的字段
                FROM tickets WHERE ticket_id = %s  -- 参数化查询，防止 SQL 注入
            """, (normalized_id,))  # 用元组按位置绑定占位符参数
            row = cursor.fetchone()  # 主键精确查询，最多一行
        if row is None:
            return {"found": False, "message": "未查询到该工单，请确认完整工单编号。"}  # 查不到时给出可读提示
        return {"found": True, "ticket": public_ticket(row)}  # 查到则按公开字段返回
    finally:
        conn.close()  # 只读查询无需显式提交，但仍要关闭连接


def create_ticket_record(draft: TicketDraft, request_key: str,
                         settings: DatabaseSettings | None = None) -> dict:
    """保存已获批准的草稿；同一工具调用重试时返回原工单，不重复插入。"""
    if not re.fullmatch(r"[0-9a-f]{64}", request_key):
        raise ValueError("Invalid ticket request key")  # 幂等键必须是 64 位小写十六进制（SHA-256 的十六进制形式）
    ticket_id = "SM-" + uuid4().hex.upper()  # 生成候选工单号；若命中幂等冲突则保留库中原工单号
    conn = connect_db(settings)  # 建立连接
    try:
        with conn.cursor() as cursor:  # 游标随 with 自动关闭
            # 业务规则：只能为已存在的精确产品型号创建工单。
            cursor.execute("SELECT model FROM products WHERE model = %s", (draft.model,))  # 精确匹配产品表
            if cursor.fetchone() is None:
                return {"ok": False, "message": "产品型号不存在，未创建工单。"}  # 型号不存在直接拒绝，不插入任何数据

            # request_key 有唯一约束。即使同一个已批准工具调用再次执行，也不新增工单。
            cursor.execute("""
                INSERT INTO tickets (ticket_id, request_key, product_model, issue, attempted_steps, contact)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE ticket_id = tickets.ticket_id  -- 冲突时只做空更新，不报错、不改数据
            """, (ticket_id, request_key, draft.model, draft.issue, draft.attempted_steps, draft.contact))  # 参数与占位符一一对应
            cursor.execute("""
                SELECT ticket_id, product_model, issue, attempted_steps, contact, status, created_at  -- 取回真实存储的行（可能是已存在的旧工单）
                FROM tickets WHERE request_key = %s FOR UPDATE  -- 加行锁，避免并发请求读到不一致状态
            """, (request_key,))
            row = cursor.fetchone()  # 每个幂等键对应唯一一行
            if row is None:
                raise RuntimeError("Ticket row not found after insert")  # 理论上不会发生：插入或冲突后该行必然存在
            # 避免同一个请求键意外关联到不同的草稿内容。
            actual = (row["product_model"], row["issue"], row["attempted_steps"], row["contact"])  # 库中实际保存的内容
            expected = (draft.model, draft.issue, draft.attempted_steps, draft.contact)  # 本次提交的内容
            if actual != expected:
                raise ValueError("Ticket request key was reused with different data")  # 幂等键被复用但参数不同，拒绝处理
        conn.commit()  # 提交事务：插入或空更新在此一并生效
        return {"ok": True, "created": row["ticket_id"] == ticket_id, "ticket": public_ticket(row)}  # created 区分"新建"与"幂等重放"
    except Exception:
        conn.rollback()  # 任何异常都回滚，保证不留下部分写入
        raise  # 抛出原异常，交由工具层/接口层处理
    finally:
        conn.close()  # 释放连接


if __name__ == "__main__":
    init_ticket_table()  # 直接运行本文件时先初始化工单表
    print("MySQL tickets 工单表初始化完成；尚未创建任何工单。")  # 提示脚本执行成功
