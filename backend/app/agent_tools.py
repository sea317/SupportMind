"""Agent 的第一个只读工具：按精确型号查询产品业务数据。"""
from langchain_core.tools import tool
from .database import get_product


@tool
def query_product(model: str) -> dict:
    """查询指定产品型号的结构化规格，例如 X7、X7 Pro、C65、E3 或 E3 Pro。

    model 必须是完整产品型号，不要将普通版与 Pro 版混淆。
    返回 found 字段表示是否查询成功；不存在的型号或规格不能编造。
    此工具只查询产品数据库，不创建工单，不修改数据。
    """
    return get_product(model)
