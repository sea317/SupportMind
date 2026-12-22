"""MySQL 业务数据访问层：管理产品信息，后续扩展售后工单。"""  # 模块文档字符串：说明本文件的职责边界。
from dataclasses import dataclass, field  # 导入 dataclass 装饰器与 field，用于声明配置数据类。
import json  # 用于规格字典与 JSON 字符串之间的互转。
import os  # 用于读取 MYSQL_* 环境变量。


@dataclass(frozen=True)  # 声明不可变数据类，实例创建后属性不能再修改。
class DatabaseSettings:  # 数据库连接配置：集中存放主机、端口、库名与账号密码。
    host: str = "127.0.0.1"  # MySQL 主机地址，默认本机。
    port: int = 3306  # MySQL 端口，默认 3306。
    database: str = "supportmind"  # 业务库名，默认 supportmind。
    user: str = "supportmind_app"  # 应用专用数据库账号，避免使用 root。
    password: str = field(default="", repr=False)  # 密码默认为空；repr=False 使打印配置对象时不展示密码。

    @classmethod  # 声明类方法，可直接通过 DatabaseSettings.from_env() 调用。
    def from_env(cls) -> "DatabaseSettings":  # 从环境变量构造配置对象（环境变量由 backend/.env 提供）。
        # 导入已有 config 模块，复用 backend/.env 的加载逻辑（仅导入以触发加载，模块本身未使用）。
        from . import config  # noqa: F401  # 抑制“导入但未使用”的告警。
        settings = cls(  # 按环境变量逐个读取，未设置时回退到与字段默认值一致的取值。
            host=os.getenv("MYSQL_HOST", "127.0.0.1"),  # 主机地址，缺省回退到本机。
            port=int(os.getenv("MYSQL_PORT", "3306")),  # 端口，转成 int 供 pymysql 使用。
            database=os.getenv("MYSQL_DATABASE", "supportmind"),  # 业务库名。
            user=os.getenv("MYSQL_USER", "supportmind_app"),  # 数据库账号。
            password=os.getenv("MYSQL_PASSWORD", ""),  # 数据库密码。
        )  # 配置对象构造完毕。
        if not settings.user or not settings.password:  # 账号或密码为空时拒绝启动，避免匿名/无密码连接。
            raise ValueError("请在 backend/.env 中设置 MYSQL_USER 和 MYSQL_PASSWORD")  # 给出明确的配置提示。
        if not 1 <= settings.port <= 65535:  # 校验端口是否落在 TCP 合法端口范围内。
            raise ValueError("MYSQL_PORT must be between 1 and 65535")  # 端口非法时直接报错。
        return settings  # 返回校验通过的配置对象。


# 只使用虚构产品手册中已经明确的规格，不为普通版补造 Pro 功能。
SEED_PRODUCTS = [  # 种子数据：预置 5 款虚构产品的型号、名称、类别与规格字典。
    ("X7", "X7 USB-C 多功能扩展坞", "扩展坞", {"pd_input_max_w": 100, "video_output": "HDMI"}),  # X7 普通版扩展坞：PD 输入最高 100W，带 HDMI 视频输出。
    ("X7 PRO", "X7 Pro USB-C 多功能扩展坞", "扩展坞", {"pd_input_max_w": 140, "video_output": "HDMI"}),  # X7 Pro 扩展坞：PD 输入最高 140W，带 HDMI 视频输出。
    ("C65", "C65 氮化镓充电器", "充电器", {"usb_c1_single_port_max_w": 65}),  # C65 充电器：USB-C1 单口最高 65W。
    ("E3", "E3 无线蓝牙耳机", "耳机", {"battery_single_max_h": 8, "battery_with_case_max_h": 32}),  # E3 普通版耳机：单次续航 8 小时，含充电盒共 32 小时。
    ("E3 PRO", "E3 Pro 无线蓝牙耳机", "耳机", {  # E3 Pro 耳机：支持主动降噪，续航随降噪开关而变化。
        "active_noise_cancellation": True,  # 支持主动降噪（ANC）。
        "battery_anc_off_max_h": 10,  # 关闭降噪时单次续航 10 小时。
        "battery_anc_on_max_h": 6,  # 开启降噪时单次续航 6 小时。
        "battery_with_case_anc_off_max_h": 40,  # 关闭降噪时含充电盒总续航 40 小时。
    }),  # E3 Pro 的规格字典结束。
]  # 种子数据列表结束。


def connect_db(settings: DatabaseSettings | None = None):  # 建立 MySQL 连接；可传入配置，默认从环境变量读取。
    """创建 MySQL 连接。本阶段每次操作后关闭连接，不引入连接池。"""  # 函数文档：说明不引入连接池的设计取舍。
    import pymysql  # 延迟导入驱动，未安装 pymysql 时不影响本模块其它部分被导入。
    cfg = settings or DatabaseSettings.from_env()  # 优先使用传入的配置，否则从环境变量构造。
    return pymysql.connect(  # 建立连接并返回连接对象，参数含义见下方各行。
        host=cfg.host,  # 主机地址。
        port=cfg.port,  # 端口。
        user=cfg.user,  # 登录账号。
        password=cfg.password,  # 登录密码。
        database=cfg.database,  # 连接后默认使用的库。
        charset="utf8mb4",  # 使用 utf8mb4，完整支持中文和 emoji。
        cursorclass=pymysql.cursors.DictCursor,  # 查询结果以字典返回，便于按列名取值。
        autocommit=False,  # 关闭自动提交，由调用方显式 commit 或 rollback。
        connect_timeout=5,  # 建立连接超时 5 秒，避免连接不上时长时间挂起。
        read_timeout=15,  # 读取超时 15 秒，防止慢查询卡死请求。
        write_timeout=15,  # 写入超时 15 秒。
    )  # 连接对象返回给调用方。


def init_db(settings: DatabaseSettings | None = None) -> None:  # 初始化业务库：建表并写入种子数据，可重复执行。
    """创建产品表并写入示例数据；重复运行不增加同型号记录。"""  # 函数文档：说明本函数的幂等语义。
    conn = connect_db(settings)  # 获取数据库连接，失败会直接抛出异常。
    try:  # 用 try/finally 保证连接一定会被关闭。
        with conn.cursor() as cursor:  # 游标用 with 管理，退出代码块时自动关闭。
            cursor.execute("""  # 执行建表语句；IF NOT EXISTS 保证重复运行不会报错。
                CREATE TABLE IF NOT EXISTS products (
                    model VARCHAR(32) CHARACTER SET ascii COLLATE ascii_bin PRIMARY KEY,
                    name VARCHAR(150) NOT NULL,
                    category VARCHAR(50) NOT NULL,
                    specifications_json JSON NOT NULL
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """)  # 建表完成：型号为主键（ascii 精确匹配），规格用 JSON 列存储。
            rows = [(model, name, category, json.dumps(specs, ensure_ascii=False))  # 把规格字典序列化为 JSON 字符串，ensure_ascii=False 保留中文。
                    for model, name, category, specs in SEED_PRODUCTS]  # 遍历种子数据，生成待插入的行。
            # 主键重复时做空操作：不增加记录，也不覆盖已有规格。
            cursor.executemany("""  # 批量插入种子数据，同一语句模板逐行套用参数。
                INSERT INTO products (model, name, category, specifications_json)
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE model = products.model
            """, rows)  # 传入参数化语句与行数据；ON DUPLICATE 部分使重复型号保持原样。
        conn.commit()  # 全部语句成功，提交事务，改动对其它连接可见。
    except Exception:  # 捕获任意异常（SQL 错误、连接中断等）。
        conn.rollback()  # 回滚事务，避免留下半成品数据。
        raise  # 重新抛出异常，交给上层处理或记录日志。
    finally:  # 无论成功还是失败都会执行。
        conn.close()  # 关闭连接，本阶段不使用连接池。


def get_product(model: str, settings: DatabaseSettings | None = None) -> dict:  # 按型号查询单个产品，返回 {"found": ...} 结构。
    """精确查询产品型号；使用参数化 SQL，不拼接用户输入。"""  # 函数文档：强调使用参数化查询防止 SQL 注入。
    # E3   pro -> E3 PRO；保留 Pro，避免普通版和 Pro 版混淆。
    normalized_model = " ".join(model.strip().upper().split())  # 去掉首尾空白、转大写并压缩中间多余空格。
    conn = connect_db(settings)  # 获取数据库连接。
    try:  # 用 try/finally 保证连接会被关闭。
        with conn.cursor() as cursor:  # 游标用 with 管理，自动关闭。
            cursor.execute("""  # 按归一化后的型号精确匹配一行。
                SELECT model, name, category, specifications_json
                FROM products WHERE model = %s
            """, (normalized_model,))  # %s 占位符由驱动安全转义，杜绝字符串拼接注入。
            row = cursor.fetchone()  # 取一行结果；没有匹配时返回 None。
        if row is None:  # 数据库中不存在该型号的情况。
            return {"found": False, "model": normalized_model,  # 返回未找到标记与归一化后的型号。
                    "message": "数据库中没有该型号，请确认完整产品型号。"}  # 供上层或模型展示的提示信息。
        product = dict(row)  # 复制查询结果，避免直接修改驱动返回的对象。
        product["specifications"] = json.loads(product.pop("specifications_json"))  # JSON 字符串转回字典，并移除原始字段名。
        return {"found": True, "product": product}  # 返回找到的产品信息。
    finally:  # 无论成功还是失败都会执行。
        conn.close()  # 关闭连接。


if __name__ == "__main__":  # 直接运行本文件时执行以下自检逻辑，被导入时不执行。
    cfg = DatabaseSettings.from_env()  # 从环境变量读取数据库配置。
    init_db(cfg)  # 建表并写入种子数据（幂等，可重复执行）。
    print(f"MySQL 业务库 {cfg.database} 的产品表已初始化。")  # 打印初始化完成提示。
    print(json.dumps(get_product("E3 Pro", cfg), indent=2, ensure_ascii=False))  # 打印一次 E3 Pro 查询结果，便于手工验证。
