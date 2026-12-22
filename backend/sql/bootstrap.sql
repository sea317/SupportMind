-- 使用 Navicat 连接本地 MySQL，在管理员连接的新建查询窗口执行。
-- 仅创建 SupportMind 自己的数据库，不删除、不改动其它数据库。
CREATE DATABASE IF NOT EXISTS supportmind
    DEFAULT CHARACTER SET utf8mb4
    COLLATE utf8mb4_0900_ai_ci;

-- 建议创建独立的项目账户（仅允许从本机 TCP 连接）。
-- 执行下面两条前，先去掉行首 --，把占位文字替换成你自行设置的强密码。
-- CREATE USER IF NOT EXISTS 'supportmind_app'@'127.0.0.1' IDENTIFIED BY 'REPLACE_WITH_YOUR_OWN_PASSWORD';
-- GRANT SELECT, INSERT, UPDATE, CREATE, REFERENCES ON supportmind.* TO 'supportmind_app'@'127.0.0.1';
-- 已经创建账户的情况下，只需补授 REFERENCES（创建 tickets 外键需要）：
-- GRANT REFERENCES ON supportmind.* TO 'supportmind_app'@'127.0.0.1';

-- 不要把改过密码后的 SQL 文本存回 Git；真实密码只填写到已被忽略的 backend/.env。
-- Python 的 app.database 会连接 supportmind 并创建 products 表、写入示例数据。
