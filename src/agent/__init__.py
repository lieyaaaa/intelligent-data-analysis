"""Agent 层：LLM 客户端、提示词、记忆、状态机与门面服务。

注意：本子包通过具体子模块导入（如 ``src.agent.llm``、``src.agent.graph``），
不在 ``__init__`` 中 eager 重导出，避免与 ``src.sql`` 形成循环导入。
"""
