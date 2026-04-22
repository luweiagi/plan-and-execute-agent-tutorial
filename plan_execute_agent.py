"""Plan-and-Execute 智能体

三个核心协作角色：
    1. Planner    —— 将用户问题一次性拆解为原子步骤列表（全局蓝图）
    2. Executor   —— 逐步执行单个步骤：可以调用工具，也可以直接推理作答
    3. Replanner  —— 每步执行后复查：信息够了就 finish；不够则给出新的剩余计划

比"纯 Plan-and-Solve"更强的地方在于：
    引入了 Replanner 的"动态再规划"能力，让智能体既有全局视野，
    又能根据工具返回的新信息调整剩余计划，避免"蓝图僵化"。
"""

import json
import re
from typing import Optional

from llm_client import LLMClient
from tools import ToolExecutor


# ==================== 提示词模板 ====================

PLANNER_PROMPT = """\
你是一位资深任务规划师。请将用户的问题拆解为一个可执行的分步计划。

可用工具：
{tools}

输出示例：
```json
["步骤1的描述", "步骤2的描述", ...]
```

要求：
1. 步骤越少越好（通常 1-5 步），不要过度拆分；能一步解决就不要两步
2. 每个步骤必须是一个独立、可执行的原子任务（一次工具调用 或 一次推理整合）
3. 用自然语言描述"做什么"，不要写工具调用语法
4. 如果问题本身就不需要外部信息（纯常识/纯计算推理），可以只规划 1 步
5. 严格输出格式：
   - 仅输出一个 JSON 数组（array）
   - 数组元素必须是字符串，每个字符串表示一个步骤
   - 不要输出任何额外解释、标题
7. 若违反输出格式，输出将被判定为失败

问题：{question}


"""


EXECUTOR_PROMPT = """\
你要执行一个计划中的单步任务。

原始问题：{question}

完整计划：
{plan}

已完成步骤及其结果：
{history}

当前要执行的步骤：{step}

可用工具：
{tools}

你必须只输出以下两种格式之一（不要输出任何其他内容）：

【方式 A】为了完成本步骤，还需要调用工具获取外部信息 / 做精确计算，输出工具调用：
Tool: 工具名[输入参数]

【方式 B】基于已有信息，已经可以完成本步骤（综合、归纳、判断），输出结论：
Answer: <一段文字，说明你对本步骤的理解和结论>

判断准则：
- 查天气 / 查事实 / 查网页 / 精确计算 → 方式 A
- 纯粹的综合、对比、总结、换算 → 方式 B
- 只输出一行 Tool 或一段 Answer，严禁两者同时出现
- 如果有多个关键词需要查询，建议拆分步骤，每个步骤只查询一个关键词，这样搜索结果更准确
  比如搜索“清华大学和北京大学的建校时间”，可以拆分为分别搜索“清华大学建校时间”和“北京大学建校时间”两个步骤
- 当进行网页搜索时，优先组织为更具体的高质量查询词（可包含 wiki / 维基 / 百科 / 官方 / gov / edu 等提示）
- 若违反输出格式，输出将被判定为失败
"""


REPLAN_PROMPT = """\
你是规划复查员。请基于已完成步骤的结果，判断任务是否已经可以回答，或剩余计划是否需要调整。

原始问题：{question}

剩余未执行的计划：
{remaining_plan}

已完成步骤及其结果：
{history}

请严格只输出以下两种 JSON 之一：

【方式 A】已有信息足以回答原始问题，输出最终答案：
```json
{{"status": "finish", "answer": "<直接给用户提问的最终答案>"}}
```

【方式 B】还需要继续执行，给出新的剩余计划（可以有多个步骤），输出新的剩余计划：
```json
{{"status": "continue", "plan": ["下一步的计划描述", "下下一步的计划描述", ...]}}
```

也就是，实际的输出是：
要么是输出最终答案，即：
```json
{{"status": "finish", "answer": "<直接给用户提问的最终答案>"}}
```
要么是输出新的剩余计划（可以有多个步骤），即：
```json
{{"status": "continue", "plan": ["下一步计划的描述", "下下一步计划的描述", ...]}}
```

规则：
- 只要信息足够就可直接 finish，给出最终答案，不要凑步骤
- 剩余计划要精简；若上一步结果已经解决了后续步骤，可以删除之前计划已经无需再执行的步骤
- 如果上一步失败或信息不足，可以改写步骤或追加步骤，改写或者追加的步骤可以是一个步骤或多个步骤
- 如果上一步工具结果明显无关、低质量或被噪声污染，优先重试该子任务并改写查询词，再决定是否追加步骤
- 不要把"综合回答"列为一步，该 finish 时就 finish
- 若违反输出格式，输出将被判定为失败
"""



# ==================== 协调者 ====================


class PlanAndExecuteAgent:
    """Plan-and-Execute 智能体：Planner + Executor + Replanner 三段协作"""

    def __init__(
        self,
        llm_client: LLMClient,
        tool_executor: ToolExecutor,
        max_steps: int = 10,
        verbose: bool = True,
    ):
        self.planner = Planner(llm_client, tool_executor)
        self.executor = Executor(llm_client, tool_executor)
        self.replanner = Replanner(llm_client)
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, question: str) -> str:
        if self.verbose:
            print(f"\n{'='*60}\n  问题: {question}\n{'='*60}")

        # 1. 规划
        plan = self.planner.plan(question, verbose=self.verbose)
        if self.verbose:
            print("\n[初始计划]")
            # 索引还是从 0 取，显示序号从 1 起。
            for i, s in enumerate(plan, 1):
                print(f"  {i}. {s}")

        # 2. 执行 + 再规划
        history: list[tuple[str, str]] = []
        step_count = 0
        while plan and step_count < self.max_steps:
            step_count += 1
            current_step = plan.pop(0)
            if self.verbose:
                print(f"\n--- Step {step_count}/{self.max_steps}: {current_step} ---")

            result = self.executor.execute(
                question=question,
                plan=[current_step] + plan,
                history=history,
                step=current_step,
                verbose=self.verbose,
            )
            history.append((current_step, result))

            final, plan = self.replanner.replan(
                question=question,
                remaining=plan,
                history=history,
                verbose=self.verbose,
            )
            if final is not None:
                if self.verbose:
                    print(f"\n{'='*60}\n  最终答案: {final}\n  (共 {step_count} 步)\n{'='*60}")
                return final

        # 3. 兜底：达到上限或计划跑完但没 finish，强制从 history 抽答案
        fallback = history[-1][1] if history else "未能完成任务。"
        if self.verbose:
            print("\n[警告] 未能正常 finish，返回最后一步结果作为答案。")
            print(f"\n{'='*60}\n  最终答案: {fallback}\n{'='*60}")
        return fallback


# ==================== 三个角色 ====================


class Planner:
    def __init__(self, llm: LLMClient, tools: ToolExecutor):
        self.llm = llm
        self.tools = tools

    def plan(self, question: str, verbose: bool = True) -> list[str]:
        prompt = PLANNER_PROMPT.format(
            tools=self.tools.get_tools_description(),
            question=question,
        )
        if verbose:
            print("\n[Planner] 正在生成计划...")
        resp = self.llm.chat(
            [{"role": "user", "content": prompt}], verbose=verbose
        )
        data = _parse_json_block(resp)
        if not isinstance(data, list) or not data:
            return ["基于已有知识直接回答原始问题"]
        return [str(s).strip() for s in data if str(s).strip()]


class Executor:
    def __init__(self, llm: LLMClient, tools: ToolExecutor):
        self.llm = llm
        self.tools = tools

    def execute(
        self,
        question: str,
        plan: list[str],
        history: list[tuple[str, str]],
        step: str,
        verbose: bool = True,
    ) -> str:
        prompt = EXECUTOR_PROMPT.format(
            question=question,
            plan=_format_plan(plan),
            history=_format_history(history),
            step=step,
            tools=self.tools.get_tools_description(),
        )
        resp = self.llm.chat(
            [{"role": "user", "content": prompt}], verbose=verbose
        ).strip()

        # 1) 尝试把 LLM 输出解析为工具调用指令，形如：Tool: Search[关键词]
        tool_match = re.search(r"Tool\s*:\s*(\w+)\s*\[", resp)
        if tool_match:
            # 2) 取出工具名（例如 Search / Calculator）
            tool_name = tool_match.group(1)
            # 3) 从匹配位置开始提取方括号参数，支持嵌套括号内容
            tool_input = _extract_bracket(resp[tool_match.start():])
            if verbose:
                # 调试输出：展示本轮即将执行的工具和输入
                print(f"\n[Executor] 调用工具: {tool_name}[{tool_input}]")
            # 4) 真正执行工具，得到 observation（供后续推理使用）
            observation = self.tools.execute(tool_name, tool_input)
            if verbose:
                # 调试输出：观测结果过长时只展示前 300 字符，避免刷屏
                show = observation if len(observation) < 300 else observation[:300] + "..."
                print(f"[Executor] 观察: {show}")
            # 5) 统一返回格式：[工具名] 观测内容，便于写入 history
            return f"[{tool_name}] {observation}"

        # 解析 Answer: ...
        answer_match = re.search(r"Answer\s*:\s*(.+)", resp, re.DOTALL)
        if answer_match:
            return answer_match.group(1).strip()

        # 格式不对，兜底把原文当成 Answer
        return resp or "（本步骤无输出）"


class Replanner:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def replan(
        self,
        question: str,
        remaining: list[str],
        history: list[tuple[str, str]],
        verbose: bool = True,
    ) -> tuple[Optional[str], list[str]]:
        """返回 (final_answer_or_None, new_remaining_plan)"""
        prompt = REPLAN_PROMPT.format(
            question=question,
            remaining_plan=_format_plan(remaining),
            history=_format_history(history),
        )
        if verbose:
            print("\n[Replanner] 复查计划 / 判断是否完成...")
        resp = self.llm.chat(
            [{"role": "user", "content": prompt}], verbose=verbose
        )
        data = _parse_json_block(resp)
        if isinstance(data, dict):
            status = data.get("status")
            if status == "finish":
                return str(data.get("answer", "")).strip(), []
            if status == "continue":
                new_plan = data.get("plan", [])
                if isinstance(new_plan, list):
                    return None, [str(s).strip() for s in new_plan if str(s).strip()]
        # 解析失败则沿用原剩余计划
        return None, remaining



# ==================== 解析辅助函数 ====================


def _parse_json_block(text: str):
    """从 LLM 文本中抽取 JSON：优先 ```json ...``` 代码块，否则扫描第一个 [...] 或 {...}"""
    # 先尝试提取 Markdown 代码块（```json ...``` 或 ```...```）中的内容
    block = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    # 如果找到代码块，就优先解析代码块内容；否则退回解析原始文本
    candidate = block.group(1) if block else text
    # 先尝试把整个候选文本直接解析成 JSON（最可靠，避免正则截断/误匹配）
    try:
        return json.loads(candidate.strip())
    except json.JSONDecodeError:
        pass

    # 若候选文本前后有噪声，尝试从所有可能的 '{' 或 '[' 起点做 raw_decode
    # 这样可避免“前面无关括号片段”干扰，优先解析到真正的完整 JSON 结构。
    decoder = json.JSONDecoder()
    starts = [i for i, c in enumerate(candidate) if c in "{["]
    for idx in starts:
        try:
            obj, _ = decoder.raw_decode(candidate[idx:])
            return obj
        except json.JSONDecodeError:
            continue

    # 兜底：再尝试用非贪婪正则提取对象/数组片段
    for pat in (r"(\{.*?\})", r"(\[.*?\])"):
        # DOTALL 允许 . 匹配换行，便于处理多行 JSON
        m = re.search(pat, candidate, re.DOTALL)
        if not m:
            continue
        try:
            # 尝试把匹配到的片段反序列化为 Python 对象
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            continue

    # 所有尝试都失败，返回 None 交由上层做兜底处理
    return None


def _extract_bracket(text: str) -> str:
    """提取第一个方括号内的内容，正确处理嵌套：Tool: Calc[f(x[0])] -> 'f(x[0])'"""
    start = text.find("[")
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i]
    return text[start + 1 :]


def _format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return "（无）"
    lines = []
    for i, (step, result) in enumerate(history, 1):
        lines.append(f"{i}. {step}\n   结果: {result}")
    return "\n".join(lines)


def _format_plan(plan: list[str]) -> str:
    if not plan:
        return "（无）"
    return "\n".join(f"{i}. {s}" for i, s in enumerate(plan, 1))
