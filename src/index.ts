/**
 * 最简单的 LLM Agent 循环（Tool Calling）
 *
 * 核心思想：
 *   模型自己不会“真的”执行工具，它只负责决定要不要调用、调用哪个、参数是什么。
 *   真正的执行在我们本地代码里；执行结果再喂回模型，让它继续推理，直到给出最终回答。
 *
 * 一轮典型流程：
 *   user 提问
 *     → LLM（可能返回 tool_calls）
 *     → 本地执行工具，把结果以 role:"tool" 追加到对话
 *       （成功或失败都是字符串结果；失败不要 throw，否则循环会断，模型无法纠错）
 *     → 再调 LLM……
 *     → 直到 LLM 不再请求工具，直接返回文本答案
 */

import "dotenv/config"; // 从 .env 加载 OPENAI_API_KEY 等环境变量
import OpenAI from "openai";
import type { ChatCompletionMessageParam } from "openai/resources/chat/completions";

// ---------- 1. 创建客户端 ----------
// baseURL 可改成任意 OpenAI 兼容接口（DeepSeek、Ollama、Azure 等）
const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  baseURL: process.env.OPENAI_BASE_URL,
});

const model = process.env.OPENAI_MODEL ?? "gpt-4o-mini";
const MAX_STEPS = 10;

// ---------- 2. 声明工具（给模型看的“说明书”）----------
// 这里只描述“有什么工具、参数长什么样”，不包含实现。
// 模型根据 description / parameters 决定何时、如何调用。
const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
  {
    type: "function",
    function: {
      name: "get_time",
      description: "Get the current local date and time",
      // 无参数：properties 为空对象即可
      parameters: { type: "object", properties: {}, additionalProperties: false },
    },
  },
  {
    type: "function",
    function: {
      name: "add",
      description: "Add two numbers",
      parameters: {
        type: "object",
        properties: {
          a: { type: "number" },
          b: { type: "number" },
        },
        required: ["a", "b"],
        additionalProperties: false, // 禁止模型编造额外字段
      },
    },
  },
  {
    type: "function",
    function: {
      name: "http_get",
      description:
        "Fetch a public http/https URL and return the response body as text. Use for web pages or simple HTTP APIs.",
      parameters: {
        type: "object",
        properties: {
          url: { type: "string", description: "Absolute URL, e.g. https://example.com" },
        },
        required: ["url"],
        additionalProperties: false,
      },
    },
  },
];

const HTTP_GET_TIMEOUT_MS = 8000;
const HTTP_GET_MAX_BODY = 4000;

function errorText(err: unknown): string {
  if (err instanceof Error) return `${err.name}: ${err.message}`;
  return String(err);
}

/** 真实网络工具：非法 URL、DNS 失败、超时、HTTP 4xx/5xx 都应变成字符串，而不是抛出。 */
async function httpGet(url: unknown): Promise<string> {
  if (typeof url !== "string" || !url.trim()) {
    return "Error: url 必须是非空字符串";
  }

  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return `Error: 不是合法 URL: ${url}`;
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return `Error: 只允许 http/https，收到 ${parsed.protocol}`;
  }

  const res = await fetch(parsed, { signal: AbortSignal.timeout(HTTP_GET_TIMEOUT_MS) });
  const body = (await res.text()).slice(0, HTTP_GET_MAX_BODY);
  // 非 2xx 也当失败结果写回：模型看到状态码后可以换 URL / 改参数
  if (!res.ok) {
    return `Error: HTTP ${res.status} ${res.statusText}\n${body}`;
  }
  return body;
}

// ---------- 3. 真正执行工具（本地实现）----------
// 模型返回的是 JSON 字符串 arguments，需要我们解析后再调用本地逻辑。
// 约定：任何失败都 return "Error: …"，绝不 throw——throw 会拆掉 Agent 循环。
async function runTool(name: string, argsJson: string): Promise<string> {
  try {
    const args = argsJson ? JSON.parse(argsJson) : {};
    switch (name) {
      case "get_time":
        return new Date().toString();
      case "add":
        return String((args.a as number) + (args.b as number));
      case "http_get":
        return await httpGet(args.url);
      default:
        // 模型偶尔会 hallucinate 不存在的工具名，返回错误信息让它自行纠正
        return `Error: Unknown tool: ${name}`;
    }
  } catch (err) {
    // 例如 arguments 不是合法 JSON、fetch 抛 TimeoutError
    return `Error: ${errorText(err)}`;
  }
}

// ---------- 4. Agent 主循环 ----------
async function runAgent(userMessage: string): Promise<string> {
  // messages 是完整对话历史。每一步都要带着全部历史发给模型，
  // 否则模型看不到之前的工具结果，无法继续推理。
  const messages: ChatCompletionMessageParam[] = [
    {
      role: "system", // 系统提示：设定角色与行为边界
      content:
        "You are a helpful assistant. Use tools when they help answer the question. If a tool result starts with Error:, treat it as feedback: retry with different arguments or another URL, then answer the user.",
    },
    { role: "user", content: userMessage },
  ];

  console.log(`模型: ${model}`);
  console.log(`用户: ${userMessage}`);

  // 限制最大步数，防止模型陷入“反复调工具”的死循环
  for (let step = 0; step < MAX_STEPS; step++) {
    const stepNo = step + 1;
    console.log(`\n第 ${stepNo}/${MAX_STEPS} 步 —— 调用 LLM`);

    // 把当前全部 messages + tools 定义发给模型
    const response = await client.chat.completions.create({
      model,
      messages,
      tools, // 不传 tools 就退化成普通聊天，没有工具能力
    });

    // 格式化展示 response 内容
    console.log(`response: ${JSON.stringify(response, null, 2)}`);

    // choices[0].message 可能是：
    //   A) 纯文本最终回答（content 有值，tool_calls 为空）
    //   B) 工具调用请求（tool_calls 有值，content 可能为空）
    const message = response.choices[0]?.message;
    if (!message) throw new Error("Empty model response");

    // 先把助手这一轮回复写进历史（无论是文本还是 tool_calls）
    messages.push(message);

    const toolCalls = message.tool_calls;

    // —— 终止条件：模型没有再请求工具，说明它认为可以回答了 ——
    if (!toolCalls?.length) {
      return message.content ?? "";
    }

    // —— 否则：逐个执行工具，把结果追加为 role:"tool" 消息 ——
    // 注意：tool 消息必须带上对应的 tool_call_id，模型和 API 靠它做配对。
    // 成功和 Error: 都走同一条路：模型下一轮才能看到失败原因并改参数重试。
    for (const call of toolCalls) {
      if (call.type !== "function") continue;

      const result = await runTool(call.function.name, call.function.arguments);
      console.log(`工具 ${call.function.name}(${call.function.arguments}) → ${result}`);

      messages.push({
        role: "tool",
        tool_call_id: call.id, // 与上面 assistant 消息里的 tool_call.id 对应
        content: result, // 工具输出：字符串即可；失败也是字符串，不是异常
      });
    }
    // for 循环继续 → 带着工具结果再次调用模型
  }

  throw new Error("Agent exceeded max steps");
}

// ---------- 5. 入口 ----------
// 命令行参数作为用户问题；默认示例会先让 http_get 失败，再改 URL 成功（看循环如何纠错）
const prompt =
  process.argv.slice(2).join(" ") ||
  "先抓取 https://this-host-does-not-exist.invalid ，失败就改抓 https://example.com ，用一两句话说明页面是什么。";

const answer = await runAgent(prompt);
console.log(`\n最终回答:\n${answer}`);
