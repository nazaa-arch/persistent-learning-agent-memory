#!/usr/bin/env node
/**
 * TypeScript MCP Server template for the Hindsight Persistent Learning Agent Memory Engine.
 *
 * Bridges MCP tool calls (`record_task_run`, `recall_lessons`, `reinforce_lesson`,
 * `list_playbooks`) to the zero-dependency Python SQLite FTS5 core (`hindsight_memory`).
 */

import { spawn } from "node:child_process";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

const PYTHON_BIN = process.env.HINDSIGHT_PYTHON ?? "python";
const DB_PATH = process.env.HINDSIGHT_DB ?? "hindsight_memory.db";

async function invokePythonTool(
  toolName: string,
  args: Record<string, unknown>
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const child = spawn(PYTHON_BIN, ["-m", "hindsight_memory", "--db", DB_PATH, "mcp"], {
      stdio: ["pipe", "pipe", "pipe"],
    });

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (chunk: Buffer) => {
      stdout += chunk.toString("utf-8");
    });
    child.stderr.on("data", (chunk: Buffer) => {
      stderr += chunk.toString("utf-8");
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0 && !stdout.trim()) {
        reject(new Error(`Python memory engine exited with code ${code}: ${stderr.trim()}`));
        return;
      }
      try {
        const line = stdout
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter(Boolean)
          .pop();
        if (!line) {
          reject(new Error(`Empty response from Python memory engine. stderr=${stderr}`));
          return;
        }
        const rpc = JSON.parse(line);
        if (rpc.error) {
          reject(new Error(rpc.error.message ?? "Unknown RPC error"));
          return;
        }
        const structured = rpc.result?.structuredContent;
        if (structured) {
          resolve(structured);
          return;
        }
        const text = rpc.result?.content?.[0]?.text ?? "{}";
        resolve(JSON.parse(text));
      } catch (err) {
        reject(err);
      }
    });

    const request = {
      jsonrpc: "2.0",
      id: 1,
      method: "tools/call",
      params: { name: toolName, arguments: args },
    };
    child.stdin.write(JSON.stringify(request) + "\n");
    child.stdin.end();
  });
}

const server = new McpServer({
  name: "hindsight-memory-ts",
  version: "0.1.0",
});

server.tool(
  "record_task_run",
  "Record an agent task execution trace and extract structured lessons, anti-patterns, and playbooks.",
  {
    task: z.string().min(1),
    outcome: z.enum(["success", "failure", "recovered", "partial"]).default("success"),
    steps: z.array(z.record(z.unknown())).optional(),
    errors: z.array(z.string()).optional(),
    resolution: z.string().optional(),
    tags: z.array(z.string()).optional(),
  },
  async (params) => {
    const result = await invokePythonTool("record_task_run", params);
    return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
  }
);

server.tool(
  "recall_lessons",
  "Recall ranked lessons learned, anti-patterns, and playbooks using SQLite FTS5 BM25 + recency decay.",
  {
    query: z.string(),
    limit: z.number().int().min(1).max(50).default(5),
    lesson_type: z.enum(["lesson", "anti_pattern", "playbook"]).optional(),
    tags: z.array(z.string()).optional(),
    min_confidence: z.number().min(0).max(1).default(0),
    half_life_days: z.number().min(1).default(45),
  },
  async (params) => {
    const result = await invokePythonTool("recall_lessons", params);
    return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
  }
);

server.tool(
  "reinforce_lesson",
  "Update a lesson's confidence after applying it in a downstream agent task.",
  {
    lesson_id: z.string().min(1),
    outcome: z
      .enum(["helpful", "confirmed", "unhelpful", "contradicted", "obsolete"])
      .default("helpful"),
    delta: z.number().optional(),
    note: z.string().optional(),
  },
  async (params) => {
    const result = await invokePythonTool("reinforce_lesson", params);
    return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
  }
);

server.tool(
  "list_playbooks",
  "List verified reusable playbooks ordered by confidence and evidence.",
  {
    tag: z.string().optional(),
    min_confidence: z.number().min(0).max(1).default(0),
    limit: z.number().int().min(1).max(100).default(20),
  },
  async (params) => {
    const result = await invokePythonTool("list_playbooks", params);
    return { content: [{ type: "text", text: JSON.stringify(result, null, 2) }] };
  }
);

async function main(): Promise<void> {
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err) => {
  console.error("Failed to start hindsight-memory-ts MCP server:", err);
  process.exit(1);
});
