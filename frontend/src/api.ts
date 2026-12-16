// The gateway's /api routes (docs/DESIGN.md, "HTTP API").
import type { Session } from "./auth";

export interface Conversation {
  conversation_id: string;
  title: string;
  created_at: number;
  updated_at: number;
  message_count: number;
}

/** One search result: a chat whose title or messages matched. The snippet marks matched words
 * with U+E000 ... U+E001 (never HTML); SearchResults turns them into <mark> elements. */
export interface SearchHit {
  conversation_id: string;
  title: string;
  updated_at: number;
  snippet: string;
  match: { kind: "conversation" | "message" | null; role: "user" | "assistant" | null; seq: number | null };
}

export type MessageStatus = "complete" | "stopped" | "blocked" | "error" | "streaming";

export interface Message {
  seq: number | null;
  role: "user" | "assistant";
  content: string;
  status: MessageStatus;
  output_tokens?: number | null;
  ttft_ms?: number | null;
}

export type StreamEvent =
  | { type: "start"; user_message: Message; input_tokens_est: number; max_tokens: number; tokens_left: number; history_dropped: number }
  | { type: "delta"; text: string }
  | { type: "error"; error: string; reason?: string; detail?: string; status?: number }
  | { type: "done"; assistant_message: Message | null; output_tokens: number; ttft_ms: number | null; tokens_per_second: number | null };

export class ApiError extends Error {
  constructor(public status: number, public body: any, public retryAfter: number = 0) {
    super(body?.detail || body?.error || `HTTP ${status}`);
  }
}

export class Api {
  constructor(private base: string, private session: Session, private onUnauthorized: () => void) {}

  private async headers(): Promise<Record<string, string>> {
    const h: Record<string, string> = { "Content-Type": "application/json" };
    const token = await this.session.getAccessToken();
    if (token) h["Authorization"] = "Bearer " + token;
    return h;
  }

  private async request(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
    const resp = await fetch(this.base + path, {
      method,
      headers: await this.headers(),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    if (resp.status === 401) this.onUnauthorized();
    if (!resp.ok) {
      let data: any = null;
      try {
        data = await resp.json();
      } catch {
        /* not JSON */
      }
      throw new ApiError(resp.status, data, Number(resp.headers.get("Retry-After") || 0));
    }
    return resp;
  }

  async listConversations(): Promise<Conversation[]> {
    const out: Conversation[] = [];
    let cursor: string | null = null;
    do {
      const q: string = cursor ? "?cursor=" + encodeURIComponent(cursor) : "";
      const data: { items: Conversation[]; next_cursor: string | null } = await (
        await this.request("GET", "/conversations" + q)
      ).json();
      out.push(...data.items);
      cursor = data.next_cursor;
    } while (cursor && out.length < 500);
    return out;
  }

  async search(q: string, signal?: AbortSignal): Promise<SearchHit[]> {
    const data: { items: SearchHit[] } = await (
      await this.request("GET", "/search?q=" + encodeURIComponent(q), undefined, signal)
    ).json();
    return data.items;
  }

  async createConversation(): Promise<Conversation> {
    return (await this.request("POST", "/conversations")).json();
  }

  async getConversation(id: string): Promise<{ conversation: Conversation; messages: Message[] }> {
    return (await this.request("GET", `/conversations/${id}`)).json();
  }

  async rename(id: string, title: string): Promise<Conversation> {
    return (await this.request("PATCH", `/conversations/${id}`, { title })).json();
  }

  async remove(id: string): Promise<void> {
    await this.request("DELETE", `/conversations/${id}`);
  }

  /** Send a message and read the SSE answer. Throws ApiError for 409/429/503 before streaming. */
  async sendMessage(id: string, content: string, onEvent: (e: StreamEvent) => void, signal: AbortSignal): Promise<void> {
    const resp = await this.request("POST", `/conversations/${id}/messages`, { content }, signal);
    const reader = resp.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut: number;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        for (const line of frame.split("\n")) {
          if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
        }
      }
    }
  }
}
