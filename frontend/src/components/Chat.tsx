import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Api, ApiError, Message } from "../api";

interface Props {
  api: Api;
  conversationId?: string;
  onCreated(id: string): void;
  onChanged(): void;
}

export default function Chat({ api, conversationId, onCreated, onChanged }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [notFound, setNotFound] = useState(false);
  const [draft, setDraft] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [limitedUntil, setLimitedUntil] = useState(0);
  const [now, setNow] = useState(Date.now());
  const abortRef = useRef<AbortController | null>(null);
  const createdRef = useRef<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Load the conversation when the route changes. A conversation this component just created
  // is already on screen (and may be streaming), so it is not reloaded.
  useEffect(() => {
    if (conversationId && conversationId === createdRef.current) {
      createdRef.current = null; // skip the reload once; reopening it later loads it normally
      return;
    }
    createdRef.current = null;
    abortRef.current?.abort();
    setMessages([]);
    setNotice(null);
    setNotFound(false);
    setDraft("");
    setStreaming(false);
    if (!conversationId) return;
    let cancelled = false;
    setLoading(true);
    api
      .getConversation(conversationId)
      .then((data) => !cancelled && setMessages(data.messages))
      .catch((e) => !cancelled && (e instanceof ApiError && e.status === 404 ? setNotFound(true) : setNotice(String(e))))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [api, conversationId]);

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ block: "end" });
  }, [messages]);

  // Rate-limit countdown.
  useEffect(() => {
    if (limitedUntil <= Date.now()) return;
    const t = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(t);
  }, [limitedUntil]);
  const secondsLeft = Math.max(0, Math.ceil((limitedUntil - now) / 1000));
  const limited = secondsLeft > 0;

  const updateLast = (fn: (m: Message) => Message) =>
    setMessages((ms) => (ms.length ? [...ms.slice(0, -1), fn(ms[ms.length - 1])] : ms));

  async function send() {
    const content = draft.trim();
    if (!content || streaming || limited) return;
    setNotice(null);
    setStreaming(true);
    const controller = new AbortController();
    abortRef.current = controller;

    let id = conversationId;
    try {
      if (!id) {
        id = (await api.createConversation()).conversation_id;
        createdRef.current = id;
        onCreated(id);
      }
    } catch (e) {
      setNotice(`Could not start a chat: ${e}`);
      setStreaming(false);
      return;
    }

    const pendingUser: Message = { seq: null, role: "user", content, status: "complete" };
    const pendingAnswer: Message = { seq: null, role: "assistant", content: "", status: "streaming" };
    setMessages((ms) => [...ms, pendingUser, pendingAnswer]);
    setDraft("");

    try {
      await api.sendMessage(
        id,
        content,
        (ev) => {
          if (ev.type === "delta") updateLast((m) => ({ ...m, content: m.content + ev.text }));
          else if (ev.type === "error")
            setNotice(ev.error === "blocked" ? "The answer was stopped by the safety filter." : `The model failed: ${ev.detail ?? ev.error}`);
          else if (ev.type === "done" && ev.assistant_message) updateLast(() => ev.assistant_message!);
        },
        controller.signal,
      );
    } catch (e) {
      if (controller.signal.aborted) {
        updateLast((m) => ({ ...m, status: "stopped" }));
      } else {
        // Rejected before streaming: take the optimistic turn back off the screen.
        setMessages((ms) => ms.slice(0, -2));
        setDraft(content);
        if (e instanceof ApiError && e.status === 429) {
          const wait = e.retryAfter || e.body?.retry_after_s || 30;
          setLimitedUntil(Date.now() + wait * 1000);
          setNow(Date.now());
        } else if (e instanceof ApiError && e.status === 409) {
          setNotice("An answer is already being written in another tab. Wait for it to finish.");
        } else if (e instanceof ApiError && e.status === 413) {
          setNotice("That message is too long for this model.");
        } else {
          setNotice(`Send failed: ${e instanceof Error ? e.message : e}`);
        }
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      onChanged();
    }
  }

  const stop = () => abortRef.current?.abort();

  if (notFound) return <main className="chat"><div className="center-note">This chat does not exist.</div></main>;

  return (
    <main className="chat">
      <div className="messages">
        {!conversationId && messages.length === 0 && <div className="welcome">How can I help you today?</div>}
        {loading && <div className="center-note">Loading…</div>}
        {messages.map((m, i) => (
          <div key={m.seq ?? `p${i}`} className={`msg ${m.role}`}>
            {m.role === "assistant" ? (
              <div className="bubble markdown">
                {m.content ? (
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                ) : m.status === "streaming" ? (
                  <span className="typing">●●●</span>
                ) : null}
                {m.status === "stopped" && <div className="tag">Stopped</div>}
                {m.status === "error" && <div className="tag error">The model did not answer</div>}
                {m.status === "blocked" && <div className="tag error">Blocked by the safety filter</div>}
              </div>
            ) : (
              <div className="bubble">{m.content}</div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <div className="composer-wrap">
        {limited && <div className="notice">You've hit your limit, try again in {secondsLeft} s.</div>}
        {notice && <div className="notice">{notice}</div>}
        <div className="composer">
          <textarea
            value={draft}
            placeholder="Message Capstone…"
            rows={1}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          {streaming ? (
            <button className="primary" onClick={stop}>
              Stop
            </button>
          ) : (
            <button className="primary" onClick={send} disabled={!draft.trim() || limited}>
              Send
            </button>
          )}
        </div>
      </div>
    </main>
  );
}
