import { ReactNode, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Api, ApiError, Budget, Message } from "../api";

/** 75 -> "1 min 15 s", 40 -> "40 s". */
function duration(s: number): string {
  const m = Math.floor(s / 60);
  return m ? `${m} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}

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
  const [notice, setNotice] = useState<ReactNode>(null);
  const [safetyNotice, setSafetyNotice] = useState<ReactNode>(null);
  const [limitedUntil, setLimitedUntil] = useState(0);
  const [limitInfo, setLimitInfo] = useState<{ cost: number; available: number } | null>(null);
  const [budget, setBudget] = useState<(Budget & { at: number }) | null>(null);
  const [now, setNow] = useState(Date.now());
  const takeBudget = (b?: Budget | null) => b && setBudget({ ...b, at: Date.now() });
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
    setSafetyNotice(null);
    // The rate-limit wait was for that chat's message (its cost includes that chat's history);
    // a message in another chat costs a different amount, so let the server decide again.
    setLimitedUntil(0);
    setLimitInfo(null);
    setNotFound(false);
    setDraft("");
    setStreaming(false);
    api.budget().then(takeBudget).catch(() => {});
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

  // The budget meter: load it once, then project the refill locally every second.
  useEffect(() => {
    api.budget().then(takeBudget).catch(() => {});
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [api]);
  const tokensNow = budget
    ? Math.min(budget.capacity, Math.floor(budget.tokens_left + ((now - budget.at) / 60000) * budget.refill_per_min))
    : null;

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
    setSafetyNotice(null);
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

    let started = false; // the gateway accepted the message and began the answer
    let finished = false; // the gateway sent its final "done" event
    const connectionLost = () => {
      updateLast((m) => ({ ...m, status: "error" }));
      setNotice("The connection dropped before the answer finished. Reload the chat to see what was saved.");
    };
    try {
      await api.sendMessage(
        id,
        content,
        (ev) => {
          if (ev.type === "start") {
            started = true;
            takeBudget(ev.budget);
          }
          else if (ev.type === "delta") updateLast((m) => ({ ...m, content: m.content + ev.text }));
          else if (ev.type === "error" && ev.error === "blocked") {
            // The gateway held back anything that could start the secret, so nothing protected
            // was shown; swap the partial answer for the refusal.
            updateLast((m) => ({ ...m, content: ev.message ?? "I can't share that.", status: "blocked" }));
            setSafetyNotice(
              <>
                <strong>Protected information withheld.</strong> The answer tried to spell out internal
                information in a way that cannot be cut out, so the safety filter stopped it before any
                of it was shown.
              </>,
            );
          }
          else if (ev.type === "error") setNotice(`The model failed: ${ev.detail ?? ev.error}`);
          else if (ev.type === "notice" && ev.notice === "redacted")
            updateLast((m) => ({ ...m, redacted: true }));
          else if (ev.type === "notice" && ev.notice === "max_tokens")
            setNotice(
              <>
                <strong>Answer limit reached.</strong> The reply was cut off at the {ev.max_tokens}-token cap per answer.
                Reply "continue" to get the rest.
              </>,
            );
          else if (ev.type === "done") {
            finished = true;
            takeBudget(ev.budget);
            if (ev.assistant_message) updateLast(() => ev.assistant_message!);
            else updateLast((m) => ({ ...m, status: ev.finish_reason === "length" ? "truncated" : "complete" }));
          }
        },
        controller.signal,
      );
      if (!finished && !controller.signal.aborted) connectionLost();
    } catch (e) {
      if (controller.signal.aborted) {
        updateLast((m) => ({ ...m, status: "stopped" }));
      } else if (started) {
        // The answer had begun: keep what arrived instead of taking the turn back.
        connectionLost();
      } else {
        // Rejected before streaming: take the optimistic turn back off the screen.
        setMessages((ms) => ms.slice(0, -2));
        setDraft(content);
        if (e instanceof ApiError && e.status === 429) {
          const wait = e.retryAfter || e.body?.retry_after_s || 30;
          setLimitedUntil(Date.now() + wait * 1000);
          setNow(Date.now());
          takeBudget(e.body?.budget);
          setLimitInfo({ cost: e.body?.cost ?? 0, available: e.body?.budget?.tokens_left ?? 0 });
        } else if (e instanceof ApiError && e.status === 503) {
          setNotice("The service is busy or restarting. Your message was not sent; try again in a moment.");
        } else if (e instanceof ApiError && e.status === 409) {
          setNotice("An answer is already being written in another tab. Wait for it to finish.");
        } else if (e instanceof ApiError && e.status === 400 && e.body?.error === "blocked") {
          setSafetyNotice(
            <>
              <strong>Not sent.</strong> This message asks for protected internal information, so it was not
              sent to the model. Rephrase it or ask something else.
            </>,
          );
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
                {m.redacted && m.status !== "blocked" && (
                  <div className="tag safety">Protected information was removed from this answer</div>
                )}
                {m.status === "stopped" && <div className="tag">Stopped</div>}
                {m.status === "truncated" && (
                  <div className="tag warn">Cut off at the answer length limit · reply "continue" for the rest</div>
                )}
                {m.status === "error" && (
                  <div className="tag error">{m.content ? "The answer was interrupted" : "The model did not answer"}</div>
                )}
                {m.status === "blocked" && (
                  <div className="tag safety">Stopped by the safety filter · protected information withheld</div>
                )}
              </div>
            ) : (
              <div className="bubble">{m.content}</div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <div className="composer-wrap">
        {limited && (
          <div className="notice limit" role="alert">
            <strong>Rate limit reached.</strong>{" "}
            {limitInfo && budget
              ? `This message needs about ${limitInfo.cost} tokens and you have ${limitInfo.available} of ${budget.capacity} (refills ${budget.refill_per_min} per minute). `
              : "You've used up your token budget for now. "}
            <strong>Retry after {duration(secondsLeft)}.</strong> Your message is kept below.
          </div>
        )}
        {safetyNotice && <div className="notice safety" role="status">{safetyNotice}</div>}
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
              {limited ? `Retry in ${duration(secondsLeft)}` : "Send"}
            </button>
          )}
        </div>
        {budget && tokensNow !== null && (
          <div className="budget" title="Per-user token bucket in Valkey">
            <div className="budget-bar">
              <div style={{ width: `${(100 * tokensNow) / budget.capacity}%` }} />
            </div>
            <span>
              Token budget {tokensNow} / {budget.capacity} · refills {budget.refill_per_min} per minute · answers capped
              at {budget.max_output_tokens} tokens
            </span>
          </div>
        )}
      </div>
    </main>
  );
}
