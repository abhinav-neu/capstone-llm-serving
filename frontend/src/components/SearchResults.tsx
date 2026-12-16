import type { ReactNode } from "react";
import type { SearchHit } from "../api";

const MARK_START = "";
const MARK_END = "";

/** Turns "a b c" into ["a ", <mark>b</mark>, " c"]. Chat text is only ever a
 * React text node here, so nothing in it can become markup. */
export function highlight(snippet: string) {
  const out: ReactNode[] = [];
  let rest = snippet;
  let key = 0;
  for (;;) {
    const start = rest.indexOf(MARK_START);
    if (start < 0) break;
    const end = rest.indexOf(MARK_END, start + 1);
    if (end < 0) break;
    if (start > 0) out.push(rest.slice(0, start));
    out.push(<mark key={key++}>{rest.slice(start + 1, end)}</mark>);
    rest = rest.slice(end + 1);
  }
  if (rest) out.push(rest.split(MARK_START).join("").split(MARK_END).join(""));
  return out;
}

function ago(ms: number, now: number): string {
  const min = Math.round((now - ms) / 60000);
  if (min < 1) return "just now";
  if (min < 60) return `${min} min ago`;
  const h = Math.round(min / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  return d < 30 ? `${d} d ago` : new Date(ms).toLocaleDateString();
}

interface Props {
  query: string;
  hits: SearchHit[] | null;
  loading: boolean;
  error: string | null;
  activeId?: string;
  onOpen(id: string): void;
}

export default function SearchResults({ query, hits, loading, error, activeId, onOpen }: Props) {
  const now = Date.now();
  if (error) return <div className="search-note">{error}</div>;
  if (hits === null) return <div className="search-note">Searching…</div>;
  return (
    <section className={"search-results" + (loading ? " loading" : "")} aria-live="polite">
      <h2>{hits.length ? `Results for “${query}”` : ""}</h2>
      {hits.length === 0 && !loading && <div className="search-note">No chats match “{query}”</div>}
      {hits.map((h) => (
        <div
          key={h.conversation_id}
          className={"hit" + (h.conversation_id === activeId ? " active" : "")}
          onClick={() => onOpen(h.conversation_id)}
        >
          <div className="hit-top">
            <span className="title">
              {h.match.kind === "conversation" && h.snippet ? highlight(h.snippet) : h.title}
            </span>
            <span className="when">{ago(h.updated_at, now)}</span>
          </div>
          {h.snippet && h.match.kind !== "conversation" && <div className="snippet">{highlight(h.snippet)}</div>}
        </div>
      ))}
    </section>
  );
}
