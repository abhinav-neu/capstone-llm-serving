import { useEffect, useRef, useState } from "react";
import { ApiError, Conversation, SearchHit } from "../api";
import SearchResults from "./SearchResults";

interface Props {
  conversations: Conversation[];
  activeId?: string;
  email: string;
  error: string | null;
  onNew(): void;
  onOpen(id: string): void;
  onRename(id: string, title: string): Promise<void>;
  onDelete(id: string): Promise<void>;
  onSignOut(): void;
  onSearch(q: string, signal: AbortSignal): Promise<SearchHit[]>;
}

const DEBOUNCE_MS = 250;

function searchError(e: unknown): string {
  if (e instanceof ApiError && e.status === 429) return `Too many searches, try again in ${e.retryAfter || 60} s`;
  return "Search is unavailable right now.";
}

const DAY = 24 * 60 * 60 * 1000;

function groupOf(updatedAt: number, now: number): string {
  const startOfToday = new Date(now).setHours(0, 0, 0, 0);
  if (updatedAt >= startOfToday) return "Today";
  if (updatedAt >= startOfToday - 6 * DAY) return "Previous 7 days";
  return "Older";
}

export default function Sidebar(props: Props) {
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchErr, setSearchErr] = useState<string | null>(null);
  const box = useRef<HTMLInputElement>(null);
  const now = Date.now();
  const q = query.trim();

  // Debounced search; a newer query (or a list refresh after rename/delete) aborts the older
  // request, so a slow old answer never replaces a newer one.
  useEffect(() => {
    if (!q) {
      setHits(null);
      setSearchErr(null);
      return;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(async () => {
      setSearching(true);
      try {
        const found = await props.onSearch(q, ctrl.signal);
        if (!ctrl.signal.aborted) {
          setHits(found);
          setSearchErr(null);
        }
      } catch (e) {
        if (!ctrl.signal.aborted) setSearchErr(searchError(e));
      } finally {
        if (!ctrl.signal.aborted) setSearching(false);
      }
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, props.conversations]);

  // "/" focuses search from anywhere that is not a text field.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.key !== "/" || t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
      e.preventDefault();
      box.current?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const groups: Record<string, Conversation[]> = {};
  for (const c of props.conversations) (groups[groupOf(c.updated_at, now)] ??= []).push(c);

  const startRename = (c: Conversation) => {
    setEditing(c.conversation_id);
    setDraft(c.title);
  };
  const commitRename = async (id: string) => {
    const title = draft.trim();
    setEditing(null);
    if (title) await props.onRename(id, title);
  };

  return (
    <aside className="sidebar">
      <div className="brand">Capstone</div>
      <button className="new-chat" onClick={props.onNew}>
        + New chat
      </button>
      <div className="search">
        <input
          ref={box}
          type="search"
          placeholder="Search chats  /"
          aria-label="Search chats"
          value={query}
          maxLength={100}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setQuery("");
              box.current?.blur();
            }
          }}
        />
      </div>
      <nav className="conversations">
        {props.error && <div className="side-error">Could not load chats.</div>}
        {q ? (
          <SearchResults
            query={q}
            hits={hits}
            loading={searching}
            error={searchErr}
            activeId={props.activeId}
            onOpen={props.onOpen}
          />
        ) : null}
        {!q && ["Today", "Previous 7 days", "Older"].map((g) =>
          groups[g] ? (
            <section key={g}>
              <h2>{g}</h2>
              {groups[g].map((c) => (
                <div
                  key={c.conversation_id}
                  className={"conv" + (c.conversation_id === props.activeId ? " active" : "")}
                  onClick={() => editing !== c.conversation_id && props.onOpen(c.conversation_id)}
                >
                  {editing === c.conversation_id ? (
                    <input
                      autoFocus
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      onBlur={() => commitRename(c.conversation_id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commitRename(c.conversation_id);
                        if (e.key === "Escape") setEditing(null);
                      }}
                    />
                  ) : (
                    <>
                      <span className="title">{c.title}</span>
                      <span className="actions">
                        <button
                          title="Rename"
                          onClick={(e) => {
                            e.stopPropagation();
                            startRename(c);
                          }}
                        >
                          ✎
                        </button>
                        <button
                          title="Delete"
                          onClick={(e) => {
                            e.stopPropagation();
                            if (window.confirm(`Delete "${c.title}"? This cannot be undone.`)) props.onDelete(c.conversation_id);
                          }}
                        >
                          🗑
                        </button>
                      </span>
                    </>
                  )}
                </div>
              ))}
            </section>
          ) : null,
        )}
      </nav>
      <footer className="account">
        <span className="email" title={props.email}>
          {props.email}
        </span>
        <button onClick={props.onSignOut}>Sign out</button>
      </footer>
    </aside>
  );
}
