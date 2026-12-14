import { useState } from "react";
import type { Conversation } from "../api";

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
  const now = Date.now();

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
      <nav className="conversations">
        {props.error && <div className="side-error">Could not load chats.</div>}
        {["Today", "Previous 7 days", "Older"].map((g) =>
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
