import { useCallback, useEffect, useMemo, useState } from "react";
import { Route, Routes, useNavigate, useParams } from "react-router-dom";
import { Api, Conversation } from "./api";
import { currentSession, Session } from "./auth";
import type { AppConfig } from "./config";
import Sidebar from "./components/Sidebar";
import Chat from "./components/Chat";
import SignIn from "./components/SignIn";

export default function App({ config }: { config: AppConfig }) {
  return (
    <Routes>
      <Route path="/" element={<Authed config={config} />} />
      <Route path="/c/:conversationId" element={<Authed config={config} />} />
    </Routes>
  );
}

function Authed({ config }: { config: AppConfig }) {
  const [session, setSession] = useState<Session | null | undefined>(undefined);
  const load = useCallback(() => {
    currentSession().then(setSession);
  }, []);
  useEffect(load, [load]);

  if (session === undefined) return <div className="center-note">Loading…</div>;
  if (session === null) return <SignIn onSignedIn={load} />;
  return <Workspace config={config} session={session} />;
}

function Workspace({ config, session }: { config: AppConfig; session: Session }) {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const api = useMemo(() => new Api(config.apiBase, session, () => session.signOut()), [config.apiBase, session]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [listError, setListError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setConversations(await api.listConversations());
      setListError(null);
    } catch (e) {
      setListError(String(e));
    }
  }, [api]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const onRename = async (id: string, title: string) => {
    await api.rename(id, title);
    refresh();
  };
  const onDelete = async (id: string) => {
    await api.remove(id);
    if (id === conversationId) navigate("/");
    refresh();
  };

  return (
    <div className="layout">
      <Sidebar
        conversations={conversations}
        activeId={conversationId}
        email={session.email}
        error={listError}
        onNew={() => navigate("/")}
        onOpen={(id) => navigate(`/c/${id}`)}
        onRename={onRename}
        onDelete={onDelete}
        onSignOut={() => session.signOut()}
        onSearch={(q, signal) => api.search(q, signal)}
      />
      {/* No key on purpose: a key change would remount Chat and abort the stream of the
          first message when a new chat gets its id. Chat resets itself on route changes. */}
      <Chat
        api={api}
        conversationId={conversationId}
        onCreated={(id) => navigate(`/c/${id}`, { replace: true, state: { fresh: true } })}
        onChanged={refresh}
      />
    </div>
  );
}
