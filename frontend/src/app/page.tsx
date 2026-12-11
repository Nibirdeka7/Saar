"use client";

import React, { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Brain,
  CheckCircle2,
  FileText,
  Globe,
  LogOut,
  MessageSquare,
  Network,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import KnowledgeGraph from "@/components/KnowledgeGraph";
import {
  apiFetch,
  ChatResponse,
  DocumentArtifacts,
  DocumentItem,
  getToken,
  GraphData,
  Project,
  setToken,
  SourceCitation,
  UserProfile,
} from "@/lib/api";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  thinking?: string;
  sources?: SourceCitation[];
  graphContext?: string[];
}

export default function SaarWorkspace() {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authTenant, setAuthTenant] = useState("demo-workspace");
  const [authAdmin, setAuthAdmin] = useState(false);
  const [authError, setAuthError] = useState("");

  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState("default");
  const [newProjectName, setNewProjectName] = useState("");

  const [activeTab, setActiveTab] = useState<"chat" | "docs" | "graph" | "approvals" | "metrics">("chat");

  // Chat state
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [useReasoning, setUseReasoning] = useState(false);
  const [enableWebSearch, setEnableWebSearch] = useState(false);
  const [loadingChat, setLoadingChat] = useState(false);

  // Documents & Artifacts state
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [selectedArtifact, setSelectedArtifact] = useState<DocumentArtifacts | null>(null);
  const [uploading, setUploading] = useState(false);

  // Knowledge Graph state
  const [graphData, setGraphData] = useState<GraphData>({ project_id: "default", nodes: [], edges: [] });

  // Approvals & Metrics
  const [approvals, setApprovals] = useState<any[]>([]);
  const [metricsData, setMetricsData] = useState<any>(null);
  const [statusMsg, setStatusMsg] = useState("");

  useEffect(() => {
    if (getToken()) {
      apiFetch<UserProfile>("/api/auth/me", {}, projectId)
        .then((u) => {
          setUser(u);
          loadProjects();
        })
        .catch(() => {
          setToken(null);
          setUser(null);
        });
    }
  }, []);

  async function loadProjects() {
    try {
      const res = await apiFetch<{ projects: Project[] }>("/api/projects", {}, projectId);
      setProjects(res.projects);
    } catch {}
  }

  async function loadDocs(pid = projectId) {
    try {
      const res = await apiFetch<{ documents: DocumentItem[] }>(
        `/api/documents?project_id=${encodeURIComponent(pid)}`,
        {},
        pid
      );
      setDocs(res.documents);
    } catch {}
  }

  async function loadGraph(pid = projectId) {
    try {
      const res = await apiFetch<GraphData>(`/api/graph?project_id=${encodeURIComponent(pid)}`, {}, pid);
      setGraphData(res);
    } catch {}
  }

  async function loadApprovals() {
    try {
      const res = await apiFetch<{ approvals: any[] }>("/api/approvals", {}, projectId);
      setApprovals(res.approvals);
    } catch (e: any) {
      setStatusMsg(e.message);
    }
  }

  async function loadMetrics() {
    try {
      const m = await apiFetch<any>("/api/admin/metrics", {}, projectId);
      setMetricsData(m);
    } catch (e: any) {
      setStatusMsg(e.message);
    }
  }

  async function handleAuthSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAuthError("");
    try {
      const endpoint = authMode === "login" ? "/api/auth/login" : "/api/auth/register";
      const payload =
        authMode === "login"
          ? { email: authEmail, password: authPassword }
          : { email: authEmail, password: authPassword, tenant: authTenant, admin: authAdmin };
      const res = await apiFetch<{ token: string; user: UserProfile }>(endpoint, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setToken(res.token);
      setUser(res.user);
      loadProjects();
    } catch (err: any) {
      setAuthError(err.message);
    }
  }

  async function handleCreateProject(e: React.FormEvent) {
    e.preventDefault();
    if (!newProjectName.trim()) return;
    const res = await apiFetch<{ project: Project }>(
      "/api/projects",
      { method: "POST", body: JSON.stringify({ name: newProjectName }) },
      projectId
    );
    setNewProjectName("");
    await loadProjects();
    setProjectId(res.project.project_id);
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setStatusMsg(`Uploading ${file.name}...`);
    try {
      const init = await apiFetch<{
        document_id: string;
        upload_url: string;
        headers: Record<string, string>;
        storage: string;
      }>(
        "/api/documents/uploads",
        { method: "POST", body: JSON.stringify({ filename: file.name, project_id: projectId }) },
        projectId
      );

      const putHeaders: Record<string, string> = { ...init.headers };
      if (init.storage === "local" && getToken()) {
        putHeaders["Authorization"] = `Bearer ${getToken()}`;
      }
      const up = await fetch(init.upload_url, { method: "PUT", headers: putHeaders, body: file });
      if (!up.ok) throw new Error("Upload transfer failed");

      setStatusMsg("Indexing Parent-Child chunks, pgvector, and Knowledge Graph...");
      await apiFetch(
        "/api/documents/complete",
        { method: "POST", body: JSON.stringify({ document_id: init.document_id }) },
        projectId
      );
      setStatusMsg(`Indexed ${file.name} successfully!`);
      await loadDocs();
      await loadGraph();
    } catch (err: any) {
      setStatusMsg(err.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim() || loadingChat) return;
    const q = question.trim();
    setQuestion("");
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setLoadingChat(true);

    try {
      const res = await apiFetch<ChatResponse>(
        "/api/chat",
        {
          method: "POST",
          body: JSON.stringify({
            question: q,
            conversation_id: conversationId,
            project_id: projectId,
            use_reasoning: useReasoning,
            enable_web_search: enableWebSearch,
          }),
        },
        projectId
      );
      if (res.conversation_id) setConversationId(res.conversation_id);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          thinking: res.thinking,
          sources: res.sources,
          graphContext: res.graph_context,
        },
      ]);
    } catch (err: any) {
      setMessages((prev) => [...prev, { role: "assistant", content: `Error: ${err.message}` }]);
    } finally {
      setLoadingChat(false);
    }
  }

  if (!user) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-100 p-4">
        <div className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-8 shadow-lg">
          <div className="mb-6 text-center">
            <div className="text-xl font-extrabold tracking-tight text-slate-900">
              ✦ SAAR <span className="font-medium text-blue-600">v3</span>
            </div>
            <p className="mt-1 text-sm text-slate-500">
              Agentic Multimodal &amp; Graph RAG Platform
            </p>
          </div>

          <div className="mb-5 flex rounded-lg bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setAuthMode("login")}
              className={`flex-1 rounded-md py-2 text-sm font-semibold ${
                authMode === "login" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"
              }`}
            >
              Sign in
            </button>
            <button
              type="button"
              onClick={() => setAuthMode("register")}
              className={`flex-1 rounded-md py-2 text-sm font-semibold ${
                authMode === "register" ? "bg-white text-slate-900 shadow-sm" : "text-slate-500"
              }`}
            >
              Create account
            </button>
          </div>

          <form onSubmit={handleAuthSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Email</label>
              <input
                type="email"
                required
                value={authEmail}
                onChange={(e) => setAuthEmail(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                placeholder="name@company.com"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Password</label>
              <input
                type="password"
                required
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                placeholder="••••••••"
              />
            </div>
            {authMode === "register" && (
              <>
                <div>
                  <label className="block text-xs font-semibold text-slate-700 mb-1">Tenant / Workspace</label>
                  <input
                    type="text"
                    required
                    value={authTenant}
                    onChange={(e) => setAuthTenant(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
                  />
                </div>
                <label className="flex items-center gap-2 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={authAdmin}
                    onChange={(e) => setAuthAdmin(e.target.checked)}
                  />
                  Grant Workspace Admin permissions (Approvals &amp; Guardrails)
                </label>
              </>
            )}
            {authError && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
                {authError}
              </div>
            )}
            <button
              type="submit"
              className="w-full rounded-lg bg-blue-600 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 transition"
            >
              {authMode === "login" ? "Sign in ↗" : "Create account ↗"}
            </button>
          </form>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto flex min-h-screen max-w-6xl flex-col px-4 sm:px-6">
      {/* Header */}
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 py-4">
        <div className="flex items-center gap-3">
          <div className="text-lg font-extrabold tracking-tight text-slate-900">
            ✦ SAAR <span className="text-blue-600 font-semibold">v3</span>
          </div>
          <select
            value={projectId}
            onChange={(e) => {
              const pid = e.target.value;
              setProjectId(pid);
              loadDocs(pid);
              loadGraph(pid);
            }}
            className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-semibold text-slate-700"
          >
            {projects.map((p) => (
              <option key={p.project_id} value={p.project_id}>
                Project: {p.name}
              </option>
            ))}
          </select>
        </div>

        <nav className="flex items-center gap-1 rounded-full border border-slate-200 bg-white p-1 shadow-xs">
          {(
            [
              ["chat", "Chat", MessageSquare],
              ["docs", "Documents", FileText],
              ["graph", "Knowledge Graph", Network],
              ["approvals", "Approvals", ShieldCheck],
              ["metrics", "Metrics", Sparkles],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              onClick={() => {
                setActiveTab(id);
                if (id === "docs") loadDocs();
                if (id === "graph") loadGraph();
                if (id === "approvals") loadApprovals();
                if (id === "metrics") loadMetrics();
              }}
              className={`flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold transition ${
                activeTab === id ? "bg-blue-600 text-white" : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1 text-xs">
          <span className="font-medium text-slate-700">{user.email}</span>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-bold uppercase text-slate-600">
            {user.admin ? "Admin" : "Member"}
          </span>
          <button
            onClick={() => {
              setToken(null);
              setUser(null);
            }}
            className="text-slate-400 hover:text-red-600"
            title="Sign out"
          >
            <LogOut className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>

      {statusMsg && (
        <div className="mt-3 rounded-lg border border-blue-200 bg-blue-50 px-4 py-2 text-xs font-medium text-blue-800">
          {statusMsg}
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 py-6">
        {activeTab === "chat" && (
          <div className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1.5 text-xs font-medium text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useReasoning}
                    onChange={(e) => setUseReasoning(e.target.checked)}
                  />
                  <Brain className="h-3.5 w-3.5 text-purple-600" />
                  Extended Thinking (Claude Sonnet)
                </label>
                <label className="flex items-center gap-1.5 text-xs font-medium text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enableWebSearch}
                    onChange={(e) => setEnableWebSearch(e.target.checked)}
                  />
                  <Globe className="h-3.5 w-3.5 text-emerald-600" />
                  Web Reflection (Exa / Tavily)
                </label>
              </div>
              <button
                onClick={() => {
                  setConversationId(null);
                  setMessages([]);
                }}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                + New Conversation
              </button>
            </div>

            <div className="min-h-[400px] space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              {!messages.length && (
                <div className="py-16 text-center">
                  <h2 className="text-xl font-bold text-slate-900">
                    Ask SAAR v3 across Documents, Images &amp; Knowledge Graphs
                  </h2>
                  <p className="mt-1 text-sm text-slate-500">
                    Powered by Hybrid pgvector + Okapi BM25 + Cohere Rerank + Neo4j Graph RAG.
                  </p>
                </div>
              )}

              {messages.map((m, i) => (
                <div
                  key={i}
                  className={`rounded-xl p-4 text-sm ${
                    m.role === "user"
                      ? "ml-auto max-w-2xl bg-blue-600 text-white"
                      : "mr-auto max-w-3xl border border-slate-200 bg-slate-50 text-slate-900"
                  }`}
                >
                  {m.thinking && (
                    <details className="mb-3 rounded-lg border border-purple-200 bg-purple-50 p-2.5 text-xs text-purple-900">
                      <summary className="cursor-pointer font-semibold">
                        Extended Thinking Trace
                      </summary>
                      <pre className="mt-2 whitespace-pre-wrap font-mono text-[11px]">{m.thinking}</pre>
                    </details>
                  )}

                  <div className="prose prose-sm max-w-none">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                  </div>

                  {m.graphContext && m.graphContext.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {m.graphContext.map((g, gi) => (
                        <span
                          key={gi}
                          className="rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700"
                        >
                          {g}
                        </span>
                      ))}
                    </div>
                  )}

                  {m.sources && m.sources.length > 0 && (
                    <div className="mt-3 space-y-1.5 border-t border-slate-200 pt-2">
                      {m.sources.map((s) => (
                        <details key={s.index} className="text-xs text-slate-600">
                          <summary className="cursor-pointer font-medium">
                            [{s.index}] {s.title} — Page {s.page} (score {s.score})
                          </summary>
                          <p className="mt-1 rounded bg-white p-2 border border-slate-200">{s.excerpt}</p>
                        </details>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <form onSubmit={handleAsk} className="flex gap-2">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask a question about your project documents..."
                className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm focus:border-blue-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={loadingChat}
                className="flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                {loadingChat ? "Thinking..." : "Ask SAAR"}
              </button>
            </form>
          </div>
        )}

        {activeTab === "docs" && (
          <div className="space-y-6 rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-lg font-bold">Multimodal Knowledge Library</h2>
                <p className="text-xs text-slate-500">
                  Upload PDF, DOCX, TXT, MD, or Images (PNG/JPG/WEBP). Stored via S3 or local fallback.
                </p>
              </div>
              <div className="flex items-center gap-3">
                <form onSubmit={handleCreateProject} className="flex gap-2">
                  <input
                    type="text"
                    value={newProjectName}
                    onChange={(e) => setNewProjectName(e.target.value)}
                    placeholder="New project name..."
                    className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs"
                  />
                  <button
                    type="submit"
                    className="flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold hover:bg-slate-50"
                  >
                    <Plus className="h-3.5 w-3.5" /> Project
                  </button>
                </form>
                <label className="flex cursor-pointer items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700">
                  <Upload className="h-3.5 w-3.5" />
                  {uploading ? "Uploading..." : "Upload File"}
                  <input
                    type="file"
                    className="hidden"
                    accept=".pdf,.docx,.txt,.md,.png,.jpg,.jpeg,.webp"
                    onChange={handleUpload}
                    disabled={uploading}
                  />
                </label>
              </div>
            </div>

            <div className="divide-y divide-slate-200 border rounded-xl">
              {docs.map((d) => (
                <div key={d.id} className="flex items-center justify-between p-4 text-sm">
                  <div>
                    <div className="font-semibold text-slate-900">{d.title}</div>
                    <div className="text-xs text-slate-500">
                      Status: {d.status} · Type: {d.file_type || "document"} · v{d.current_version}
                    </div>
                  </div>
                  <button
                    onClick={async () => {
                      try {
                        const art = await apiFetch<DocumentArtifacts>(
                          `/api/documents/${d.id}/artifacts`,
                          {},
                          projectId
                        );
                        setSelectedArtifact(art);
                      } catch (err: any) {
                        setStatusMsg(err.message);
                      }
                    }}
                    className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    View Summary &amp; Study Guide
                  </button>
                </div>
              ))}
              {!docs.length && (
                <div className="p-8 text-center text-xs text-slate-500">
                  No documents in this project yet.
                </div>
              )}
            </div>

            {selectedArtifact && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
                <h3 className="font-bold text-slate-900">{selectedArtifact.title} — Artifacts</h3>
                <div>
                  <div className="text-xs font-semibold uppercase text-slate-500">Summary</div>
                  <p className="mt-1 text-sm text-slate-800">{selectedArtifact.summary}</p>
                </div>
                {selectedArtifact.study_guide && (
                  <div>
                    <div className="text-xs font-semibold uppercase text-slate-500">Study Guide</div>
                    <div className="prose prose-sm mt-1">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {selectedArtifact.study_guide}
                      </ReactMarkdown>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {activeTab === "graph" && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-lg font-bold">Knowledge Graph Explorer</h2>
                <p className="text-xs text-slate-500">
                  Tenant- &amp; project-scoped entities and relationships from Neo4j AuraDB.
                </p>
              </div>
              <button
                onClick={() => loadGraph()}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold"
              >
                ↻ Refresh Graph
              </button>
            </div>
            <KnowledgeGraph nodes={graphData.nodes} edges={graphData.edges} />
          </div>
        )}

        {activeTab === "approvals" && (
          <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <h2 className="text-lg font-bold">Human-in-the-Loop Approvals</h2>
            <div className="space-y-3">
              {approvals.map((a) => (
                <div key={a.id} className="flex items-center justify-between rounded-xl border p-4 text-sm">
                  <div>
                    <div className="font-semibold">{a.question}</div>
                    <div className="text-xs text-slate-500">
                      Requester: {a.requester} · Status: {a.status}
                    </div>
                  </div>
                  {a.status === "pending" && (
                    <div className="flex gap-2">
                      <button
                        onClick={async () => {
                          await apiFetch(`/api/approvals/${a.id}/decision`, {
                            method: "POST",
                            body: JSON.stringify({ approve: true }),
                          });
                          loadApprovals();
                        }}
                        className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white"
                      >
                        <CheckCircle2 className="inline h-3.5 w-3.5 mr-1" /> Approve
                      </button>
                      <button
                        onClick={async () => {
                          await apiFetch(`/api/approvals/${a.id}/decision`, {
                            method: "POST",
                            body: JSON.stringify({ approve: false }),
                          });
                          loadApprovals();
                        }}
                        className="rounded-lg bg-red-600 px-3 py-1.5 text-xs font-semibold text-white"
                      >
                        Reject
                      </button>
                    </div>
                  )}
                </div>
              ))}
              {!approvals.length && (
                <div className="text-xs text-slate-500">No approval requests found.</div>
              )}
            </div>
          </div>
        )}

        {activeTab === "metrics" && (
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <h2 className="text-lg font-bold mb-3">Operational Metrics</h2>
            <pre className="rounded-xl bg-slate-900 p-4 text-xs text-slate-100 overflow-auto">
              {JSON.stringify(metricsData, null, 2)}
            </pre>
          </div>
        )}
      </main>
    </div>
  );
}
