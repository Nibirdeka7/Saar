export interface UserProfile {
  email: string;
  tenant: string;
  project_id?: string;
  admin: boolean;
  groups: string[];
  subject: string;
}

export interface Project {
  project_id: string;
  tenant_id: string;
  name: string;
  description: string;
  created_at: string;
}

export interface SourceCitation {
  index: number;
  document_id: string;
  title: string;
  page: number;
  section: string;
  score: number;
  excerpt: string;
}

export interface ChatResponse {
  answer: string;
  sources: SourceCitation[];
  status: string;
  thinking?: string;
  graph_context?: string[];
  conversation_id: string;
  project_id?: string;
  approval_id?: string;
}

export interface DocumentItem {
  id: string;
  title: string;
  status: string;
  file_type?: string;
  project_id?: string;
  current_version: number;
  created_at: string;
}

export interface DocumentArtifacts {
  document_id: string;
  title: string;
  summary: string;
  study_guide: string;
  visual_graph: {
    nodes: { id: string; label: string; type: string }[];
    edges: { id?: string; source: string; target: string; label: string }[];
  };
}

export interface GraphData {
  project_id: string;
  nodes: { id: string; label: string; type: string; document_id?: string }[];
  edges: { id: string; source: string; target: string; label: string }[];
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return localStorage.getItem("saar_auth_token");
}

export function setToken(token: string | null) {
  if (typeof window === "undefined") return;
  if (token) localStorage.setItem("saar_auth_token", token);
  else localStorage.removeItem("saar_auth_token");
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  projectId: string = "default"
): Promise<T> {
  const token = getToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "X-Project-Id": projectId,
    ...(options.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  const res = await fetch(path, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data as T;
}
