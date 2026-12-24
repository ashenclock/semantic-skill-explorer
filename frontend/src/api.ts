import type {
  AnnotationQueueResponse,
  BenchmarkResponse,
  ClusterResponse,
  GraphResponse,
  ResumeDetail,
  SearchResponse,
  SkillMeta,
  TaxonomySkill,
  UploadClusterResult,
} from "./types";

const jsonHeaders = { "Content-Type": "application/json" };

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    let msg = `HTTP ${res.status}`;
    try {
      const parsed = JSON.parse(text);
      if (parsed.detail) msg = String(parsed.detail);
    } catch {
      if (text) msg = text.slice(0, 200);
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    fetchJson<{ status: string; resumes: number; passages: number; cached_models: string[]; human_gold_count: number }>("/api/health"),

  presets: () =>
    fetchJson<{
      queries: Array<{ short: string; query: string }>;
      skills: SkillMeta[];
      cached_models: Array<{ id: string; label: string; short: string; source: string }>;
    }>("/api/presets"),

  clusters: (params: { model: string; mode: "resumes" | "evidence_passages"; k: number; projection: "pca" | "umap"; dims: 2 | 3 }) => {
    const qs = new URLSearchParams({
      model: params.model,
      mode: params.mode,
      k: String(params.k),
      projection: params.projection,
      dims: String(params.dims),
    });
    return fetchJson<ClusterResponse>(`/api/clusters?${qs.toString()}`);
  },

  resumeDetail: (resumeId: string, model: string) =>
    fetchJson<ResumeDetail>(`/api/resumes/${encodeURIComponent(resumeId)}?model=${encodeURIComponent(model)}`),

  uploadCv: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return fetchJson<UploadClusterResult>("/api/upload-cv", { method: "POST", body: fd });
  },

  search: (payload: { query: string; method: "semantic" | "lexical" | "compare"; top_k: number; include_qa: boolean }) =>
    fetchJson<SearchResponse>("/api/search", { method: "POST", headers: jsonHeaders, body: JSON.stringify(payload) }),

  graph: (params: { skillIds: string[]; minScore: number; maxResumes: number }) => {
    const qs = new URLSearchParams({
      skill_ids: params.skillIds.join(","),
      min_score: String(params.minScore),
      max_resumes: String(params.maxResumes),
    });
    return fetchJson<GraphResponse>(`/api/graph?${qs.toString()}`);
  },

  benchmarks: () => fetchJson<BenchmarkResponse>("/api/benchmarks"),

  annotationQueue: () => fetchJson<AnnotationQueueResponse>("/api/annotations/queue"),

  submitAnnotation: (payload: {
    passage_id: string;
    resume_id: string;
    skill_id: string;
    label: number;
    evidence_explicitness: "explicit" | "implicit" | "none";
    annotator_id: string;
    rationale: string;
  }) => fetchJson<{ status: string; annotation_id: string; human_gold_count: number }>("/api/annotations", {
    method: "POST",
    headers: jsonHeaders,
    body: JSON.stringify(payload),
  }),

  taxonomy: () => fetchJson<{ skills: TaxonomySkill[] }>("/api/taxonomy"),

  updateTaxonomy: (skillId: string, payload: Partial<TaxonomySkill>) =>
    fetchJson<{ status: string; skill: TaxonomySkill }>(`/api/taxonomy/${encodeURIComponent(skillId)}`, {
      method: "PUT",
      headers: jsonHeaders,
      body: JSON.stringify(payload),
    }),
};
