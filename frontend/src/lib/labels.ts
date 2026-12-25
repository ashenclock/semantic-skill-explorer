/** Centralized plain-Italian display labels hiding ML/internal jargon from primary UI views. */

export const MODEL_HUMAN_LABELS: Record<string, { name: string; group: string; color: string; short: string }> = {
  finetuned_v2_hardneg_110m: { name: "Nostro modello addestrato (110M)", group: "Addestrato", color: "#4F46E5", short: "Nostro IT (110M)" },
  hybrid_rrf_v2: { name: "Combinazione modello + parole chiave", group: "Combinato", color: "#10B981", short: "Ibrido v2" },
  finetuned_e5_base_hardneg_278m: { name: "Multilingua addestrato (278M)", group: "Addestrato", color: "#4F46E5", short: "E5 Addestrato (278M)" },
  hybrid_rrf_v2_rerank: { name: "Combinato + riordino avanzato", group: "Combinato", color: "#10B981", short: "Ibrido + Rerank" },
  tfidf_cosine: { name: "Frequenza parole (TF-IDF)", group: "Parole chiave", color: "#94A3B8", short: "TF-IDF" },
  bm25: { name: "Ricerca parole esatte (BM25)", group: "Parole chiave", color: "#94A3B8", short: "BM25" },
  gated_fusion_ensemble: { name: "Ensemble 5 modelli + sezioni", group: "Combinato", color: "#10B981", short: "Ensemble (5)" },
  exact_keyword: { name: "Parola chiave secca", group: "Parole chiave", color: "#94A3B8", short: "Keyword esatta" },
  hybrid_rrf_bge_m3: { name: "Combinato BGE-M3 + parole chiave", group: "Combinato", color: "#10B981", short: "Ibrido BGE-M3" },
  "qwen3_embedding_0.6b": { name: "Qwen3 Embedding (596M, base)", group: "Multilingua base", color: "#0EA5E9", short: "Qwen3 (596M)" },
  italian_biencoder: { name: "Modello italiano base (111M)", group: "Multilingua base", color: "#64748B", short: "SBERT-IT base" },
  snowflake_arctic_embed_l_v2: { name: "Snowflake Arctic v2 (568M, base)", group: "Multilingua base", color: "#0EA5E9", short: "Arctic v2 (568M)" },
  deepmount_ita_search: { name: "DeepMount Ita-Search (596M, base)", group: "Multilingua base", color: "#0EA5E9", short: "Ita-Search (596M)" },
  techwolf_jobbert_v3: { name: "TechWolf JobBERT-v3 (278M, HR)", group: "Specializzato HR", color: "#0284C7", short: "JobBERT-v3 (HR)" },
  multilingual_e5_large_instruct: { name: "E5-Large Instruct (560M, base)", group: "Multilingua base", color: "#0EA5E9", short: "E5-Large (560M)" },
  bge_m3_zeroshot: { name: "BGE-M3 (568M, base)", group: "Multilingua base", color: "#0EA5E9", short: "BGE-M3 (568M)" },
  techwolf_context_skill: { name: "TechWolf ConTeXT-Skill (110M, HR)", group: "Specializzato HR", color: "#0284C7", short: "ConTeXT (HR)" },
  multilingual_e5_base_zeroshot: { name: "E5-Base (278M, base)", group: "Multilingua base", color: "#0EA5E9", short: "E5-Base (278M)" },
};

export const CATEGORY_LEGEND: Array<{ key: string; label: string; color: string }> = [
  { key: "finetuned_compact", label: "Addestrati (nostri)", color: "#4F46E5" },
  { key: "hybrid_ensemble", label: "Combinati / Ensemble", color: "#10B981" },
  { key: "hr_domain_sota", label: "Specializzati HR", color: "#0284C7" },
  { key: "zero_shot_sota", label: "Multilingua base", color: "#0EA5E9" },
  { key: "lexical", label: "Solo parole chiave", color: "#94A3B8" },
];

export const GRAPH_RELATION_IT: Record<string, string> = {
  contains_passage: "contiene la frase",
  supports_evidence: "fornisce prova per",
  evidences_indicator: "mostra il segnale",
  matches_indicator: "mostra il segnale",
  operationalizes_construct: "è un segnale di",
  maps_to_esco: "corrisponde alla skill ESCO",
  aligned_with_skill: "corrisponde alla skill ESCO",
};

export const MIL_MODEL_LABELS: Record<string, string> = {
  tri_it_mlx_multi: "3 modelli insieme (IT + MLX + Multilingua)",
  italian_biencoder: "Modello italiano base (SBERT-IT)",
  dual_it_plus_mlx: "2 modelli insieme (IT + MLX)",
  mlx_embedding: "Modello Apple Silicon (E5-Small)",
};

export const QA_MODE_LABELS: Record<string, string> = {
  extractive_hybrid_rag_k4: "Estrattiva (4 frasi, senza LLM)",
  qwen35_4b_hybrid_rag_k4: "Qwen 4B locale (4 frasi, in cache)",
  qwen35_4b_hybrid_rag_k8: "Qwen 4B locale (8 frasi contestuali)",
  qwen35_4b_full_context: "Qwen 4B locale (intero CV)",
};

export const SKILL_LABELS_IT: Record<string, string> = {
  leadership: "Leadership",
  teamwork: "Lavoro di squadra",
  problem_solving: "Problem solving",
};

export const SKILL_COLORS: Record<string, string> = {
  leadership: "#4F46E5",
  teamwork: "#10B981",
  problem_solving: "#D97706",
};

export function qualitativeScore(score: number): { label: string; badgeClass: string } {
  if (score >= 0.7) return { label: "Alta", badgeClass: "bg-emerald-50 text-emerald-700" };
  if (score >= 0.45) return { label: "Media", badgeClass: "bg-amber-50 text-amber-800" };
  return { label: "Bassa", badgeClass: "bg-slate-100 text-slate-600" };
}

export function cleanGraphNodeLabel(label: string): string {
  // Replace verbose English psychometric suffixes with crisp Italian wording
  return label
    .replace(/Interpersonal Cooperation & Team Coordination Behavior.*$/i, "Collaborazione e coordinamento di team")
    .replace(/Transformational.*Leadership.*$/i, "Guida e coordinamento persone")
    .replace(/Analytical Problem Solving.*$/i, "Analisi e risoluzione problemi")
    .replace(/\(Salas et al\..*\)/gi, "")
    .replace(/\(Bartram.*\)/gi, "")
    .trim();
}

export function friendlyModelName(rawId: string): string {
  return MODEL_HUMAN_LABELS[rawId]?.name ?? rawId.replace(/_/g, " ");
}

export function friendlyRelation(rel: string): string {
  return GRAPH_RELATION_IT[rel] ?? rel.replace(/_/g, " ");
}
