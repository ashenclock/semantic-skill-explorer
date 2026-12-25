export interface SkillMeta {
  skill_id: string;
  label: string;
  preferred_label_it: string;
}

export interface ClusterMedoid {
  id: string;
  resume_id: string;
  cosine_to_centroid: number;
  preview_text: string;
  dominant_skill: string;
  skill_scores: Record<string, number>;
  section?: string | null;
}

export interface ClusterSummary {
  cluster_id: number;
  label: string;
  color: string;
  size: number;
  dev_count: number;
  test_count: number;
  keywords: string[];
  avg_skill_scores: Record<string, number>;
  dominant_skill_counts: Record<string, number>;
  dominant_skill_pct: Record<string, number>;
  centroid_coords: number[];
  medoid: ClusterMedoid;
  top_representatives: Array<{
    id: string;
    resume_id: string;
    cosine_to_centroid: number;
    preview_text: string;
    dominant_skill: string;
    section?: string | null;
  }>;
}

export interface GlobalMedoid {
  id: string;
  resume_id: string;
  cluster_id: number;
  cosine_to_global_centroid: number;
  mean_corpus_similarity: number;
  dominant_skill: string;
  skill_scores: Record<string, number>;
  global_avg_skill_scores: Record<string, number>;
  preview_text: string;
  coords: number[];
  top_global_representatives: Array<{
    id: string;
    resume_id: string;
    cosine_to_global_centroid: number;
  }>;
}

export interface ClusterPoint {
  id: string;
  resume_id: string;
  cluster_id: number;
  color: string;
  coords: number[];
  split: string;
  dominant_skill: string;
  skill_scores: Record<string, number>;
  cosine_to_cluster_centroid: number;
  cosine_to_global_centroid: number;
  is_cluster_medoid: boolean;
  is_global_medoid: boolean;
  preview_text: string;
  n_passages?: number;
  sections?: string[];
  section?: string;
  text?: string;
  top_evidence?: Record<string, { passage_id: string; section: string; score: number; text: string }>;
}

export interface ComparisonRow {
  model_name: string;
  label: string;
  full_label: string;
  silhouette_cosine: number | null;
  ari_vs_dominant_skill: number | null;
  nmi_vs_dominant_skill: number | null;
  blind_panel_n: number | null;
  blind_panel_silhouette_cosine: number | null;
  blind_panel_true_silhouette: number | null;
  blind_panel_ari: number | null;
  blind_panel_nmi: number | null;
}

export interface ClusterResponse {
  mode: "resumes" | "evidence_passages";
  model_name: string;
  model_label: string;
  matrix_source: string;
  skill_vector_source: string;
  projection_method: string;
  n_components: number;
  explained_variance_ratio: number[] | null;
  fallback_reason: string | null;
  n_items: number;
  n_clusters: number;
  embedding_dim: number;
  metrics: {
    silhouette_cosine: number | null;
    ari_vs_dominant_skill: number | null;
    nmi_vs_dominant_skill: number | null;
    blind_panel_validation: {
      n_passages: number;
      true_label_silhouette_cosine: number;
      silhouette_cosine: number | null;
      ari: number | null;
      nmi: number | null;
    } | null;
  };
  skills: SkillMeta[];
  global_medoid: GlobalMedoid;
  clusters: ClusterSummary[];
  points: ClusterPoint[];
  pretrained_vs_sota_comparison: ComparisonRow[];
}

export interface ResumeDetail {
  resume_id: string;
  model_name: string;
  split: string;
  n_passages: number;
  sections: string[];
  skill_summary: Array<{
    skill_id: string;
    label: string;
    score: number;
    top_passage_id: string;
    top_section: string;
    top_score: number;
    top_text: string;
  }>;
  passages: Array<{
    passage_id: string;
    section: string;
    text: string;
    char_start: number;
    char_end: number;
    word_count: number;
  }>;
}

export interface UploadClusterResult {
  filename: string;
  n_passages_extracted: number;
  alignment_method: string;
  assigned_cluster: {
    cluster_id: number;
    label: string;
    color: string;
    keywords: string[];
    similarity_to_centroid: number;
  };
  nearest_cluster_medoid: {
    resume_id: string;
    cosine_to_cluster_centroid: number;
    similarity_to_uploaded: number;
    preview_text: string;
  };
  all_cluster_similarities: Array<{ cluster_id: number; label: string; similarity: number }>;
  similar_cvs: Array<{ resume_id: string; cluster_id: number; cosine_similarity: number; preview_text: string }>;
  skill_evidence: Array<{ skill_id: string; label: string; score: number; section: string; text: string }>;
  note: string;
}

export interface SearchHit {
  passage_id: string;
  resume_id: string;
  section: string;
  score: number;
  rank: number;
  text: string;
  matched_terms: string[];
  method: string;
}

export interface SearchResponse {
  query: string;
  method: "semantic" | "lexical" | "compare";
  semantic_label: string;
  used_sota_cache: boolean;
  semantic_results: SearchHit[];
  lexical_results: SearchHit[];
  overlap_count: number;
  only_semantic_count: number;
  only_lexical_count: number;
  qa_answer: {
    source: string;
    text: string;
    citations: Array<{ passage_id: string; resume_id: string; score: number }>;
  } | null;
}

export interface GraphNode {
  id: string;
  node_type: string;
  label: string;
  layer: number;
  resume_id?: string | null;
  passage_id?: string | null;
  skill_id?: string | null;
  full_text?: string;
}

export interface GraphEdge {
  edge_id: string;
  source_id: string;
  target_id: string;
  source_label: string;
  target_label: string;
  source_type: string;
  target_type: string;
  relation: string;
  score: number;
  resume_id: string;
  section: string;
  skill_id: string;
  supporting_passage_id: string;
  supporting_text: string;
  matched_terms: string[];
}

export interface GraphResponse {
  source_model: string;
  summary: Record<string, unknown>;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface BenchmarkResponse {
  sota_leaderboard: Array<Record<string, unknown>>;
  ablations: Array<Record<string, unknown>>;
  panel_agreement: Record<string, unknown>;
  gated_mil: Record<string, unknown>;
  local_llm_qa: Record<string, unknown>;
  ats_lexical_gap: Record<string, unknown>;
  opensource_ats_colab?: Record<string, unknown>;
  research_extensions?: Record<string, unknown>;
  clef_systemone_colab?: Record<string, unknown>;
  ats_contracts: Record<string, unknown>;
  real_ai_ats_guide: Array<{ platform: string; category: string; access: string; capability: string }>;
}

export interface QueueItem {
  passage_id: string;
  resume_id: string;
  section: string;
  skill_id: string;
  skill_label: string;
  text: string;
  already_annotated: boolean;
  blind_panel_reveal: {
    panel_pos_votes: string;
    proposed_label: string;
    panel_rationales: string;
  };
}

export interface AnnotationQueueResponse {
  total_queue: number;
  human_gold_count: number;
  remaining_count: number;
  items: QueueItem[];
}

export interface TaxonomySkill {
  skill_id: string;
  esco_uri: string;
  esco_version?: string;
  preferred_label_it: string;
  preferred_label_en: string;
  esco_description_it: string;
  custom_psychological_definition_it: string;
  alternative_labels_it: string[];
  synonyms_it: string[];
  positive_examples_it: string[];
  negative_examples_it: string[];
  behavioral_indicators: Array<{
    indicator_id: string;
    label: string;
    description: string;
    cue_phrases_it: string[];
  }>;
}
