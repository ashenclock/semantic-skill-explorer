import { useEffect, useRef, useState } from "react";
import { Compass, ExternalLink, Search, Sparkles, Upload } from "lucide-react";
import { api } from "../api";
import { navigateTo } from "../App";
import type { ResumeDetail, SearchHit, SearchResponse, UploadClusterResult } from "../types";

export function SearchQaPage({ initialQuery }: { initialQuery?: string }) {
  const [subMode, setSubMode] = useState<"search" | "upload">("search");
  const [presets, setPresets] = useState<Array<{ short: string; query: string }>>([]);
  const [query, setQuery] = useState(initialQuery || "Gestione conflitti e leadership di team interfunzionali");
  const [compareLex, setCompareLex] = useState(false);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedHit, setSelectedHit] = useState<SearchHit | null>(null);
  const [resumeDetail, setResumeDetail] = useState<ResumeDetail | null>(null);
  const cvScrollRef = useRef<HTMLDivElement | null>(null);
  const activePassageRef = useRef<HTMLDivElement | null>(null);

  // Upload state
  const [uploadBusy, setUploadBusy] = useState(false);
  const [uploadErr, setUploadErr] = useState<string | null>(null);
  const [uploadRes, setUploadRes] = useState<UploadClusterResult | null>(null);

  const runSearch = async (q: string, compare: boolean) => {
    if (!q.trim()) return;
    setLoading(true);
    try {
      const res = await api.search({
        query: q,
        method: compare ? "compare" : "semantic",
        top_k: 8,
        include_qa: true,
      });
      setResult(res);
      const first = res.semantic_results[0] ?? res.lexical_results[0] ?? null;
      setSelectedHit(first);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void api.presets().then((p) => setPresets(p.queries));
    void runSearch(initialQuery || "Gestione conflitti e leadership di team interfunzionali", false);
  }, [initialQuery]);

  useEffect(() => {
    if (!selectedHit) {
      setResumeDetail(null);
      return;
    }
    void api.resumeDetail(selectedHit.resume_id, "best_small_sota").then(setResumeDetail).catch(() => setResumeDetail(null));
  }, [selectedHit]);

  useEffect(() => {
    if (resumeDetail && activePassageRef.current && cvScrollRef.current) {
      const box = cvScrollRef.current;
      const el = activePassageRef.current;
      box.scrollTop = Math.max(0, el.offsetTop - box.clientHeight / 3);
    }
  }, [resumeDetail, selectedHit]);

  const handleUpload = async (file: File) => {
    setUploadBusy(true);
    setUploadErr(null);
    setUploadRes(null);
    try {
      const res = await api.uploadCv(file);
      setUploadRes(res);
    } catch (err) {
      setUploadErr(err instanceof Error ? err.message : "Errore durante l'analisi del file");
    } finally {
      setUploadBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Cerca &amp; Carica CV</h1>
          <p className="mt-1 text-sm text-slate-600">
            Cerca competenze per <strong>significato</strong> nei 105 CV oppure carica un tuo PDF/TXT per scoprire a quale gruppo assomiglia.
          </p>
        </div>
        <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
          <button
            type="button"
            onClick={() => setSubMode("search")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              subMode === "search" ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Search className="h-3.5 w-3.5" /> Cerca nei 105 CV
          </button>
          <button
            type="button"
            onClick={() => setSubMode("upload")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              subMode === "upload" ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Upload className="h-3.5 w-3.5" /> Carica il tuo CV
          </button>
        </div>
      </div>

      {subMode === "upload" ? (
        <div className="rounded-2xl border border-slate-200 bg-white p-7 shadow-xs">
          <div className="mx-auto max-w-xl text-center">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600">
              <Upload className="h-6 w-6" />
            </div>
            <h2 className="mt-3 text-lg font-bold text-slate-900">Carica un CV in PDF o TXT</h2>
            <p className="mt-1 text-sm text-slate-600">
              L'analisi avviene in locale senza salvare il file su disco. Ti mostriamo il gruppo più affine e i CV simili nel corpus.
            </p>
            <label className="mt-5 inline-flex cursor-pointer items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700">
              <Upload className="h-4 w-4" />
              Scegli file PDF o TXT
              <input
                type="file"
                accept=".pdf,.txt"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleUpload(f);
                }}
              />
            </label>
            {uploadBusy && <p className="mt-3 text-xs font-medium text-indigo-700">Lettura del CV in corso...</p>}
            {uploadErr && <p className="mt-3 text-xs font-semibold text-rose-600">{uploadErr}</p>}
          </div>

          {uploadRes && (
            <div className="mt-7 grid gap-4 border-t border-slate-100 pt-6 md:grid-cols-3">
              <div className="rounded-xl bg-slate-50 p-4">
                <div className="text-[11px] font-bold uppercase text-slate-400">Gruppo più vicino</div>
                <div className="mt-1.5 flex items-center gap-2 text-sm font-bold text-slate-900">
                  <span className="h-3 w-3 rounded-full" style={{ backgroundColor: uploadRes.assigned_cluster.color }} />
                  {uploadRes.assigned_cluster.label}
                </div>
                <div className="mt-1 text-xs text-slate-600">{uploadRes.n_passages_extracted} frasi estratte dal file</div>
              </div>
              <div className="rounded-xl bg-slate-50 p-4">
                <div className="text-[11px] font-bold uppercase text-slate-400">CV tipico più affine</div>
                <div className="mt-1.5 text-sm font-bold text-slate-900">CV {uploadRes.nearest_cluster_medoid.resume_id}</div>
                <button
                  type="button"
                  onClick={() => navigateTo("mappa", { cv: uploadRes.nearest_cluster_medoid.resume_id })}
                  className="mt-2 inline-flex items-center gap-1 text-xs font-bold text-indigo-600 hover:underline"
                >
                  Apri nei 3 gruppi <ExternalLink className="h-3 w-3" />
                </button>
              </div>
              <div className="rounded-xl bg-slate-50 p-4">
                <div className="text-[11px] font-bold uppercase text-slate-400">CV più simili nel dataset</div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {uploadRes.similar_cvs.map((s) => (
                    <button
                      key={s.resume_id}
                      type="button"
                      onClick={() => navigateTo("mappa", { cv: s.resume_id })}
                      className="rounded-lg bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 ring-1 ring-slate-200 hover:ring-indigo-300"
                    >
                      CV {s.resume_id}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      ) : (
        <>
          {/* Clean Search Bar */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void runSearch(query, compareLex);
              }}
              className="flex flex-wrap gap-2.5"
            >
              <div className="relative min-w-[240px] flex-1">
                <Search className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Scrivi cosa stai cercando (es. gestione conflitti, analisi dati...)"
                  className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2.5 pl-10 pr-4 text-sm text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-100"
                />
              </div>
              <button
                type="submit"
                disabled={loading}
                className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
              >
                {loading ? "Cerco..." : "Cerca"}
              </button>
              <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-700">
                <input
                  type="checkbox"
                  checked={compareLex}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setCompareLex(next);
                    void runSearch(query, next);
                  }}
                  className="accent-indigo-600"
                />
                Confronta con parole esatte
              </label>
            </form>

            <div className="mt-3 flex flex-wrap gap-2">
              {presets.map((p) => (
                <button
                  key={p.short}
                  type="button"
                  onClick={() => {
                    setQuery(p.query);
                    void runSearch(p.query, compareLex);
                  }}
                  className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
                >
                  {p.short}
                </button>
              ))}
            </div>
          </div>

          {/* Clean Bulleted Summary of Top Citations */}
          {result && result.semantic_results.length > 0 && (
            <div className="rounded-2xl border border-indigo-100 bg-indigo-50/50 p-4">
              <div className="flex flex-wrap items-center gap-2 text-xs font-bold text-indigo-800">
                <Sparkles className="h-4 w-4 text-indigo-600" />
                Le 3 frasi più rilevanti trovate
                <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-semibold text-indigo-600 ring-1 ring-indigo-200">
                  Estratte dai CV reali · senza AI generativa
                </span>
              </div>
              <ul className="mt-2 space-y-1.5 text-xs text-slate-800">
                {result.semantic_results.slice(0, 3).map((r) => (
                  <li key={`sum_${r.passage_id}`}>
                    <button
                      type="button"
                      onClick={() => setSelectedHit(r)}
                      className="text-left hover:text-indigo-700"
                    >
                      <strong className="text-indigo-700">CV {r.resume_id} ({r.section}):</strong> “{r.text.slice(0, 175).trim()}”
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Clean 2-column Master-Detail by default (or side-by-side when comparing) */}
          {result && (
            <div className="grid gap-5 lg:grid-cols-12">
              <div className="space-y-3 lg:col-span-6">
                {compareLex && (
                  <div className="flex flex-wrap gap-2 text-xs">
                    <span className="rounded-full bg-indigo-50 px-2.5 py-1 font-semibold text-indigo-700">Solo significato: {result.only_semantic_count}</span>
                    <span className="rounded-full bg-slate-100 px-2.5 py-1 font-semibold text-slate-700">In comune: {result.overlap_count}</span>
                    <span className="rounded-full bg-amber-50 px-2.5 py-1 font-semibold text-amber-800">Solo parole esatte: {result.only_lexical_count}</span>
                  </div>
                )}

                <div className={`grid gap-3 ${compareLex ? "sm:grid-cols-2" : "grid-cols-1"}`}>
                  <ResultList
                    title="Ricerca per significato"
                    badge={result.used_sota_cache ? "Modello addestrato" : "Ricerca locale"}
                    hits={result.semantic_results}
                    selectedId={selectedHit?.passage_id}
                    onSelect={setSelectedHit}
                  />
                  {compareLex && (
                    <ResultList
                      title="Parole esatte"
                      badge="Classica"
                      hits={result.lexical_results}
                      selectedId={selectedHit?.passage_id}
                      onSelect={setSelectedHit}
                    />
                  )}
                </div>
              </div>

              {/* Right CV context panel with AUTO-SCROLL to highlighted sentence */}
              <div className="lg:col-span-6">
                <div ref={cvScrollRef} className="relative sticky top-20 max-h-[calc(100vh-120px)] overflow-y-auto rounded-2xl border border-slate-200 bg-white p-5 pb-8 shadow-xs">
                  {selectedHit && resumeDetail ? (
                    <div className="space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                        <div>
                          <div className="text-[11px] font-bold uppercase text-indigo-600">Contesto originale nel CV</div>
                          <h2 className="text-lg font-bold text-slate-900">CV {resumeDetail.resume_id}</h2>
                        </div>
                        <button
                          type="button"
                          onClick={() => navigateTo("mappa", { cv: resumeDetail.resume_id })}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                        >
                          <Compass className="h-3.5 w-3.5 text-indigo-600" /> Apri nei 3 gruppi
                        </button>
                      </div>
                      {resumeDetail.passages.map((p) => {
                        const isActive = p.passage_id === selectedHit.passage_id;
                        return (
                          <div
                            key={p.passage_id}
                            ref={isActive ? activePassageRef : null}
                            className={`rounded-xl p-3 text-xs leading-relaxed transition ${
                              isActive
                                ? "border-2 border-indigo-500 bg-indigo-50/70 font-medium text-slate-900 shadow-xs"
                                : "border border-slate-100 bg-slate-50/40 text-slate-600"
                            }`}
                          >
                            <span className="mr-1.5 inline-block rounded bg-white px-1.5 py-0.5 text-[10px] font-bold text-slate-500 ring-1 ring-slate-200">
                              {p.section}
                            </span>
                            {p.text}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="py-16 text-center text-sm text-slate-400">Clicca una frase a sinistra per aprire il CV qui.</div>
                  )}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function ResultList({
  title,
  badge,
  hits,
  selectedId,
  onSelect,
}: {
  title: string;
  badge: string;
  hits: SearchHit[];
  selectedId?: string;
  onSelect: (h: SearchHit) => void;
}) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-bold uppercase tracking-wide text-slate-600">{title}</h3>
        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-bold text-slate-600">{badge}</span>
      </div>
      {hits.map((h) => (
        <button
          key={`${h.method}_${h.passage_id}`}
          type="button"
          onClick={() => onSelect(h)}
          className={`w-full rounded-xl border p-3.5 text-left transition ${
            selectedId === h.passage_id ? "border-indigo-400 bg-indigo-50/50 ring-2 ring-indigo-100" : "border-slate-200 bg-white hover:border-slate-300"
          }`}
        >
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-bold text-slate-900">
              #{h.rank} · CV {h.resume_id} <span className="font-normal text-slate-400">· {h.section}</span>
            </span>
            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-semibold tabular-nums text-slate-700" title="Affinità rispetto alla ricerca (0–100%)">
              {h.score <= 1.01 ? `${Math.round(h.score * 100)}%` : h.score.toFixed(2)}
            </span>
          </div>
          <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-slate-600">{h.text}</p>
        </button>
      ))}
    </div>
  );
}
