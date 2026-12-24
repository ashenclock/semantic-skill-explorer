import { useEffect, useState } from "react";
import { Search, Sparkles } from "lucide-react";
import { api } from "../api";
import type { ResumeDetail, SearchHit, SearchResponse } from "../types";

export function SearchQaPage() {
  const [presets, setPresets] = useState<Array<{ short: string; query: string }>>([]);
  const [query, setQuery] = useState("Gestione conflitti e leadership di team interfunzionali");
  const [method, setMethod] = useState<"semantic" | "lexical" | "compare">("compare");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedHit, setSelectedHit] = useState<SearchHit | null>(null);
  const [resumeDetail, setResumeDetail] = useState<ResumeDetail | null>(null);

  const runSearch = async (q: string, m: "semantic" | "lexical" | "compare") => {
    if (!q.trim()) return;
    setLoading(true);
    try {
      const res = await api.search({ query: q, method: m, top_k: 8, include_qa: true });
      setResult(res);
      const firstHit = res.semantic_results[0] ?? res.lexical_results[0] ?? null;
      setSelectedHit(firstHit);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void api.presets().then((p) => setPresets(p.queries));
    void runSearch("Gestione conflitti e leadership di team interfunzionali", "compare");
  }, []);

  useEffect(() => {
    if (!selectedHit) {
      setResumeDetail(null);
      return;
    }
    void api.resumeDetail(selectedHit.resume_id, "best_small_sota").then(setResumeDetail).catch(() => setResumeDetail(null));
  }, [selectedHit]);

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-xs">
        <h1 className="text-xl font-bold text-slate-900">Cerca nei CV &amp; Question Answering</h1>
        <p className="mt-1 text-sm text-slate-600">
          Confronta una ricerca per <strong>significato</strong> (cache Best Small SOTA 768D) con una per <strong>parole chiave</strong> (BM25) e clicca qualsiasi risultato per leggerlo dentro il CV originale.
        </p>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runSearch(query, method);
          }}
          className="mt-4 flex flex-wrap gap-2.5"
        >
          <div className="relative min-w-[260px] flex-1">
            <Search className="absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Scrivi cosa stai cercando nei CV (es. gestione conflitti, analisi dati...)"
              className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2.5 pl-10 pr-4 text-sm text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-100"
            />
          </div>
          <div className="inline-flex rounded-xl bg-slate-100 p-1">
            {(
              [
                ["semantic", "Semantica"],
                ["lexical", "Parole chiave"],
                ["compare", "Confronto 1:1"],
              ] as const
            ).map(([m, lbl]) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setMethod(m);
                  void runSearch(query, m);
                }}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  method === m ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          <button
            type="submit"
            disabled={loading}
            className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading ? "Ricerca..." : "Cerca"}
          </button>
        </form>

        <div className="mt-3 flex flex-wrap gap-2">
          {presets.map((p) => (
            <button
              key={p.short}
              type="button"
              onClick={() => {
                setQuery(p.query);
                void runSearch(p.query, method);
              }}
              className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
            >
              {p.short}
            </button>
          ))}
        </div>
      </div>

      {/* Grounded QA Card */}
      {result?.qa_answer && (
        <div className="rounded-2xl border border-indigo-200 bg-indigo-50/50 p-4">
          <div className="flex flex-wrap items-center gap-2 text-xs font-bold text-indigo-800">
            <Sparkles className="h-4 w-4 text-indigo-600" />
            Risposta sintetica basata sulle evidenze
            <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-semibold text-indigo-600 ring-1 ring-indigo-200">
              {result.qa_answer.source === "sqlite_llm_cache" ? "Cache LLM locale (SQLite)" : "Estrattiva verificata (zero GPU)"}
            </span>
          </div>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-800">{result.qa_answer.text}</p>
        </div>
      )}

      {/* Results + Detail Split */}
      {result && (
        <div className="grid gap-5 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-7">
            {method === "compare" && (
              <div className="flex flex-wrap gap-2 text-xs">
                <span className="rounded-full bg-indigo-50 px-3 py-1 font-semibold text-indigo-700">
                  Solo semantica: {result.only_semantic_count}
                </span>
                <span className="rounded-full bg-slate-100 px-3 py-1 font-semibold text-slate-700">
                  In comune: {result.overlap_count}
                </span>
                <span className="rounded-full bg-amber-50 px-3 py-1 font-semibold text-amber-800">
                  Solo parole chiave: {result.only_lexical_count}
                </span>
              </div>
            )}

            <div className={`grid gap-4 ${method === "compare" ? "md:grid-cols-2" : "grid-cols-1"}`}>
              {result.semantic_results.length > 0 && (
                <ResultColumn
                  title={result.semantic_label}
                  badgeColor={result.used_sota_cache ? "bg-emerald-50 text-emerald-700" : "bg-slate-100 text-slate-600"}
                  badge={result.used_sota_cache ? "Cache 768D" : "Fallback CPU"}
                  hits={result.semantic_results}
                  selectedId={selectedHit?.passage_id}
                  onSelect={setSelectedHit}
                />
              )}
              {result.lexical_results.length > 0 && (
                <ResultColumn
                  title="BM25 (Parole chiave esatte)"
                  badgeColor="bg-amber-50 text-amber-800"
                  badge="Lessicale"
                  hits={result.lexical_results}
                  selectedId={selectedHit?.passage_id}
                  onSelect={setSelectedHit}
                />
              )}
            </div>
          </div>

          <div className="max-h-[620px] overflow-y-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-5">
            {selectedHit && resumeDetail ? (
              <div className="space-y-3">
                <div className="border-b border-slate-100 pb-3">
                  <div className="text-xs font-semibold text-indigo-600">Anteprima contesto originale</div>
                  <h2 className="text-lg font-bold text-slate-900">CV {resumeDetail.resume_id}</h2>
                  <div className="mt-1 flex gap-1.5 text-[11px]">
                    <span className="rounded bg-slate-100 px-2 py-0.5 font-semibold uppercase text-slate-600">{resumeDetail.split}</span>
                    <span className="rounded bg-indigo-50 px-2 py-0.5 font-semibold text-indigo-700">
                      Sezione evidenziata: {selectedHit.section}
                    </span>
                  </div>
                </div>
                {resumeDetail.passages.map((p) => {
                  const isActive = p.passage_id === selectedHit.passage_id;
                  return (
                    <div
                      key={p.passage_id}
                      className={`rounded-xl p-3 text-xs leading-relaxed transition ${
                        isActive
                          ? "border-2 border-indigo-400 bg-indigo-50/70 font-medium text-slate-900"
                          : "border border-slate-100 bg-slate-50/50 text-slate-600"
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
              <div className="py-12 text-center text-sm text-slate-400">Clicca un passaggio a sinistra per leggere il CV intero.</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function ResultColumn({
  title,
  badge,
  badgeColor,
  hits,
  selectedId,
  onSelect,
}: {
  title: string;
  badge: string;
  badgeColor: string;
  hits: SearchHit[];
  selectedId?: string;
  onSelect: (h: SearchHit) => void;
}) {
  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-bold uppercase tracking-wide text-slate-700">{title}</h3>
        <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${badgeColor}`}>{badge}</span>
      </div>
      {hits.map((h) => (
        <button
          key={`${h.method}_${h.passage_id}`}
          type="button"
          onClick={() => onSelect(h)}
          className={`w-full rounded-xl border p-3.5 text-left transition ${
            selectedId === h.passage_id
              ? "border-indigo-400 bg-indigo-50/50 ring-2 ring-indigo-100"
              : "border-slate-200 bg-white hover:border-slate-300"
          }`}
        >
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-bold text-slate-800">
              #{h.rank} · CV {h.resume_id} <span className="font-normal text-slate-400">({h.section})</span>
            </span>
            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-semibold tabular-nums text-slate-700">
              {h.score.toFixed(3)}
            </span>
          </div>
          <p className="mt-1.5 line-clamp-3 text-xs leading-relaxed text-slate-600">{h.text}</p>
        </button>
      ))}
    </div>
  );
}
