import { useEffect, useMemo, useState } from "react";
import { Compass, RefreshCw } from "lucide-react";
import { api } from "../api";
import { navigateTo } from "../App";
import { cleanGraphNodeLabel, friendlyRelation, SKILL_COLORS, SKILL_LABELS_IT } from "../lib/labels";
import type { GraphEdge, GraphResponse } from "../types";

function cleanEvidenceTitle(raw: string): string {
  const stripped = raw.replace(/^Evidence\s*\([^)]+\):\s*/i, "").trim();
  if (!stripped || stripped.length > 75) return "Prova diretta rilevata nel testo";
  return cleanGraphNodeLabel(stripped);
}

function cleanQuote(raw: string): string {
  return raw.replace(/^\s*[-•*]\s+/, "").trim();
}

function sectionLabel(raw: string): string {
  if (!raw || raw.toUpperCase() === "GENERALE") return "Altro / contesto";
  return raw;
}

const LAYER_META = [
  { label: "CV", sub: "Candidato" },
  { label: "Frase", sub: "Testo originale" },
  { label: "Estratto", sub: "Prova rilevata" },
  { label: "Segnale", sub: "Indicatore" },
  { label: "Competenza", sub: "Costrutto" },
  { label: "Skill ESCO", sub: "Standard UE" },
];
const LAYER_COLORS = ["#0F172A", "#4F46E5", "#6366F1", "#D97706", "#10B981", "#E11D48"];
const ALL_SKILLS = [
  { id: "leadership", label: "Leadership" },
  { id: "teamwork", label: "Lavoro di squadra" },
  { id: "problem_solving", label: "Problem solving" },
];

export function EvidenceGraphPage({ initialCv }: { initialCv?: string }) {
  const [viewMode, setViewMode] = useState<"simple" | "full">("simple");
  const [selectedSkills, setSelectedSkills] = useState<string[]>(["leadership", "teamwork", "problem_solving"]);
  const [minScore, setMinScore] = useState<number>(0.25);
  const [maxResumes, setMaxResumes] = useState<number>(7);
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeEdge, setActiveEdge] = useState<GraphEdge | null>(null);

  const loadGraph = () => {
    setError(null);
    void api
      .graph({ skillIds: selectedSkills, minScore, maxResumes })
      .then((g) => {
        setGraph(g);
        const matchCv = initialCv ? g.edges.find((e) => e.resume_id === initialCv) : undefined;
        setActiveEdge(matchCv ?? g.edges[0] ?? null);
      })
      .catch((err: Error) => {
        setError(err.message || "Impossibile caricare il grafo delle evidenze.");
        setGraph(null);
      });
  };

  useEffect(() => {
    loadGraph();
  }, [selectedSkills, minScore, maxResumes, initialCv]);

  // Unique verified passage-to-skill cards for the clean 3-column default view
  const simpleEvidence = useMemo(() => {
    if (!graph) return [];
    const seen = new Set<string>();
    const items: GraphEdge[] = [];
    for (const e of graph.edges) {
      if (initialCv && e.resume_id !== initialCv) continue;
      const key = `${e.supporting_passage_id}_${e.skill_id}`;
      if (!seen.has(key) && e.supporting_text) {
        seen.add(key);
        items.push(e);
      }
    }
    return items.slice(0, 18);
  }, [graph, initialCv]);

  const layout = useMemo(() => {
    if (!graph) return { pos: new Map<string, { x: number; y: number }>(), width: 960, height: 510, padLeft: 86, padRight: 156 };
    const width = 960;
    const height = 510;
    const padLeft = 86;
    const padRight = 156;
    const padTop = 58;
    const padBot = 28;
    const byLayer = new Map<number, typeof graph.nodes>();
    for (const n of graph.nodes) {
      const list = byLayer.get(n.layer) ?? [];
      list.push(n);
      byLayer.set(n.layer, list);
    }
    const pos = new Map<string, { x: number; y: number }>();
    for (const [layer, nodes] of byLayer.entries()) {
      const x = padLeft + (layer / 5) * (width - padLeft - padRight);
      const count = nodes.length;
      nodes.forEach((n, i) => {
        const y = count === 1 ? (padTop + height - padBot) / 2 : padTop + (i / (count - 1)) * (height - padTop - padBot);
        pos.set(n.id, { x, y });
      });
    }
    return { pos, width, height, padLeft, padRight };
  }, [graph]);

  const toggleSkill = (id: string) => {
    setSelectedSkills((prev) => (prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id]));
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Percorso delle evidenze</h1>
          <p className="mt-1 text-sm text-slate-600">
            Verifica da quale <strong>frase reale del CV</strong> nasce ogni competenza rilevata.
            {initialCv && <span className="ml-2 rounded bg-indigo-50 px-2 py-0.5 text-xs font-bold text-indigo-700">Filtro attivo: CV {initialCv}</span>}
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
          <button
            type="button"
            onClick={() => setViewMode("simple")}
            className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              viewMode === "simple" ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Vista chiara (consigliata)
          </button>
          <button
            type="button"
            onClick={() => setViewMode("full")}
            className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              viewMode === "full" ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Grafo tecnico (6 livelli)
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap items-center gap-4 rounded-2xl border border-slate-200 bg-white px-5 py-3.5 shadow-xs">
        <div className="flex flex-wrap gap-1.5">
          {ALL_SKILLS.map((s) => {
            const on = selectedSkills.includes(s.id);
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => toggleSkill(s.id)}
                className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                  on ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {s.label}
              </button>
            );
          })}
        </div>
        <label className="flex items-center gap-2 text-xs font-medium text-slate-600">
          Forza minima: <strong className="tabular-nums text-slate-900">{Math.round(minScore * 100)}%</strong>
          <input type="range" min={0.1} max={0.95} step={0.05} value={minScore} onChange={(e) => setMinScore(Number(e.target.value))} className="accent-indigo-600" />
        </label>
        <label className="flex items-center gap-2 text-xs font-medium text-slate-600">
          Quanti CV mostrare: <strong className="tabular-nums text-slate-900">{maxResumes}</strong>
          <input type="range" min={3} max={15} step={1} value={maxResumes} onChange={(e) => setMaxResumes(Number(e.target.value))} className="accent-indigo-600" />
        </label>
        {initialCv && (
          <button
            type="button"
            onClick={() => navigateTo("evidenze")}
            className="ml-auto rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
          >
            Mostra tutti i CV
          </button>
        )}
      </div>

      {error && (
        <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          <span>{error}</span>
          <button type="button" onClick={loadGraph} className="inline-flex items-center gap-1 rounded-lg bg-white px-3 py-1 text-xs font-semibold text-rose-700 ring-1 ring-rose-200">
            <RefreshCw className="h-3 w-3" /> Riprova
          </button>
        </div>
      )}

      {/* Default View: Human-Readable 3-Column Cards */}
      {viewMode === "simple" ? (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {simpleEvidence.map((e) => {
            const color = SKILL_COLORS[e.skill_id] ?? "#4F46E5";
            return (
              <div key={`${e.supporting_passage_id}_${e.skill_id}`} className="flex flex-col rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-bold text-white" style={{ backgroundColor: color }}>
                    {SKILL_LABELS_IT[e.skill_id] ?? e.skill_id}
                  </span>
                  <span className="text-[11px] font-semibold tabular-nums text-slate-500">
                    CV {e.resume_id} · {Math.round(e.score * 100)}%
                  </span>
                </div>
                <div className="mt-2.5 text-xs font-semibold text-slate-500">
                  Segnale rilevato: <span className="text-slate-800">{cleanEvidenceTitle(e.source_label)}</span>
                </div>
                <blockquote className="mt-2 flex-1 rounded-xl border-l-4 bg-slate-50 p-3 text-xs leading-relaxed text-slate-800" style={{ borderColor: color }}>
                  “{cleanQuote(e.supporting_text)}”
                </blockquote>
                <div className="mt-3 flex items-center justify-between text-[11px]">
                  <span className="rounded bg-slate-100 px-2 py-0.5 font-semibold text-slate-500">{sectionLabel(e.section)}</span>
                  <button
                    type="button"
                    onClick={() => navigateTo("mappa", { cv: e.resume_id })}
                    className="inline-flex items-center gap-1 font-bold text-indigo-600 hover:underline"
                  >
                    <Compass className="h-3 w-3" /> Apri CV
                  </button>
                </div>
              </div>
            );
          })}
          {!error && graph && simpleEvidence.length === 0 && (
            <div className="col-span-full rounded-2xl border border-slate-200 bg-white py-12 text-center text-sm text-slate-500">
              Nessuna citazione supera la soglia selezionata. Prova ad abbassare la “Forza minima”.
            </div>
          )}
        </div>
      ) : (
        /* Optional Full Technical 6-Layer Provenance Graph with wide 14px hit-areas */
        <div className="grid gap-5 lg:grid-cols-12">
          <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white p-4 shadow-xs lg:col-span-8">
            {graph ? (
              <svg viewBox={`0 0 ${layout.width} ${layout.height}`} className="w-full min-w-[700px]">
                {LAYER_META.map((m, idx) => {
                  const x = layout.padLeft + (idx / 5) * (layout.width - layout.padLeft - layout.padRight);
                  return (
                    <g key={m.label}>
                      <text x={x} y={18} textAnchor="middle" className="fill-slate-800 text-[11px] font-bold">
                        {m.label}
                      </text>
                      <text x={x} y={32} textAnchor="middle" className="fill-slate-400 text-[9px] font-medium">
                        {m.sub}
                      </text>
                    </g>
                  );
                })}

                {graph.edges.map((e) => {
                  const s = layout.pos.get(e.source_id);
                  const t = layout.pos.get(e.target_id);
                  if (!s || !t) return null;
                  const isActive =
                    activeEdge !== null &&
                    (activeEdge.edge_id === e.edge_id ||
                      (e.supporting_passage_id === activeEdge.supporting_passage_id && e.skill_id === activeEdge.skill_id));
                  const mx = (s.x + t.x) / 2;
                  const d = `M ${s.x} ${s.y} C ${mx} ${s.y}, ${mx} ${t.y}, ${t.x} ${t.y}`;
                  return (
                    <g key={e.edge_id} className="cursor-pointer" onClick={() => setActiveEdge(e)}>
                      {/* Wide invisible trackpad-friendly hit area */}
                      <path d={d} fill="none" stroke="transparent" strokeWidth={14} />
                      <path
                        d={d}
                        fill="none"
                        stroke={isActive ? "#4F46E5" : "#CBD5E1"}
                        strokeWidth={isActive ? 3.2 : 1.5}
                        strokeOpacity={isActive ? 1 : 0.72}
                      />
                    </g>
                  );
                })}

                {graph.nodes.map((n) => {
                  const p = layout.pos.get(n.id);
                  if (!p) return null;
                  const col = n.layer === 4 && n.skill_id ? (SKILL_COLORS[n.skill_id] ?? "#10B981") : (LAYER_COLORS[n.layer] ?? "#4F46E5");
                  const isEndpoint = activeEdge && (activeEdge.source_id === n.id || activeEdge.target_id === n.id);
                  return (
                    <g
                      key={n.id}
                      className="cursor-pointer"
                      onClick={() => {
                        const hit = graph.edges.find((e) => e.source_id === n.id || e.target_id === n.id);
                        if (hit) setActiveEdge(hit);
                      }}
                    >
                      <title>{cleanGraphNodeLabel(n.label)}</title>
                      <circle cx={p.x} cy={p.y} r={isEndpoint ? 8.5 : 6} fill={col} stroke="#FFFFFF" strokeWidth={2} />
                      {(n.layer === 0 || n.layer === 5) && (
                        <text
                          x={n.layer === 0 ? p.x - 12 : p.x + 12}
                          y={p.y + 4}
                          textAnchor={n.layer === 0 ? "end" : "start"}
                          className="fill-slate-700 text-[11px] font-semibold"
                        >
                          {n.label}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            ) : !error ? (
              <div className="flex h-[440px] items-center justify-center text-sm text-slate-400">Caricamento grafo...</div>
            ) : null}
          </div>

          <div className="self-start rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-4">
            <div className="flex items-center justify-between text-xs font-bold uppercase tracking-wide text-slate-400">
              <span>Collegamento selezionato</span>
              <span className="font-medium normal-case text-slate-400">Clicca un arco</span>
            </div>
            {activeEdge ? (
              <div className="mt-3 space-y-3">
                <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                  <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-bold text-indigo-700">CV {activeEdge.resume_id}</span>
                  <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-semibold text-slate-700">{activeEdge.section}</span>
                  <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-bold text-emerald-700 tabular-nums">
                    {Math.round(activeEdge.score * 100)}%
                  </span>
                </div>
                <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-700">
                  <div className="font-semibold text-slate-900">{cleanGraphNodeLabel(activeEdge.source_label)}</div>
                  <div className="my-1 text-[11px] font-semibold text-indigo-600">↓ {friendlyRelation(activeEdge.relation)}</div>
                  <div className="font-semibold text-slate-900">{cleanGraphNodeLabel(activeEdge.target_label)}</div>
                </div>
                <blockquote className="rounded-xl border-l-4 border-indigo-500 bg-indigo-50/40 p-3 text-xs leading-relaxed text-slate-800">
                  “{activeEdge.supporting_text}”
                </blockquote>
                <button
                  type="button"
                  onClick={() => navigateTo("mappa", { cv: activeEdge.resume_id })}
                  className="inline-flex w-full items-center justify-center gap-1.5 rounded-xl border border-slate-200 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <Compass className="h-3.5 w-3.5 text-indigo-600" /> Apri CV {activeEdge.resume_id} nei 3 gruppi
                </button>
              </div>
            ) : (
              <p className="mt-4 text-xs text-slate-400">Clicca una linea del grafo per leggere la citazione.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
