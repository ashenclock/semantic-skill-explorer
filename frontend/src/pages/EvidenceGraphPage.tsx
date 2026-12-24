import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { GraphEdge, GraphResponse } from "../types";

const LAYER_LABELS = ["CV", "Passaggio", "Evidenza", "Indicatore", "Costrutto", "ESCO"];
const LAYER_COLORS = ["#0F172A", "#4F46E5", "#6366F1", "#D97706", "#10B981", "#E11D48"];
const ALL_SKILLS = [
  { id: "leadership", label: "Leadership" },
  { id: "teamwork", label: "Teamwork" },
  { id: "problem_solving", label: "Problem solving" },
];

export function EvidenceGraphPage() {
  const [selectedSkills, setSelectedSkills] = useState<string[]>(["leadership", "teamwork", "problem_solving"]);
  const [minScore, setMinScore] = useState<number>(0.25);
  const [maxResumes, setMaxResumes] = useState<number>(7);
  const [graph, setGraph] = useState<GraphResponse | null>(null);
  const [activeEdge, setActiveEdge] = useState<GraphEdge | null>(null);

  useEffect(() => {
    if (selectedSkills.length === 0) return;
    void api
      .graph({ skillIds: selectedSkills, minScore, maxResumes })
      .then((g) => {
        setGraph(g);
        setActiveEdge(g.edges[0] ?? null);
      })
      .catch(() => setGraph(null));
  }, [selectedSkills, minScore, maxResumes]);

  const layout = useMemo(() => {
    if (!graph) return { pos: new Map<string, { x: number; y: number }>(), width: 960, height: 500, padLeft: 86, padRight: 148 };
    const width = 960;
    const height = 500;
    const padLeft = 86;
    const padRight = 148;
    const padTop = 44;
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
    setSelectedSkills((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((x) => x !== id) : prev) : [...prev, id]
    );
  };

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-xs">
        <h1 className="text-xl font-bold text-slate-900">Grafo delle Evidenze (6 livelli)</h1>
        <p className="mt-1 text-sm text-slate-600">
          Ogni collegamento unisce il <strong>CV originale</strong> fino alla <strong>competenza ESCO</strong> usando le 90 predizioni precalcolate su Colab T4. Clicca una linea per verificare la citazione testuale esatta.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-4">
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
            Soglia score: <strong className="tabular-nums text-slate-900">{minScore.toFixed(2)}</strong>
            <input type="range" min={0.1} max={0.95} step={0.05} value={minScore} onChange={(e) => setMinScore(Number(e.target.value))} className="accent-indigo-600" />
          </label>
          <label className="flex items-center gap-2 text-xs font-medium text-slate-600">
            Max CV: <strong className="tabular-nums text-slate-900">{maxResumes}</strong>
            <input type="range" min={3} max={15} step={1} value={maxResumes} onChange={(e) => setMaxResumes(Number(e.target.value))} className="accent-indigo-600" />
          </label>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-12">
        <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white p-4 shadow-xs lg:col-span-8">
          {graph ? (
            <svg viewBox={`0 0 ${layout.width} ${layout.height}`} className="w-full min-w-[680px]">
              {LAYER_LABELS.map((lbl, idx) => {
                const x = layout.padLeft + (idx / 5) * (layout.width - layout.padLeft - layout.padRight);
                return (
                  <text key={lbl} x={x} y={20} textAnchor="middle" className="fill-slate-500 text-[11px] font-bold">
                    {lbl}
                  </text>
                );
              })}

              {graph.edges.map((e) => {
                const s = layout.pos.get(e.source_id);
                const t = layout.pos.get(e.target_id);
                if (!s || !t) return null;
                const isActive = activeEdge?.edge_id === e.edge_id;
                const mx = (s.x + t.x) / 2;
                return (
                  <path
                    key={e.edge_id}
                    d={`M ${s.x} ${s.y} C ${mx} ${s.y}, ${mx} ${t.y}, ${t.x} ${t.y}`}
                    fill="none"
                    stroke={isActive ? "#4F46E5" : "#CBD5E1"}
                    strokeWidth={isActive ? 3.2 : 1.4}
                    strokeOpacity={isActive ? 1 : 0.72}
                    className="cursor-pointer transition-all hover:stroke-indigo-400"
                    onClick={() => setActiveEdge(e)}
                  />
                );
              })}

              {graph.nodes.map((n) => {
                const p = layout.pos.get(n.id);
                if (!p) return null;
                const col = LAYER_COLORS[n.layer] ?? "#4F46E5";
                const isEndpoint = activeEdge && (activeEdge.source_id === n.id || activeEdge.target_id === n.id);
                return (
                  <g key={n.id}>
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={isEndpoint ? 8.5 : 6}
                      fill={col}
                      stroke="#FFFFFF"
                      strokeWidth={2}
                      className="cursor-pointer"
                      onClick={() => {
                        const hit = graph.edges.find((e) => e.source_id === n.id || e.target_id === n.id);
                        if (hit) setActiveEdge(hit);
                      }}
                    />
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
          ) : (
            <div className="flex h-[440px] items-center justify-center text-sm text-slate-400">Caricamento grafo...</div>
          )}
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-4">
          <div className="text-xs font-bold uppercase tracking-wide text-slate-400">Provenienza dell'arco selezionato</div>
          {activeEdge ? (
            <div className="mt-3 space-y-3">
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-bold text-indigo-700">CV {activeEdge.resume_id}</span>
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-semibold text-slate-700">{activeEdge.section}</span>
                <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-bold text-emerald-700 tabular-nums">
                  Score {activeEdge.score.toFixed(3)}
                </span>
              </div>
              <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-700">
                <div className="font-semibold text-slate-900">{activeEdge.source_label}</div>
                <div className="my-0.5 text-[11px] text-indigo-600">↓ {activeEdge.relation}</div>
                <div className="font-semibold text-slate-900">{activeEdge.target_label}</div>
              </div>
              <div>
                <div className="mb-1 text-xs font-bold text-slate-700">Passaggio testuale verificabile</div>
                <blockquote className="rounded-xl border-l-4 border-indigo-500 bg-indigo-50/40 p-3 text-xs leading-relaxed text-slate-800">
                  {activeEdge.supporting_text}
                </blockquote>
              </div>
              {activeEdge.matched_terms.length > 0 && (
                <div>
                  <div className="mb-1 text-[11px] font-bold text-slate-500">Termini rilevanti</div>
                  <div className="flex flex-wrap gap-1">
                    {activeEdge.matched_terms.map((t) => (
                      <span key={t} className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700">
                        {t}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <p className="mt-4 text-xs text-slate-400">Clicca una connessione sul grafo per vedere la citazione.</p>
          )}
        </div>
      </div>
    </div>
  );
}
