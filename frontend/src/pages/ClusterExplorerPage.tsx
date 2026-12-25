import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Diamond, ExternalLink, FileText, List, Map as MapIcon, Search, SlidersHorizontal, Star, X } from "lucide-react";
import { api } from "../api";
import { navigateTo } from "../App";
import { PlotlyChart } from "../components/PlotlyChart";
import { SkillBar } from "../components/SkillBar";
import { qualitativeScore, SKILL_COLORS, SKILL_LABELS_IT } from "../lib/labels";
import type { ClusterPoint, ClusterResponse, ResumeDetail } from "../types";

// Distinct cluster palette (never collides with competency colors indigo/emerald/amber)
const CLUSTER_PALETTE = ["#0F766E", "#64748B", "#7C3AED"];
function clusterCol(clusterId: number): string {
  return CLUSTER_PALETTE[clusterId % CLUSTER_PALETTE.length];
}

export function ClusterExplorerPage({ initialCv }: { initialCv?: string }) {
  const [mode, setMode] = useState<"resumes" | "evidence_passages">("resumes");
  const [model, setModel] = useState<string>("best_small_sota");
  const [projChoice, setProjChoice] = useState<"pca2" | "umap2" | "pca3">("pca2");
  const [leftView, setLeftView] = useState<"list" | "map">("map");
  const [activeClusterFilter, setActiveClusterFilter] = useState<number | "all">("all");
  const [listQuery, setListQuery] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showModalCv, setShowModalCv] = useState(false);

  const [data, setData] = useState<ClusterResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(initialCv ?? null);
  const [resumeDetail, setResumeDetail] = useState<ResumeDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const detailRef = useRef<HTMLDivElement | null>(null);

  const projMethod: "pca" | "umap" = projChoice === "umap2" ? "umap" : "pca";
  const projDims: 2 | 3 = projChoice === "pca3" ? 3 : 2;

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .clusters({ model, mode, k: 3, projection: projMethod, dims: projDims })
      .then((res) => {
        if (!active) return;
        setData(res);
        if (initialCv && mode === "resumes" && res.points.some((p) => p.resume_id === initialCv)) {
          setSelectedId(initialCv);
        } else {
          setSelectedId((prev) => (prev && res.points.some((p) => p.id === prev) ? prev : res.global_medoid.id));
        }
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [model, mode, projMethod, projDims, initialCv]);

  const selectedPoint: ClusterPoint | null = useMemo(() => {
    if (!data || !selectedId) return null;
    return data.points.find((p) => p.id === selectedId) ?? null;
  }, [data, selectedId]);

  useEffect(() => {
    if (!selectedPoint || mode !== "resumes") {
      setResumeDetail(null);
      return;
    }
    let active = true;
    setDetailLoading(true);
    api
      .resumeDetail(selectedPoint.resume_id, model)
      .then((det) => {
        if (active) setResumeDetail(det);
      })
      .catch(() => {
        if (active) setResumeDetail(null);
      })
      .finally(() => {
        if (active) setDetailLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedPoint, mode, model]);

  const filteredListPoints = useMemo(() => {
    if (!data) return [];
    const q = listQuery.trim().toLowerCase();
    return data.points
      .filter((p) => activeClusterFilter === "all" || p.cluster_id === activeClusterFilter)
      .filter((p) => !q || p.id.toLowerCase().includes(q) || p.preview_text.toLowerCase().includes(q))
      .sort((a, b) => Number(b.is_global_medoid) - Number(a.is_global_medoid) || Number(b.is_cluster_medoid) - Number(a.is_cluster_medoid) || b.cosine_to_cluster_centroid - a.cosine_to_cluster_centroid);
  }, [data, activeClusterFilter, listQuery]);

  const plotConfig = useMemo(() => {
    if (!data) return { traces: [] as unknown[], layout: {} as Record<string, unknown> };
    const is3d = data.n_components === 3;
    const traces: unknown[] = [];

    for (const c of data.clusters) {
      const pts = data.points.filter(
        (p) =>
          p.cluster_id === c.cluster_id &&
          !p.is_cluster_medoid &&
          !p.is_global_medoid &&
          (activeClusterFilter === "all" || activeClusterFilter === c.cluster_id)
      );
      if (pts.length > 0) {
        const base: Record<string, unknown> = {
          name: `Gruppo ${c.cluster_id + 1} (${c.size})`,
          mode: "markers",
          type: is3d ? "scatter3d" : "scatter",
          x: pts.map((p) => p.coords[0]),
          y: pts.map((p) => p.coords[1]),
          customdata: pts.map((p) => p.id),
          text: pts.map(
            (p) => `<b>${mode === "resumes" ? `CV ${p.resume_id}` : `Frase CV ${p.resume_id}`}</b><br>Gruppo ${c.cluster_id + 1} · ${SKILL_LABELS_IT[p.dominant_skill] ?? p.dominant_skill}`
          ),
          hovertemplate: "%{text}<extra></extra>",
          marker: {
            size: is3d ? 6 : pts.map((p) => (p.id === selectedId ? 14 : 9)),
            color: clusterCol(c.cluster_id),
            opacity: 0.78,
            line: { width: 1.2, color: "#FFFFFF" },
          },
        };
        if (is3d) base.z = pts.map((p) => p.coords[2] ?? 0);
        traces.push(base);
      }

      const medPt = data.points.find((p) => p.id === c.medoid.id);
      if (medPt && (activeClusterFilter === "all" || activeClusterFilter === c.cluster_id)) {
        const isAlsoGlobal = medPt.is_global_medoid;
        const mTrace: Record<string, unknown> = {
          name: `Tipico Gruppo ${c.cluster_id + 1}`,
          mode: "markers",
          type: is3d ? "scatter3d" : "scatter",
          x: [medPt.coords[0]],
          y: [medPt.coords[1]],
          customdata: [medPt.id],
          hovertemplate: `<b>Profilo tipico Gruppo ${c.cluster_id + 1}${isAlsoGlobal ? " & Globale" : ""}</b><br>CV ${medPt.resume_id}<extra></extra>`,
          marker: {
            size: is3d ? 11 : isAlsoGlobal ? 16 : 16,
            symbol: is3d ? "diamond" : "star",
            color: clusterCol(c.cluster_id),
            line: { width: 2, color: "#0F172A" },
          },
        };
        if (is3d) mTrace.z = [medPt.coords[2] ?? 0];
        traces.push(mTrace);
      }
    }

    const gPt = data.points.find((p) => p.is_global_medoid);
    if (gPt) {
      const gTrace: Record<string, unknown> = {
        name: `Tipico globale (${gPt.resume_id})`,
        mode: "markers",
        type: is3d ? "scatter3d" : "scatter",
        x: [gPt.coords[0]],
        y: [gPt.coords[1]],
        customdata: [gPt.id],
        hovertemplate: `<b>Profilo tipico di tutto il corpus</b><br>CV ${gPt.resume_id}<extra></extra>`,
        marker: {
          size: is3d ? 13 : 24,
          symbol: "diamond-open",
          color: "#0F172A",
          line: { width: 2.6, color: "#0F172A" },
        },
      };
      if (is3d) gTrace.z = [gPt.coords[2] ?? 0];
      traces.push(gTrace);
    }

    const layout: Record<string, unknown> = is3d
      ? {
          margin: { l: 0, r: 0, t: 10, b: 0 },
          showlegend: false,
          scene: {
            xaxis: { title: "Asse 1", gridcolor: "#E2E8F0" },
            yaxis: { title: "Asse 2", gridcolor: "#E2E8F0" },
            zaxis: { title: "Asse 3", gridcolor: "#E2E8F0" },
          },
        }
      : {
          xaxis: { title: "Somiglianza principale", gridcolor: "#F1F5F9", zerolinecolor: "#E2E8F0", showticklabels: false },
          yaxis: { title: "Seconda dimensione", gridcolor: "#F1F5F9", zerolinecolor: "#E2E8F0", showticklabels: false },
          showlegend: false,
          margin: { l: 30, r: 16, t: 12, b: 36 },
          hovermode: "closest",
        };
    return { traces, layout };
  }, [data, selectedId, activeClusterFilter, mode]);

  const selectAndFocus = (id: string) => {
    setSelectedId(id);
    if (window.innerWidth < 1024 && detailRef.current) {
      detailRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  };

  const globalAlsoClusterId = data?.clusters.find((c) => c.medoid.id === data.global_medoid.id)?.cluster_id;

  return (
    <div className="space-y-6">
      {/* Clean Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">I 3 gruppi di profili (e il CV tipico)</h1>
          <p className="mt-1 text-sm text-slate-600">
            Clicca un gruppo per filtrarlo oppure apri subito il suo <strong>profilo più rappresentativo</strong> (il CV reale più vicino al centro del gruppo).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-2xs">
            <button
              type="button"
              onClick={() => {
                setMode("resumes");
                setActiveClusterFilter("all");
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "resumes" ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              105 CV
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("evidence_passages");
                setActiveClusterFilter("all");
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "evidence_passages" ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Singole frasi
            </button>
          </div>
          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Dettagli tecnici
            {showAdvanced ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
          </button>
        </div>
      </div>

      {/* Collapsed Tier-3 Technical Controls & Pretrained vs Fine-Tuned Table */}
      {showAdvanced && data && (
        <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-bold text-slate-500">Modello:</span>
              <div className="inline-flex rounded-xl bg-slate-100 p-1">
                <button
                  type="button"
                  onClick={() => setModel("best_small_sota")}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold ${model === "best_small_sota" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
                >
                  Addestrato (migliore, 110M)
                </button>
                <button
                  type="button"
                  onClick={() => setModel("italian_biencoder")}
                  className={`rounded-lg px-3 py-1 text-xs font-semibold ${model === "italian_biencoder" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
                >
                  Base (senza training)
                </button>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-bold text-slate-500">Proiezione:</span>
              <div className="inline-flex rounded-xl bg-slate-100 p-1">
                {(
                  [
                    ["pca2", "2D semplice"],
                    ["umap2", "2D locale (UMAP)"],
                    ["pca3", "3D (PCA)"],
                  ] as const
                ).map(([v, lbl]) => (
                  <button
                    key={v}
                    type="button"
                    onClick={() => setProjChoice(v)}
                    className={`rounded-lg px-2.5 py-1 text-xs font-semibold ${projChoice === v ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"}`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {data.pretrained_vs_sota_comparison.length > 0 && (
            <div className="overflow-x-auto border-t border-slate-100 pt-3">
              <div className="mb-2 text-xs font-bold text-slate-700">
                Prima vs dopo l'addestramento (test cieco 25 CV, n=152 frasi mono-competenza)
              </div>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-1.5 pr-3">Modello</th>
                    <th className="py-1.5 pr-3">Silhouette vista</th>
                    <th className="py-1.5 pr-3">Accordo reali (ARI)</th>
                    <th className="py-1.5 pr-3">Somiglianza (NMI)</th>
                    <th className="py-1.5">Silhouette cieco</th>
                  </tr>
                </thead>
                <tbody>
                  {data.pretrained_vs_sota_comparison.map((row) => {
                    const isBest = row.model_name === "best_small_sota";
                    return (
                      <tr key={row.model_name} className={`border-b border-slate-100 last:border-0 ${isBest ? "bg-indigo-50/40" : ""}`}>
                        <td className="py-2 pr-3 font-semibold text-slate-900">
                          {isBest ? "Modello addestrato (110M)" : "Modello base italiano (110M)"}
                        </td>
                        <td className="py-2 pr-3 tabular-nums">{row.silhouette_cosine?.toFixed(3) ?? "—"}</td>
                        <td className={`py-2 pr-3 tabular-nums font-bold ${isBest ? "text-emerald-700" : "text-slate-600"}`}>
                          {row.blind_panel_ari?.toFixed(3) ?? "—"}
                        </td>
                        <td className={`py-2 pr-3 tabular-nums font-bold ${isBest ? "text-emerald-700" : "text-slate-600"}`}>
                          {row.blind_panel_nmi?.toFixed(3) ?? "—"}
                        </td>
                        <td className="py-2 tabular-nums">{row.blind_panel_silhouette_cosine?.toFixed(3) ?? "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</div>}

      {/* Minimal, Scannable 4 Cards (3 Clusters + Global Typical Profile — no 12 mini-bars!) */}
      {data && (
        <div className="grid gap-3.5 md:grid-cols-2 xl:grid-cols-4">
          {data.clusters.map((c) => {
            const topSkillId = Object.entries(c.avg_skill_scores).sort((a, b) => b[1] - a[1])[0]?.[0] ?? "leadership";
            const isFiltered = activeClusterFilter === c.cluster_id;
            return (
              <div
                key={c.cluster_id}
                onClick={() => {
                  setActiveClusterFilter(isFiltered ? "all" : c.cluster_id);
                  selectAndFocus(c.medoid.id);
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === "Enter" && selectAndFocus(c.medoid.id)}
                className={`cursor-pointer rounded-2xl border bg-white p-4 transition ${
                  isFiltered ? "border-indigo-500 ring-2 ring-indigo-100" : "border-slate-200 hover:border-slate-300 hover:shadow-xs"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-700">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: clusterCol(c.cluster_id) }} />
                    Gruppo {c.cluster_id + 1}
                  </span>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-slate-600">
                    {c.size} {mode === "resumes" ? "CV" : "frasi"}
                  </span>
                </div>
                <div className="mt-1.5 text-sm font-bold text-slate-900">{c.label}</div>
                <div className="mt-2.5 flex items-center justify-between text-xs">
                  <span className="rounded-full bg-slate-50 px-2 py-0.5 font-medium text-slate-600 ring-1 ring-slate-200">
                    Prevale: <strong>{SKILL_LABELS_IT[topSkillId] ?? topSkillId}</strong>
                  </span>
                  <span className="inline-flex items-center gap-1 font-semibold text-indigo-600">
                    <Star className="h-3 w-3" style={{ color: clusterCol(c.cluster_id) }} />
                    {c.medoid.resume_id}
                  </span>
                </div>
              </div>
            );
          })}

          {/* Global Typical Profile Card */}
          <button
            type="button"
            onClick={() => {
              setActiveClusterFilter("all");
              selectAndFocus(data.global_medoid.id);
            }}
            className="flex flex-col justify-between rounded-2xl bg-slate-900 p-4 text-left text-white shadow-xs transition hover:bg-slate-800"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-bold text-indigo-300">
                <Diamond className="h-3.5 w-3.5" />
                Profilo tipico globale
              </span>
              <span className="rounded-full bg-white/15 px-2 py-0.5 text-[11px] font-bold">
                CV {data.global_medoid.resume_id}
              </span>
            </div>
            <p className="mt-2 text-xs leading-relaxed text-slate-300">
              Il {mode === "resumes" ? "CV" : "passaggio"} reale più “medio” di tutto il corpus.
              {globalAlsoClusterId !== undefined && (
                <span className="mt-1 block text-indigo-200">Coincide col tipico del Gruppo {globalAlsoClusterId + 1}.</span>
              )}
            </p>
          </button>
        </div>
      )}

      {/* Main 2-Column Workspace: Left (List or Map) | Right (Clean Detail Card) */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="self-start rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-xl bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => setLeftView("map")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                  leftView === "map" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
                }`}
              >
                <MapIcon className="h-3.5 w-3.5" /> Mappa visiva
              </button>
              <button
                type="button"
                onClick={() => setLeftView("list")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                  leftView === "list" ? "bg-white text-slate-900 shadow-xs" : "text-slate-600"
                }`}
              >
                <List className="h-3.5 w-3.5" /> Elenco ({filteredListPoints.length})
              </button>
            </div>
            {activeClusterFilter !== "all" && (
              <button
                type="button"
                onClick={() => setActiveClusterFilter("all")}
                className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-700"
              >
                Solo Gruppo {activeClusterFilter + 1} <X className="h-3 w-3" />
              </button>
            )}
            {loading && <span className="text-xs font-medium text-indigo-600">Aggiornamento...</span>}
          </div>

          {leftView === "map" ? (
            data ? (
              <div className="space-y-3">
                <p className="text-[11px] text-slate-500">Più due punti sono vicini, più i CV usano frasi simili. Clicca un punto per leggerlo a destra.</p>
                <PlotlyChart
                  data={plotConfig.traces}
                  layout={plotConfig.layout}
                  height={420}
                  onPointClick={(cid) => {
                    if (typeof cid === "string") selectAndFocus(cid);
                  }}
                />
                {/* Crisp aligned 3x2 legend (zero duplicate Unicode + SVG markers) */}
                <div className="grid grid-cols-3 gap-x-4 gap-y-2 border-t border-slate-100 pt-3 text-[11px] text-slate-700">
                  {data.clusters.map((c) => (
                    <div key={`lg_dot_${c.cluster_id}`} className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: clusterCol(c.cluster_id) }} />
                      <span>Gruppo {c.cluster_id + 1} ({c.size})</span>
                    </div>
                  ))}
                  {data.clusters.map((c) => (
                    <div key={`lg_star_${c.cluster_id}`} className="flex items-center gap-1.5">
                      <Star className="h-3.5 w-3.5 shrink-0" style={{ color: clusterCol(c.cluster_id), fill: clusterCol(c.cluster_id) }} />
                      <span>Tipico Gruppo {c.cluster_id + 1}</span>
                    </div>
                  ))}
                  <div className="col-span-3 flex items-center justify-center gap-1.5 pt-0.5 font-semibold text-slate-800">
                    <Diamond className="h-3.5 w-3.5 shrink-0 stroke-[2.2] text-slate-900" />
                    <span>Contorno rombo = profilo tipico globale (CV {data.global_medoid.resume_id})</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex h-[440px] items-center justify-center text-sm text-slate-400">Caricamento...</div>
            )
          ) : (
            <div className="space-y-3">
              <div className="relative">
                <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
                <input
                  value={listQuery}
                  onChange={(e) => setListQuery(e.target.value)}
                  placeholder="Filtra per numero CV o parola chiave..."
                  className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2 pl-9 pr-3 text-xs text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none"
                />
              </div>
              <div className="max-h-[400px] space-y-2 overflow-y-auto pr-1">
                {filteredListPoints.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => selectAndFocus(p.id)}
                    className={`w-full rounded-xl border p-3 text-left transition ${
                      selectedId === p.id ? "border-indigo-400 bg-indigo-50/50" : "border-slate-200 hover:border-slate-300"
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="inline-flex items-center gap-1.5 font-bold text-slate-900">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: clusterCol(p.cluster_id) }} />
                        {mode === "resumes" ? `CV ${p.resume_id}` : `Frase CV ${p.resume_id}`}
                        {p.is_global_medoid && <span className="rounded bg-slate-900 px-1.5 py-0.5 text-[10px] text-white">Tipico globale</span>}
                        {p.is_cluster_medoid && !p.is_global_medoid && <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800">Tipico gruppo</span>}
                      </span>
                      <span className="text-[11px] font-medium text-slate-500">{SKILL_LABELS_IT[p.dominant_skill] ?? p.dominant_skill}</span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-xs text-slate-600">{p.preview_text}</p>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Calm, unclipped Right Detail Panel */}
        <div ref={detailRef} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-5">
          {!selectedPoint ? (
            <div className="flex h-full min-h-[300px] flex-col items-center justify-center text-center text-slate-400">
              <FileText className="mb-2 h-8 w-8 stroke-1" />
              <p className="text-sm font-medium">Seleziona un CV o un punto per aprirlo qui.</p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3">
                <div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded-full px-2.5 py-0.5 text-[11px] font-bold text-white" style={{ backgroundColor: clusterCol(selectedPoint.cluster_id) }}>
                      Gruppo {selectedPoint.cluster_id + 1}
                    </span>
                    {selectedPoint.is_global_medoid && (
                      <span className="rounded-full bg-slate-900 px-2.5 py-0.5 text-[11px] font-semibold text-white">
                        Profilo tipico globale
                      </span>
                    )}
                    {selectedPoint.is_cluster_medoid && !selectedPoint.is_global_medoid && (
                      <span className="rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800 ring-1 ring-amber-200">
                        Profilo tipico gruppo
                      </span>
                    )}
                  </div>
                  <h2 className="mt-2 text-lg font-bold text-slate-900">
                    {mode === "resumes" ? `CV ${selectedPoint.resume_id}` : `Frase dal CV ${selectedPoint.resume_id}`}
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => navigateTo("evidenze", { cv: selectedPoint.resume_id })}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Citazioni <ExternalLink className="h-3 w-3" />
                </button>
              </div>

              {/* Soft-skill profile with clear qualitative badges + micro-label */}
              <div className="space-y-2.5 rounded-xl bg-slate-50 p-3.5">
                <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wide text-slate-500">
                  <span>{mode === "resumes" ? "Punteggio medio del CV" : "Punteggio di questa frase"}</span>
                  <span className="font-normal normal-case text-slate-400">Alta ≥ 70% · Media ≥ 45%</span>
                </div>
                {data?.skills.map((sk) => {
                  const sc = selectedPoint.skill_scores[sk.skill_id] ?? 0;
                  const q = qualitativeScore(sc);
                  return (
                    <div key={sk.skill_id} className="space-y-1">
                      <SkillBar label={SKILL_LABELS_IT[sk.skill_id] ?? sk.label} value={sc} color={SKILL_COLORS[sk.skill_id] ?? "#4F46E5"} />
                      <div className="flex justify-end">
                        <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${q.badgeClass}`}>{q.label}</span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {mode === "evidence_passages" ? (
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm leading-relaxed text-slate-800">
                  <div className="mb-1 text-[11px] font-bold uppercase text-slate-500">{selectedPoint.section}</div>
                  {selectedPoint.text ?? selectedPoint.preview_text}
                </div>
              ) : detailLoading ? (
                <div className="py-6 text-center text-xs text-slate-400">Caricamento CV...</div>
              ) : resumeDetail ? (
                <div className="space-y-3">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
                    Frase più forte per ogni competenza
                  </div>
                  {resumeDetail.skill_summary.map((s) => (
                    <div key={s.skill_id} className="rounded-xl border border-slate-200 p-3">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-bold text-slate-800">{SKILL_LABELS_IT[s.skill_id] ?? s.label}</span>
                        <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-700">
                          {s.top_section} · estratto {(s.top_score * 100).toFixed(0)}%
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{s.top_text}</p>
                    </div>
                  ))}
                  <button
                    type="button"
                    onClick={() => setShowModalCv(true)}
                    className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2.5 text-xs font-bold text-slate-800 transition hover:bg-indigo-50 hover:text-indigo-700"
                  >
                    Leggi tutto il CV ({resumeDetail.n_passages} sezioni/frasi)
                  </button>
                </div>
              ) : null}
            </div>
          )}
        </div>
      </div>

      {/* Full CV Modal */}
      {showModalCv && resumeDetail && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4" onClick={() => setShowModalCv(false)}>
          <div
            className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-2xl bg-white shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
              <h3 className="text-base font-bold text-slate-900">Testo completo · CV {resumeDetail.resume_id}</h3>
              <button type="button" onClick={() => setShowModalCv(false)} className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-3 overflow-y-auto px-5 py-4">
              {resumeDetail.passages.map((p) => (
                <div key={p.passage_id} className="text-sm leading-relaxed text-slate-800">
                  <span className="mr-2 inline-block rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-bold text-slate-500">
                    {p.section}
                  </span>
                  {p.text}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
