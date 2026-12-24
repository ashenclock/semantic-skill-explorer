import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronUp, Diamond, FileText, Info, Sparkles, Star, Upload, X } from "lucide-react";
import { api } from "../api";
import { PlotlyChart } from "../components/PlotlyChart";
import { SkillBar } from "../components/SkillBar";
import type { ClusterPoint, ClusterResponse, ResumeDetail, UploadClusterResult } from "../types";

const SKILL_COLORS: Record<string, string> = {
  leadership: "#4F46E5",
  teamwork: "#10B981",
  problem_solving: "#D97706",
};

const SKILL_LABELS: Record<string, string> = {
  leadership: "Leadership",
  teamwork: "Teamwork",
  problem_solving: "Problem solving",
};

export function ClusterExplorerPage() {
  const [mode, setMode] = useState<"resumes" | "evidence_passages">("resumes");
  const [model, setModel] = useState<string>("best_small_sota");
  const [projChoice, setProjChoice] = useState<"pca2" | "umap2" | "pca3">("pca2");
  const [data, setData] = useState<ClusterResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [resumeDetail, setResumeDetail] = useState<ResumeDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);

  const [showCompare, setShowCompare] = useState<boolean>(true);
  const [showUpload, setShowUpload] = useState<boolean>(false);
  const [uploadBusy, setUploadBusy] = useState<boolean>(false);
  const [uploadErr, setUploadErr] = useState<string | null>(null);
  const [uploadRes, setUploadRes] = useState<UploadClusterResult | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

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
        setSelectedId(res.global_medoid.id);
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
  }, [model, mode, projMethod, projDims]);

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

  const plotConfig = useMemo(() => {
    if (!data) return { traces: [] as unknown[], layout: {} as Record<string, unknown> };
    const is3d = data.n_components === 3;
    const traces: unknown[] = [];

    for (const c of data.clusters) {
      const pts = data.points.filter((p) => p.cluster_id === c.cluster_id && !p.is_cluster_medoid && !p.is_global_medoid);
      if (pts.length > 0) {
        const base: Record<string, unknown> = {
          name: `C${c.cluster_id + 1}: ${c.label.split(" · ")[0]} (${c.size})`,
          mode: "markers",
          type: is3d ? "scatter3d" : "scatter",
          x: pts.map((p) => p.coords[0]),
          y: pts.map((p) => p.coords[1]),
          customdata: pts.map((p) => p.id),
          text: pts.map(
            (p) =>
              `<b>${p.id}</b><br>Cluster ${c.cluster_id + 1} · ${SKILL_LABELS[p.dominant_skill] ?? p.dominant_skill}<br>Sim. centroide: ${p.cosine_to_cluster_centroid.toFixed(3)}`
          ),
          hovertemplate: "%{text}<extra></extra>",
          marker: {
            size: is3d ? 6 : pts.map((p) => (p.id === selectedId ? 13 : 9)),
            color: c.color,
            opacity: 0.78,
            line: { width: 1.2, color: "#FFFFFF" },
          },
        };
        if (is3d) base.z = pts.map((p) => p.coords[2] ?? 0);
        traces.push(base);
      }

      // Highlight cluster medoid with star / bold ring
      const medPt = data.points.find((p) => p.id === c.medoid.id);
      if (medPt) {
        const mTrace: Record<string, unknown> = {
          name: `★ Medioide C${c.cluster_id + 1} (${medPt.resume_id})`,
          mode: "markers+text",
          type: is3d ? "scatter3d" : "scatter",
          x: [medPt.coords[0]],
          y: [medPt.coords[1]],
          customdata: [medPt.id],
          text: [`★ C${c.cluster_id + 1}`],
          textposition: "top center",
          textfont: { size: 11, color: "#0F172A" },
          hovertemplate: `<b>★ Medioide Cluster ${c.cluster_id + 1}</b><br>${medPt.id}<br>Sim. al centroide: ${medPt.cosine_to_cluster_centroid.toFixed(3)}<extra></extra>`,
          marker: {
            size: is3d ? 10 : 18,
            symbol: is3d ? "diamond" : "star",
            color: c.color,
            line: { width: 2, color: "#0F172A" },
          },
        };
        if (is3d) mTrace.z = [medPt.coords[2] ?? 0];
        traces.push(mTrace);
      }
    }

    // Highlight Global Medoid
    const gPt = data.points.find((p) => p.is_global_medoid);
    if (gPt) {
      const gTrace: Record<string, unknown> = {
        name: `◆ Medioide Globale (${gPt.resume_id})`,
        mode: "markers+text",
        type: is3d ? "scatter3d" : "scatter",
        x: [gPt.coords[0]],
        y: [gPt.coords[1]],
        customdata: [gPt.id],
        text: ["◆ MEDIOIDE"],
        textposition: "bottom center",
        textfont: { size: 10, color: "#0F172A" },
        hovertemplate: `<b>◆ Medioide Globale</b><br>${gPt.id}<br>Sim. media al dataset: ${data.global_medoid.mean_corpus_similarity.toFixed(3)}<extra></extra>`,
        marker: {
          size: is3d ? 11 : 15,
          symbol: "diamond",
          color: "#0F172A",
          line: { width: 2.2, color: "#FFFFFF" },
        },
      };
      if (is3d) gTrace.z = [gPt.coords[2] ?? 0];
      traces.push(gTrace);
    }

    const evr = data.explained_variance_ratio;
    const xLabel =
      data.projection_method === "pca" && evr && evr[0] !== undefined
        ? `PCA 1 (${(evr[0] * 100).toFixed(1)}% varianza)`
        : data.projection_method === "umap"
        ? "UMAP 1"
        : "Asse 1";
    const yLabel =
      data.projection_method === "pca" && evr && evr[1] !== undefined
        ? `PCA 2 (${(evr[1] * 100).toFixed(1)}% varianza)`
        : data.projection_method === "umap"
        ? "UMAP 2"
        : "Asse 2";

    const layout: Record<string, unknown> = is3d
      ? {
          margin: { l: 0, r: 0, t: 10, b: 0 },
          legend: { orientation: "h", y: -0.05, font: { size: 11 } },
          scene: {
            xaxis: { title: xLabel, gridcolor: "#E2E8F0" },
            yaxis: { title: yLabel, gridcolor: "#E2E8F0" },
            zaxis: { title: "PCA 3", gridcolor: "#E2E8F0" },
          },
        }
      : {
          xaxis: { title: xLabel, gridcolor: "#F1F5F9", zerolinecolor: "#E2E8F0" },
          yaxis: { title: yLabel, gridcolor: "#F1F5F9", zerolinecolor: "#E2E8F0" },
          legend: { orientation: "h", y: -0.18, x: 0, font: { size: 11 } },
          hovermode: "closest",
        };

    return { traces, layout };
  }, [data, selectedId]);

  const handleUpload = async (file: File) => {
    setUploadBusy(true);
    setUploadErr(null);
    setUploadRes(null);
    try {
      const res = await api.uploadCv(file);
      setUploadRes(res);
    } catch (err) {
      setUploadErr(err instanceof Error ? err.message : "Errore upload");
    } finally {
      setUploadBusy(false);
    }
  };

  return (
    <div className="space-y-5">
      {/* Calm, plain-Italian header */}
      <div className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-xs">
        <div className="max-w-2xl">
          <h1 className="text-xl font-bold tracking-tight text-slate-900">Esplora i 3 Cluster e il CV Medioide</h1>
          <p className="mt-1 text-sm text-slate-600">
            Raggruppiamo i CV (o i passaggi più ricchi di evidenze) nello <strong>spazio originale 768D</strong> — clicca una card
            o un punto nel grafico per leggere subito a lato il profilo completo.
          </p>
          <p className="mt-1.5 flex items-center gap-1.5 text-xs text-slate-500">
            <Info className="h-3.5 w-3.5 shrink-0 text-indigo-500" />
            <span>
              <strong>Medioide</strong> = il {mode === "resumes" ? "CV reale" : "passaggio reale"} più vicino al centro del gruppo (non una media artificiale).
            </span>
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowUpload((v) => !v)}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
        >
          <Upload className="h-4 w-4" />
          Carica il tuo CV (PDF/TXT)
        </button>
      </div>

      {/* Upload drawer (optional) */}
      {showUpload && (
        <div className="rounded-2xl border border-indigo-200 bg-indigo-50/50 p-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Verifica in quale dei 3 cluster cade un nuovo CV</h2>
              <p className="mt-0.5 text-xs text-slate-600">
                Analisi istantanea locale (TF-IDF, zero GPU): nessun file viene salvato sul disco.
              </p>
            </div>
            <button type="button" onClick={() => setShowUpload(false)} className="rounded-lg p-1 text-slate-400 hover:bg-white hover:text-slate-700">
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <input
              ref={fileRef}
              type="file"
              accept=".pdf,.txt"
              className="text-xs text-slate-700 file:mr-3 file:rounded-lg file:border-0 file:bg-indigo-600 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-indigo-700"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleUpload(f);
              }}
            />
            {uploadBusy && <span className="text-xs font-medium text-indigo-700">Analisi del CV in corso...</span>}
            {uploadErr && <span className="text-xs font-semibold text-rose-600">{uploadErr}</span>}
          </div>
          {uploadRes && (
            <div className="mt-4 grid gap-3 rounded-xl border border-slate-200 bg-white p-4 md:grid-cols-3">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">Cluster assegnato</div>
                <div className="mt-1 flex items-center gap-2 text-sm font-bold text-slate-900">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: uploadRes.assigned_cluster.color }} />
                  {uploadRes.assigned_cluster.label}
                </div>
                <div className="mt-1 text-xs text-slate-500">
                  {uploadRes.n_passages_extracted} passaggi estratti · sim. centroide{" "}
                  <strong>{uploadRes.assigned_cluster.similarity_to_centroid.toFixed(3)}</strong>
                </div>
              </div>
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">CV medioide più vicino</div>
                <div className="mt-1 text-sm font-bold text-slate-900">CV {uploadRes.nearest_cluster_medoid.resume_id}</div>
                <div className="mt-1 text-xs text-slate-500">
                  Similarità al tuo CV: <strong>{uploadRes.nearest_cluster_medoid.similarity_to_uploaded.toFixed(3)}</strong>
                </div>
              </div>
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">CV reali più simili</div>
                <div className="mt-1 flex flex-wrap gap-1.5">
                  {uploadRes.similar_cvs.map((s) => (
                    <button
                      key={s.resume_id}
                      type="button"
                      onClick={() => {
                        setMode("resumes");
                        setSelectedId(s.resume_id);
                      }}
                      className="rounded-lg bg-slate-100 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-indigo-100 hover:text-indigo-700"
                    >
                      {s.resume_id} ({s.cosine_similarity.toFixed(2)})
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Single clean control bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-xs">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setMode("resumes")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "resumes" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              105 CV (Profili)
            </button>
            <button
              type="button"
              onClick={() => setMode("evidence_passages")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                mode === "evidence_passages" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Evidenze (Passaggi top)
            </button>
          </div>

          <div className="inline-flex rounded-xl bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setModel("best_small_sota")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                model === "best_small_sota" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Fine-Tuned SOTA (110M)
            </button>
            <button
              type="button"
              onClick={() => setModel("italian_biencoder")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                model === "italian_biencoder" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              SBERT-IT Pretrained
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {data?.metrics.silhouette_cosine !== null && data?.metrics.silhouette_cosine !== undefined && (
            <span className="rounded-lg bg-emerald-50 px-2.5 py-1 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
              Silhouette: {data.metrics.silhouette_cosine.toFixed(3)}
            </span>
          )}
          <div className="inline-flex rounded-xl bg-slate-100 p-1">
            {(
              [
                ["pca2", "2D PCA"],
                ["umap2", "2D UMAP"],
                ["pca3", "3D PCA"],
              ] as const
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                onClick={() => setProjChoice(val)}
                className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                  projChoice === val ? "bg-white text-slate-900 shadow-xs" : "text-slate-500 hover:text-slate-800"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</div>
      )}

      {/* Row 1: 4 clean clickable summary cards (3 Clusters + Global Medoid) */}
      {data && (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          {data.clusters.map((c) => {
            const isSelected = selectedId === c.medoid.id;
            return (
              <div
                key={c.cluster_id}
                className={`flex flex-col rounded-2xl border bg-white p-4 shadow-xs transition ${
                  isSelected ? "border-indigo-400 ring-2 ring-indigo-100" : "border-slate-200 hover:border-slate-300"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="h-3 w-3 shrink-0 rounded-full" style={{ backgroundColor: c.color }} />
                    <span className="text-xs font-bold uppercase tracking-wide text-slate-500">
                      Cluster {c.cluster_id + 1}
                    </span>
                  </div>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-slate-700">
                    {c.size} {mode === "resumes" ? "CV" : "pass."}
                  </span>
                </div>
                <h3 className="mt-1.5 text-sm font-bold leading-snug text-slate-900">{c.label}</h3>
                <div className="mt-3 space-y-1.5">
                  {data.skills.map((sk) => (
                    <SkillBar
                      key={sk.skill_id}
                      label={sk.label}
                      value={c.avg_skill_scores[sk.skill_id] ?? 0}
                      color={SKILL_COLORS[sk.skill_id] ?? c.color}
                      compact
                    />
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedId(c.medoid.id)}
                  className="mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-800 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
                >
                  <Star className="h-3.5 w-3.5" style={{ color: c.color }} />
                  Vedi Medioide ({c.medoid.resume_id})
                </button>
              </div>
            );
          })}

          {/* 4th Card: Global Medoid */}
          <div
            className={`flex flex-col rounded-2xl border bg-slate-900 p-4 text-white shadow-xs transition ${
              selectedId === data.global_medoid.id ? "border-indigo-400 ring-2 ring-indigo-300/60" : "border-slate-800"
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-indigo-300">
                <Diamond className="h-3.5 w-3.5" />
                {mode === "resumes" ? "CV Medioide Globale" : "Passaggio Medioide"}
              </div>
              <span className="rounded-full bg-white/10 px-2 py-0.5 text-[11px] font-semibold tabular-nums text-white">
                {data.global_medoid.resume_id}
              </span>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
              {mode === "resumes"
                ? "Il profilo reale più 'medio' tra tutti i 105 CV (vicinanza massima al centroide 768D)."
                : "Il passaggio reale più centrale tra tutte le evidenze comportamentali selezionate."}
            </p>
            <div className="mt-3 grid grid-cols-2 gap-2 rounded-xl bg-white/10 p-2.5 text-xs">
              <div>
                <div className="text-[10px] text-slate-300">Sim. centroide</div>
                <div className="font-bold tabular-nums text-white">{data.global_medoid.cosine_to_global_centroid.toFixed(3)}</div>
              </div>
              <div>
                <div className="text-[10px] text-slate-300">Sim. media corpus</div>
                <div className="font-bold tabular-nums text-white">{data.global_medoid.mean_corpus_similarity.toFixed(3)}</div>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setSelectedId(data.global_medoid.id)}
              className="mt-auto inline-flex w-full items-center justify-center gap-1.5 rounded-xl bg-white px-3 py-2 text-xs font-semibold text-slate-900 transition hover:bg-indigo-50"
            >
              <Sparkles className="h-3.5 w-3.5 text-indigo-600" />
              Apri {mode === "resumes" ? `CV ${data.global_medoid.resume_id}` : data.global_medoid.id}
            </button>
          </div>
        </div>
      )}

      {/* Row 2: Master-Detail Split (62% Interactive Scatter | 38% Live Detail Drawer) */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs lg:col-span-7">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-bold text-slate-900">
                Mappa {data?.projection_method.toUpperCase() ?? "PCA"} {projDims}D · {data?.n_items ?? "—"} {mode === "resumes" ? "CV" : "passaggi"}
              </h2>
              <p className="text-xs text-slate-500">Clicca qualsiasi punto per aprire la scheda a destra senza ricaricare.</p>
            </div>
            {loading && <span className="text-xs font-medium text-indigo-600">Aggiornamento...</span>}
          </div>
          {data ? (
            <PlotlyChart
              data={plotConfig.traces}
              layout={plotConfig.layout}
              height={460}
              onPointClick={(cid) => {
                if (typeof cid === "string") setSelectedId(cid);
              }}
            />
          ) : (
            <div className="flex h-[460px] items-center justify-center text-sm text-slate-400">Caricamento mappa...</div>
          )}
        </div>

        {/* Right-hand detail drawer */}
        <div className="flex max-h-[540px] flex-col rounded-2xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-5">
          {!selectedPoint ? (
            <div className="flex flex-1 flex-col items-center justify-center text-center text-slate-400">
              <FileText className="mb-2 h-8 w-8 stroke-1" />
              <p className="text-sm font-medium">Seleziona un punto nel grafico</p>
              <p className="mt-1 text-xs">Oppure clicca "Vedi Medioide" in una delle card sopra.</p>
            </div>
          ) : (
            <>
              <div className="border-b border-slate-100 pb-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className="rounded-full px-2.5 py-0.5 text-[11px] font-bold text-white"
                    style={{ backgroundColor: selectedPoint.color }}
                  >
                    Cluster {selectedPoint.cluster_id + 1}
                  </span>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-semibold uppercase text-slate-600">
                    {selectedPoint.split}
                  </span>
                  {selectedPoint.is_cluster_medoid && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-semibold text-amber-800 ring-1 ring-amber-200">
                      <Star className="h-3 w-3" /> Medioide Cluster
                    </span>
                  )}
                  {selectedPoint.is_global_medoid && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-slate-900 px-2 py-0.5 text-[11px] font-semibold text-white">
                      <Diamond className="h-3 w-3" /> Medioide Globale
                    </span>
                  )}
                </div>
                <h2 className="mt-2 text-lg font-bold text-slate-900">
                  {mode === "resumes" ? `CV ${selectedPoint.resume_id}` : `Passaggio ${selectedPoint.id}`}
                </h2>
                <p className="text-xs text-slate-500">
                  Similarità al centroide cluster:{" "}
                  <strong className="tabular-nums text-slate-800">{selectedPoint.cosine_to_cluster_centroid.toFixed(3)}</strong> · al centroide globale:{" "}
                  <strong className="tabular-nums text-slate-800">{selectedPoint.cosine_to_global_centroid.toFixed(3)}</strong>
                </p>
              </div>

              <div className="mt-3 flex-1 space-y-4 overflow-y-auto pr-1">
                {/* Soft skill bars */}
                <div className="space-y-2 rounded-xl bg-slate-50 p-3.5">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
                    Profilo Soft Skill ({model === "best_small_sota" ? "Fine-Tuned SOTA" : "Pretrained IT"})
                  </div>
                  {data?.skills.map((sk) => (
                    <SkillBar
                      key={sk.skill_id}
                      label={sk.label}
                      value={selectedPoint.skill_scores[sk.skill_id] ?? 0}
                      color={SKILL_COLORS[sk.skill_id] ?? "#4F46E5"}
                    />
                  ))}
                </div>

                {/* Evidence passage mode shows passage text directly */}
                {mode === "evidence_passages" ? (
                  <div>
                    <div className="mb-1.5 flex items-center justify-between text-xs font-bold text-slate-700">
                      <span>Testo del passaggio ({selectedPoint.section})</span>
                      <span className="font-normal text-slate-400">CV {selectedPoint.resume_id}</span>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-sm leading-relaxed text-slate-800">
                      {selectedPoint.text ?? selectedPoint.preview_text}
                    </div>
                  </div>
                ) : detailLoading ? (
                  <div className="py-6 text-center text-xs text-slate-400">Caricamento CV completo...</div>
                ) : resumeDetail ? (
                  <>
                    <div className="space-y-2">
                      <div className="text-[11px] font-bold uppercase tracking-wide text-slate-500">
                        Evidenza testuale principale per competenza
                      </div>
                      {resumeDetail.skill_summary.map((s) => (
                        <div key={s.skill_id} className="rounded-xl border border-slate-200 p-3">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-bold text-slate-800">{s.label}</span>
                            <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-[11px] font-semibold tabular-nums text-indigo-700">
                              {s.top_section} · {(s.top_score * 100).toFixed(0)}%
                            </span>
                          </div>
                          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{s.top_text}</p>
                        </div>
                      ))}
                    </div>

                    <details className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                      <summary className="cursor-pointer text-xs font-bold text-slate-700">
                        Leggi tutto il CV ({resumeDetail.n_passages} passaggi)
                      </summary>
                      <div className="mt-3 space-y-2.5 border-t border-slate-200 pt-2.5">
                        {resumeDetail.passages.map((p) => (
                          <div key={p.passage_id} className="text-xs leading-relaxed text-slate-700">
                            <span className="mr-1.5 inline-block rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600">
                              {p.section}
                            </span>
                            {p.text}
                          </div>
                        ))}
                      </div>
                    </details>
                  </>
                ) : null}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Collapsible scientific comparison: Pretrained vs Fine-Tuned */}
      {data && data.pretrained_vs_sota_comparison.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white shadow-xs">
          <button
            type="button"
            onClick={() => setShowCompare((v) => !v)}
            className="flex w-full items-center justify-between px-5 py-3.5 text-left"
          >
            <div>
              <span className="text-sm font-bold text-slate-900">
                Confronto Pretrained vs Fine-Tuned: perché i cluster si separano meglio dopo il training
              </span>
              <span className="ml-2 rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-semibold text-indigo-700">
                Test cieco 25 CV · n=152 passaggi mono-skill
              </span>
            </div>
            {showCompare ? <ChevronUp className="h-4 w-4 text-slate-500" /> : <ChevronDown className="h-4 w-4 text-slate-500" />}
          </button>
          {showCompare && (
            <div className="overflow-x-auto border-t border-slate-100 px-5 pb-4 pt-2">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-4 font-semibold">Modello</th>
                    <th className="py-2 pr-4 font-semibold">Silhouette vista attuale</th>
                    <th className="py-2 pr-4 font-semibold">ARI (test cieco 25 CV)</th>
                    <th className="py-2 pr-4 font-semibold">NMI (test cieco 25 CV)</th>
                    <th className="py-2 pr-4 font-semibold">Silhouette K-Means cieco</th>
                    <th className="py-2 font-semibold">Silhouette label reali</th>
                  </tr>
                </thead>
                <tbody>
                  {data.pretrained_vs_sota_comparison.map((row) => {
                    const isBest = row.model_name === "best_small_sota";
                    return (
                      <tr key={row.model_name} className={`border-b border-slate-100 last:border-0 ${isBest ? "bg-indigo-50/40" : ""}`}>
                        <td className="py-2.5 pr-4 font-semibold text-slate-900">
                          {row.full_label}
                          {isBest && <span className="ml-2 rounded bg-indigo-600 px-1.5 py-0.5 text-[10px] font-bold text-white">VINCENTE</span>}
                        </td>
                        <td className="py-2.5 pr-4 tabular-nums">{row.silhouette_cosine?.toFixed(4) ?? "—"}</td>
                        <td className={`py-2.5 pr-4 tabular-nums font-bold ${isBest ? "text-emerald-700" : "text-slate-600"}`}>
                          {row.blind_panel_ari?.toFixed(4) ?? "—"}
                        </td>
                        <td className={`py-2.5 pr-4 tabular-nums font-bold ${isBest ? "text-emerald-700" : "text-slate-600"}`}>
                          {row.blind_panel_nmi?.toFixed(4) ?? "—"}
                        </td>
                        <td className="py-2.5 pr-4 tabular-nums">{row.blind_panel_silhouette_cosine?.toFixed(4) ?? "—"}</td>
                        <td className="py-2.5 tabular-nums">{row.blind_panel_true_silhouette?.toFixed(4) ?? "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
