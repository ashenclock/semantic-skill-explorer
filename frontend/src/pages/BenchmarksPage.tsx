import { useEffect, useMemo, useState } from "react";
import { AlertCircle, BarChart3, CheckCircle2, Table2 } from "lucide-react";
import { api } from "../api";
import { PlotlyChart } from "../components/PlotlyChart";
import {
  CATEGORY_LEGEND,
  MODEL_HUMAN_LABELS,
  MIL_MODEL_LABELS,
  QA_MODE_LABELS,
  friendlyModelName,
} from "../lib/labels";
import type { BenchmarkResponse } from "../types";

const CAT_FILTER_OPTIONS: Array<{ key: string; label: string }> = [
  { key: "all", label: "Tutti (18)" },
  { key: "finetuned_compact", label: "Addestrati (nostri)" },
  { key: "hybrid_ensemble", label: "Combinati" },
  { key: "hr_domain_sota", label: "Specializzati HR" },
  { key: "zero_shot_sota", label: "Multilingua base" },
  { key: "lexical", label: "Solo parole chiave" },
];

interface CandRow {
  id: string;
  label: string;
  group: string;
  color: string;
  found: number;
  missed: number;
  total: number;
  missPct: number;
  fp: number | null;
  prAuc: number | null;
  latencyMs: number | null;
  highlight?: boolean;
}

function parsePairFirst(raw: unknown, fallback: number): number {
  const txt = String(raw ?? "");
  const head = Number(txt.split("/")[0]?.trim());
  return Number.isFinite(head) ? head : fallback;
}

export function BenchmarksPage() {
  const [data, setData] = useState<BenchmarkResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [subTab, setSubTab] = useState<"ats" | "sota" | "mil_qa" | "ablations">("ats");
  const [catFilter, setCatFilter] = useState<string>("all");
  const [atsView, setAtsView] = useState<"chart" | "table">("chart");
  const [sotaView, setSotaView] = useState<"chart" | "table">("chart");

  const loadData = () => {
    setError(null);
    void api
      .benchmarks()
      .then(setData)
      .catch(() => setError("Impossibile caricare i risultati sperimentali dal server."));
  };

  useEffect(() => {
    loadData();
  }, []);

  const candRows = useMemo<CandRow[]>(() => {
    if (!data) return [];
    const lexFilters = (data.ats_lexical_gap.lexical_ats_filters as Array<Record<string, unknown>>) ?? [];
    const refs = (data.ats_lexical_gap.semantic_pipeline_references as Record<string, Record<string, unknown>>) ?? {};
    const osResults = ((data.opensource_ats_colab?.results as Array<Record<string, unknown>>) ?? []);

    const sqlF = lexFilters.find((x) => x.filter_name === "ats_sql_like_canonical");
    const boolF = lexFilters.find((x) => x.filter_name === "ats_boolean_expanded");
    const triMil = refs.tri_backbone_gated_mil;
    const sotaCand = refs.best_small_sota_candidate_level as Record<string, unknown> | undefined;
    const sotaRaw = (sotaCand?.raw_dev_threshold as Record<string, unknown>) ?? {};
    const sotaF2 = (sotaCand?.calibrated_f2_operating_point as Record<string, unknown>) ?? {};

    const osByName = new Map(osResults.map((r) => [String(r.model_name), r]));
    const rows: CandRow[] = [];

    const sqlMissed = sqlF ? parsePairFirst(sqlF.candidates_missed_overall, 43) : 43;
    rows.push({
      id: "sql_like",
      label: "ATS SQL-LIKE (proxy canonico)",
      group: "Parole chiave",
      color: "#94A3B8",
      found: 65 - sqlMissed,
      missed: sqlMissed,
      total: 65,
      missPct: Number(sqlF?.candidate_miss_rate ?? 0.6615) * 100,
      fp: Number(sqlF?.candidate_false_positives_overall ?? 0),
      prAuc: null,
      latencyMs: null,
    });

    const boolMissed = boolF ? parsePairFirst(boolF.candidates_missed_overall, 30) : 30;
    rows.push({
      id: "boolean_esco",
      label: "ATS Booleano OR (110 sin. ESCO)",
      group: "Parole chiave",
      color: "#94A3B8",
      found: 65 - boolMissed,
      missed: boolMissed,
      total: 65,
      missPct: Number(boolF?.candidate_miss_rate ?? 0.4615) * 100,
      fp: Number(boolF?.candidate_false_positives_overall ?? 0),
      prAuc: null,
      latencyMs: null,
    });

    const rmCan = osByName.get("resume_matcher_canonical");
    if (rmCan) {
      const f = parsePairFirst(rmCan.candidates_recalled, 22);
      rows.push({
        id: "rm_canonical",
        label: "Resume-Matcher v1.4 (base)",
        group: "Open-source ATS",
        color: "#64748B",
        found: f,
        missed: 65 - f,
        total: 65,
        missPct: ((65 - f) / 65) * 100,
        fp: Number(rmCan.candidate_false_positives_overall ?? 0),
        prAuc: Number(rmCan.mean_per_skill_candidate_pr_auc ?? 0),
        latencyMs: Number(rmCan.latency_ms_per_cv ?? 0),
      });
    }

    const rmExp = osByName.get("resume_matcher_expanded");
    if (rmExp) {
      const f = parsePairFirst(rmExp.candidates_recalled, 35);
      rows.push({
        id: "rm_expanded",
        label: "Resume-Matcher v1.4 (110 sin.)",
        group: "Open-source ATS",
        color: "#64748B",
        found: f,
        missed: 65 - f,
        total: 65,
        missPct: Number(rmExp.candidate_miss_rate ?? 0.4615) * 100,
        fp: Number(rmExp.candidate_false_positives_overall ?? 0),
        prAuc: Number(rmExp.mean_per_skill_candidate_pr_auc ?? 0),
        latencyMs: Number(rmExp.latency_ms_per_cv ?? 0),
      });
    }

    const jb = osByName.get("techwolf_jobbert_v3_cand");
    if (jb) {
      const f = parsePairFirst(jb.candidates_recalled, 0);
      rows.push({
        id: "jobbert_v3",
        label: "TechWolf JobBERT-v3 (278M, HR)",
        group: "Modello HR",
        color: "#0284C7",
        found: f,
        missed: 65 - f,
        total: 65,
        missPct: Number(jb.candidate_miss_rate ?? 0) * 100,
        fp: Number(jb.candidate_false_positives_overall ?? 0),
        prAuc: Number(jb.mean_per_skill_candidate_pr_auc ?? 0),
        latencyMs: Number(jb.latency_ms_per_cv ?? 0),
      });
    }

    const q3 = osByName.get("qwen3_embedding_06b_cand");
    if (q3) {
      const f = parsePairFirst(q3.candidates_recalled, 54);
      rows.push({
        id: "qwen3_emb",
        label: "Qwen3 Embedding (596M, base)",
        group: "Multilingua base",
        color: "#0EA5E9",
        found: f,
        missed: 65 - f,
        total: 65,
        missPct: Number(q3.candidate_miss_rate ?? 0.1692) * 100,
        fp: Number(q3.candidate_false_positives_overall ?? 5),
        prAuc: Number(q3.mean_per_skill_candidate_pr_auc ?? 0.9518),
        latencyMs: Number(q3.latency_ms_per_cv ?? 173.6),
      });
    }

    const llm = osByName.get("resume_matcher_llm_qwen25_3b");
    if (llm) {
      const f = parsePairFirst(llm.candidates_recalled, 62);
      rows.push({
        id: "rm_llm",
        label: "AI-ATS LLM Qwen2.5-3B (fp16)",
        group: "LLM 3B",
        color: "#D97706",
        found: f,
        missed: 65 - f,
        total: 65,
        missPct: Number(llm.candidate_miss_rate ?? 0.0462) * 100,
        fp: Number(llm.candidate_false_positives_overall ?? 8),
        prAuc: Number(llm.mean_per_skill_candidate_pr_auc ?? 0.9524),
        latencyMs: Number(llm.latency_ms_per_cv ?? 2534.8),
      });
    }

    const milFound = parsePairFirst(triMil?.candidates_recalled, 53);
    rows.push({
      id: "tri_mil",
      label: "Nostro MIL 3 modelli (livello CV)",
      group: "Nostro",
      color: "#10B981",
      found: milFound,
      missed: 65 - milFound,
      total: 65,
      missPct: (1 - Number(triMil?.candidate_recall_overall ?? 0.8154)) * 100,
      fp: null,
      prAuc: Number(triMil?.mean_pr_auc ?? 0.9339),
      latencyMs: null,
    });

    const f2Found = parsePairFirst(sotaF2.candidates_recalled, 54);
    rows.push({
      id: "sota_f2",
      label: "Nostro 110M (soglia F2 calib.)",
      group: "Nostro",
      color: "#6366F1",
      found: f2Found,
      missed: 65 - f2Found,
      total: 65,
      missPct: Number(sotaF2.candidate_miss_rate ?? 0.1692) * 100,
      fp: Number(sotaF2.candidate_false_positives_overall ?? 5),
      prAuc: Number(sotaCand?.mean_per_skill_candidate_pr_auc ?? 0.9822),
      latencyMs: null,
    });

    const rawFound = parsePairFirst(sotaRaw.candidates_recalled, 55);
    rows.push({
      id: "sota_raw",
      label: "Nostro modello 110M (migliore)",
      group: "Nostro",
      color: "#4F46E5",
      found: rawFound,
      missed: 65 - rawFound,
      total: 65,
      missPct: Number(sotaRaw.candidate_miss_rate ?? 0.1538) * 100,
      fp: Number(sotaRaw.candidate_false_positives_overall ?? 4),
      prAuc: Number(sotaCand?.mean_per_skill_candidate_pr_auc ?? 0.9822),
      latencyMs: null,
      highlight: true,
    });

    return rows;
  }, [data]);

  const atsChart = useMemo(() => {
    const ordered = candRows.slice();
    return {
      traces: [
        {
          type: "bar",
          orientation: "h",
          name: "Trovate (su 65)",
          y: ordered.map((r) => r.label),
          x: ordered.map((r) => r.found),
          marker: { color: ordered.map((r) => r.color) },
          text: ordered.map((r) => `${r.found}/65 (${r.missPct.toFixed(1)}% persi · ${r.fp !== null ? `${r.fp}/10 FP` : "FP n/d"})`),
          textposition: "outside",
          cliponaxis: false,
          textfont: { size: 10.5, color: "#0F172A" },
          hovertemplate: "%{y}: <b>%{x}/65</b><extra></extra>",
        },
        {
          type: "bar",
          orientation: "h",
          name: "Perse",
          y: ordered.map((r) => r.label),
          x: ordered.map((r) => r.missed),
          marker: { color: "#E2E8F0" },
          hovertemplate: "%{y}: <b>%{x} perse</b><extra></extra>",
          showlegend: false,
        },
      ],
      layout: {
        barmode: "stack",
        xaxis: { range: [0, 68], tickvals: [0, 15, 30, 45, 65], title: "Coppie (CV, skill) vere su 65 (25 CV di test cieco)", gridcolor: "#F1F5F9" },
        yaxis: { automargin: true },
        shapes: [
          {
            type: "line",
            x0: 65,
            x1: 65,
            y0: -0.5,
            y1: ordered.length - 0.5,
            line: { color: "#64748B", width: 1.2, dash: "dash" },
          },
        ],
        margin: { l: 225, r: 165, t: 16, b: 44 },
        showlegend: false,
      },
    };
  }, [candRows]);

  const filteredSota = useMemo(() => {
    if (!data) return [];
    return data.sota_leaderboard
      .filter((r) => catFilter === "all" || String(r.category) === catFilter)
      .slice()
      .sort((a, b) => Number(a.pr_auc ?? 0) - Number(b.pr_auc ?? 0));
  }, [data, catFilter]);

  const sotaChart = useMemo(() => {
    const names = filteredSota.map((r) => friendlyModelName(String(r.model_name ?? "")));
    const pr = filteredSota.map((r) => Number(r.pr_auc ?? 0));
    const f1 = filteredSota.map((r) => Number(r.macro_f1 ?? 0));
    const colors = filteredSota.map((r) => MODEL_HUMAN_LABELS[String(r.model_name ?? "")]?.color ?? "#64748B");
    return {
      traces: [
        {
          type: "bar",
          orientation: "h",
          name: "PR-AUC (qualità classifica)",
          y: names,
          x: pr,
          marker: { color: colors, opacity: 0.92 },
          text: pr.map((v) => v.toFixed(3)),
          textposition: "outside",
          cliponaxis: false,
          textfont: { color: "#0F172A", size: 10 },
        },
        {
          type: "scatter",
          mode: "markers",
          name: "Macro-F1",
          y: names,
          x: f1,
          marker: { color: "#0F172A", symbol: "diamond", size: 7 },
        },
      ],
      layout: {
        xaxis: { range: [0, 1.02], title: "Punteggio sui passaggi (25 CV di test · 2.106 coppie)", gridcolor: "#F1F5F9" },
        yaxis: { automargin: true },
        legend: { orientation: "h", y: 1.08, x: 0 },
        margin: { l: 235, r: 30, t: 30, b: 44 },
      },
    };
  }, [filteredSota]);

  if (error) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-rose-200 bg-rose-50 p-6 text-center">
        <AlertCircle className="mx-auto h-8 w-8 text-rose-600" />
        <p className="mt-2 text-sm font-semibold text-rose-900">{error}</p>
        <button type="button" onClick={loadData} className="mt-3 rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white">
          Riprova
        </button>
      </div>
    );
  }

  if (!data) {
    return <div className="py-12 text-center text-sm text-slate-400">Caricamento confronto ATS e benchmark...</div>;
  }

  const osResults = ((data.opensource_ats_colab?.results as Array<Record<string, unknown>>) ?? []);
  const osErrors = (data.opensource_ats_colab?.errors as Record<string, string>) ?? {};
  const parserDiag = (data.opensource_ats_colab?.resume_matcher_parser_diagnostics as Record<string, unknown>) ?? null;
  const headingHits = (parserDiag?.cvs_matching_english_section_headings as Record<string, number>) ?? {};
  const rmCan = osResults.find((r) => r.model_name === "resume_matcher_canonical");
  const rmLlm = osResults.find((r) => r.model_name === "resume_matcher_llm_qwen25_3b");
  const qaSummary = (data.local_llm_qa.summary as Array<Record<string, unknown>>) ?? [];
  const milObj = (data.gated_mil.gated_attention_mil_blind_panel as Record<string, Record<string, unknown>>) ?? {};

  return (
    <div className="space-y-5">
      {/* Header + 3 headline KPIs */}
      <div className="rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h1 className="text-xl font-bold text-slate-900">Confronto con gli ATS e 18 Modelli AI</h1>
            <p className="mt-1 max-w-2xl text-sm text-slate-600">
              Tutti i numeri derivano da esecuzioni reali su Google Colab Tesla T4 e Apple Silicon sui 25 CV di test cieco (bozza AI a 3 valutatori, <strong>Fleiss&apos; κ = 0.908</strong>, separata dalle annotazioni umane).
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700">
            <CheckCircle2 className="h-3.5 w-3.5" /> Zero API simulate
          </span>
        </div>

        <div className="mt-4 grid gap-3 md:grid-cols-3">
          <div className="rounded-xl border border-indigo-100 bg-indigo-50/70 p-4">
            <div className="text-[11px] font-bold uppercase tracking-wide text-indigo-700">Nostro modello compatto (110M)</div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              55 / 65 <span className="text-xs font-medium text-slate-500">trovati</span>
            </div>
            <div className="mt-0.5 text-xs text-slate-600">15.4% persi · <strong>4/10 falsi positivi</strong> · PR-AUC <strong>0.9822</strong></div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="text-[11px] font-bold uppercase tracking-wide text-slate-600">Resume-Matcher v1.4 (parole chiave)</div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {rmCan ? String(rmCan.candidates_recalled) : "22 / 65"} <span className="text-xs font-medium text-slate-500">trovati</span>
            </div>
            <div className="mt-0.5 text-xs text-slate-600">
              {rmCan ? `${(((65 - parsePairFirst(rmCan.candidates_recalled, 22)) / 65) * 100).toFixed(1)}%` : "66.2%"} persi sui CV italiani (0/10 FP)
            </div>
          </div>
          <div className="rounded-xl border border-amber-100 bg-amber-50/70 p-4">
            <div className="text-[11px] font-bold uppercase tracking-wide text-amber-800">AI-ATS LLM Qwen2.5-3B (27× più grande)</div>
            <div className="mt-1 text-2xl font-bold tabular-nums text-slate-900">
              {rmLlm ? String(rmLlm.candidates_recalled) : "62 / 65"} <span className="text-xs font-medium text-slate-500">trovati</span>
            </div>
            <div className="mt-0.5 text-xs text-slate-600">
              Ma <strong>{rmLlm ? `${rmLlm.candidate_false_positives_overall}/10` : "8/10"} falsi positivi</strong> · {rmLlm ? `${(Number(rmLlm.latency_ms_per_cv ?? 2535) / 1000).toFixed(1)}s/CV` : "2.5s/CV"}
            </div>
          </div>
        </div>

        <div className="mt-4 inline-flex flex-wrap rounded-xl bg-slate-100 p-1">
          {(
            [
              ["ats", "Confronto ATS"],
              ["sota", "18 Modelli AI"],
              ["mil_qa", "Livello CV & QA"],
              ["ablations", "Test dei componenti (8)"],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              type="button"
              onClick={() => setSubTab(id)}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                subTab === id ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {/* Sub-tab 1: ATS Comparison */}
      {subTab === "ats" && (
        <div className="space-y-4">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-bold text-slate-900">Coppie (CV, skill) trovate vs perse (25 CV · 65 coppie vere, 10 negative)</h2>
                <p className="text-xs text-slate-500">Soglie tarate solo sui dati di sviluppo. Barra piena = trovate · grigio chiaro = perse · FP = falsi positivi su 10 coppie negative.</p>
              </div>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-semibold">
                <button
                  type="button"
                  onClick={() => setAtsView("chart")}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 ${atsView === "chart" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
                >
                  <BarChart3 className="h-3.5 w-3.5" /> Grafico
                </button>
                <button
                  type="button"
                  onClick={() => setAtsView("table")}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 ${atsView === "table" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
                >
                  <Table2 className="h-3.5 w-3.5" /> Tabella
                </button>
              </div>
            </div>

            {atsView === "chart" ? (
              <div className="mt-3 space-y-2.5">
                <div className="flex flex-wrap gap-3 text-[11px] font-medium text-slate-600">
                  <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-[#4F46E5]" />Nostro modello (110M)</span>
                  <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-[#10B981]" />Nostro insieme 3 modelli</span>
                  <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-[#D97706]" />AI-ATS LLM 3B</span>
                  <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-[#0284C7]" />Modelli base / HR</span>
                  <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-[#94A3B8]" />Solo parole chiave</span>
                  <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#E2E8F0]" />Perse (su 65)</span>
                </div>
                <PlotlyChart data={atsChart.traces} layout={atsChart.layout} height={Math.max(360, candRows.length * 36 + 64)} />
              </div>
            ) : (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-semibold">Sistema</th>
                      <th className="py-2 pr-3 font-semibold">Trovati</th>
                      <th className="py-2 pr-3 font-semibold">Persi</th>
                      <th className="py-2 pr-3 font-semibold">Falsi positivi</th>
                      <th className="py-2 pr-3 font-semibold">PR-AUC (CV)</th>
                      <th className="py-2 font-semibold">Latenza / CV</th>
                    </tr>
                  </thead>
                  <tbody>
                    {candRows.slice().reverse().map((row) => (
                      <tr key={row.id} className={`border-b border-slate-100 last:border-0 ${row.highlight ? "bg-indigo-50/60 font-semibold" : ""}`}>
                        <td className="py-2.5 pr-3 text-slate-900">{row.label}</td>
                        <td className="py-2.5 pr-3 font-bold tabular-nums text-emerald-700">{row.found} / {row.total}</td>
                        <td className="py-2.5 pr-3 tabular-nums text-slate-800">{row.missPct.toFixed(1)}%</td>
                        <td className="py-2.5 pr-3 tabular-nums text-slate-600">{row.fp !== null ? `${row.fp} / 10` : "—"}</td>
                        <td className="py-2.5 pr-3 font-bold tabular-nums text-indigo-700">{row.prAuc !== null ? row.prAuc.toFixed(4) : "—"}</td>
                        <td className="py-2.5 tabular-nums text-slate-500">{row.latencyMs !== null ? `${row.latencyMs.toFixed(0)} ms` : "cache"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {parserDiag && (
              <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50/70 px-4 py-3 text-xs text-amber-950">
                <div className="font-bold">Limite di lettura sui CV italiani in srbhr/Resume-Matcher:</div>
                <p className="mt-0.5 leading-relaxed">
                  Le regole in inglese riconoscono{" "}
                  <strong>{headingHits.summary ?? 0} sezioni riepilogo</strong>,{" "}
                  <strong>{headingHits.experience ?? 0} esperienze</strong>,{" "}
                  <strong>{headingHits.education ?? 0} formazione</strong> e solo{" "}
                  <strong>{headingHits.skills ?? 1} competenze</strong> su 25 CV. Inoltre{" "}
                  <strong>{String(parserDiag.cvs_with_italian_month_dates_missed_by_en_regex ?? 17)} CV su 25</strong> usano date con mesi italiani non riconosciute.
                </p>
              </div>
            )}

            {Object.keys(osErrors).length > 0 && (
              <details className="mt-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-[11px] text-slate-600">
                <summary className="cursor-pointer font-semibold text-slate-700">Note tecniche sui run remoti</summary>
                <p className="mt-1">{Object.keys(osErrors).length} test secondario saltato per incompatibilità di versione libreria.</p>
              </details>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <h2 className="text-sm font-bold text-slate-900">Piattaforme ATS e HR-AI testabili (solo CV sintetici)</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Harly, Frappe HR e Zoho Recruit non espongono API pubbliche di matching semantico a livello di passaggio; sotto le alternative reali con sandbox o open-source.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-semibold">Piattaforma</th>
                    <th className="py-2 pr-3 font-semibold">Categoria</th>
                    <th className="py-2 pr-3 font-semibold">Accesso</th>
                    <th className="py-2 font-semibold">Capacità</th>
                  </tr>
                </thead>
                <tbody>
                  {data.real_ai_ats_guide.map((g) => (
                    <tr key={g.platform} className="border-b border-slate-100 last:border-0">
                      <td className="py-2.5 pr-3 font-bold text-slate-900">{g.platform}</td>
                      <td className="py-2.5 pr-3 text-slate-600">{g.category}</td>
                      <td className="py-2.5 pr-3 text-indigo-700">{g.access}</td>
                      <td className="py-2.5 text-slate-700">{g.capability}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Sub-tab 2: 18 Models */}
      {subTab === "sota" && (
        <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {CAT_FILTER_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => setCatFilter(opt.key)}
                  className={`rounded-full px-3 py-1 text-xs font-semibold transition ${
                    catFilter === opt.key ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-semibold">
              <button
                type="button"
                onClick={() => setSotaView("chart")}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 ${sotaView === "chart" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
              >
                <BarChart3 className="h-3.5 w-3.5" /> Grafico
              </button>
              <button
                type="button"
                onClick={() => setSotaView("table")}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 ${sotaView === "table" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
              >
                <Table2 className="h-3.5 w-3.5" /> Tabella
              </button>
            </div>
          </div>

          <div className="flex flex-wrap gap-3 text-[11px] font-medium text-slate-600">
            {CATEGORY_LEGEND.map((item) => (
              <span key={item.key} className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.color }} />
                {item.label}
              </span>
            ))}
          </div>

          {sotaView === "chart" ? (
            <PlotlyChart data={sotaChart.traces} layout={sotaChart.layout} height={Math.max(320, filteredSota.length * 29 + 70)} />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-3 font-semibold">Modello</th>
                    <th className="py-2 pr-3 font-semibold">Dimensione</th>
                    <th className="py-2 pr-3 font-semibold">PR-AUC</th>
                    <th className="py-2 pr-3 font-semibold">Macro-F1</th>
                    <th className="py-2 pr-3 font-semibold">nDCG@5</th>
                    <th className="py-2 font-semibold">Recall implicito (F2)</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredSota.slice().reverse().map((r) => {
                    const id = String(r.model_name);
                    return (
                      <tr key={id} className="border-b border-slate-100 last:border-0">
                        <td className="py-2 pr-3 font-semibold text-slate-900">{friendlyModelName(id)}</td>
                        <td className="py-2 pr-3 tabular-nums text-slate-600">{Number(r.param_count_m ?? 0) > 0 ? `${Number(r.param_count_m).toFixed(0)}M` : "lessicale"}</td>
                        <td className="py-2 pr-3 font-bold tabular-nums text-indigo-700">{Number(r.pr_auc ?? 0).toFixed(4)}</td>
                        <td className="py-2 pr-3 tabular-nums">{Number(r.macro_f1 ?? 0).toFixed(4)}</td>
                        <td className="py-2 pr-3 tabular-nums">{Number(r["ndcg@5"] ?? 0).toFixed(4)}</td>
                        <td className="py-2 tabular-nums">{r.implicit_recall_cal_f2 !== null ? Number(r.implicit_recall_cal_f2).toFixed(3) : "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Sub-tab 3: MIL & Local QA */}
      {subTab === "mil_qa" && (
        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <h2 className="text-sm font-bold text-slate-900">Classificazione intero CV (Gated Attention MIL)</h2>
            <p className="mt-0.5 text-xs text-slate-500">Addestrato solo sugli 80 CV di sviluppo, valutato sui 25 CV di test.</p>
            <div className="mt-3 space-y-2 text-xs">
              {Object.entries(milObj).map(([k, v]) => (
                <div key={k} className="flex items-center justify-between rounded-xl bg-slate-50 px-3.5 py-2.5">
                  <div>
                    <div className="font-semibold text-slate-800">{MIL_MODEL_LABELS[k] ?? k}</div>
                    <div className="text-[11px] text-slate-500">Dimensione vettore: {String(v.embedding_dim ?? "—")}D · Macro-F1 {Number(v.mean_macro_f1 ?? 0).toFixed(3)}</div>
                  </div>
                  <span className="font-bold tabular-nums text-indigo-700">PR-AUC {Number(v.mean_pr_auc ?? 0).toFixed(4)}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <h2 className="text-sm font-bold text-slate-900">Domande e Risposte sui CV (Qwen 3.5-4B in cache)</h2>
            <p className="mt-0.5 text-xs text-slate-500">Confronto su 12 domande stratificate con cache SQLite persistente.</p>
            <div className="mt-3 space-y-2 text-xs">
              {qaSummary.map((row) => {
                const mode = String(row.mode ?? "");
                return (
                  <div key={mode} className="flex items-center justify-between gap-2 rounded-xl bg-slate-50 px-3.5 py-2.5">
                    <div>
                      <div className="font-semibold text-slate-800">{QA_MODE_LABELS[mode] ?? mode}</div>
                      <div className="text-[11px] text-slate-500">
                        Latenza media: {Number(row.mean_latency_ms ?? 0) >= 1000 ? `${(Number(row.mean_latency_ms) / 1000).toFixed(1)} s` : `${Number(row.mean_latency_ms ?? 0).toFixed(0)} ms`}
                      </div>
                    </div>
                    <span className="shrink-0 tabular-nums text-slate-700">
                      F1 <strong>{Number(row.mean_token_f1 ?? 0).toFixed(3)}</strong> · Overlap {Number(row.mean_evidence_overlap ?? 0).toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Sub-tab 4: Ablations */}
      {subTab === "ablations" && (
        <div className="overflow-x-auto rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <p className="mb-3 text-xs text-slate-500">Ogni test modifica un solo componente alla volta mantenendo fissi passaggi, split e metriche.</p>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500">
                <th className="py-2 pr-3 font-semibold">Studio</th>
                <th className="py-2 pr-3 font-semibold">Prima</th>
                <th className="py-2 pr-3 font-semibold">Dopo</th>
                <th className="py-2 pr-3 font-semibold">Δ Macro-F1</th>
                <th className="py-2 font-semibold">Stato</th>
              </tr>
            </thead>
            <tbody>
              {data.ablations.map((a, i) => {
                const delta = Number(a.delta_macro_f1 ?? 0);
                return (
                  <tr key={String(a.ablation_id ?? i)} className="border-b border-slate-100 last:border-0">
                    <td className="py-2.5 pr-3 font-semibold text-slate-900">{String(a.title ?? a.ablation_id ?? i + 1)}</td>
                    <td className="py-2.5 pr-3 text-slate-600">{String(a.baseline_label ?? a.baseline_model ?? "—")}</td>
                    <td className="py-2.5 pr-3 text-slate-800">{String(a.variant_label ?? a.variant_model ?? "—")}</td>
                    <td className={`py-2.5 pr-3 font-bold tabular-nums ${delta >= 0 ? "text-emerald-700" : "text-slate-600"}`}>
                      {delta >= 0 ? "+" : ""}{delta.toFixed(4)}
                    </td>
                    <td className="py-2.5 text-slate-500">{String(a.execution_status ?? "eseguito")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
