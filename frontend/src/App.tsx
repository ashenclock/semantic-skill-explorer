import { useEffect, useState } from "react";
import { BarChart3, CheckSquare, Compass, Network, Search, ShieldAlert } from "lucide-react";
import { api } from "./api";
import { ClusterExplorerPage } from "./pages/ClusterExplorerPage";
import { SearchQaPage } from "./pages/SearchQaPage";
import { EvidenceGraphPage } from "./pages/EvidenceGraphPage";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { AnnotationEscoPage } from "./pages/AnnotationEscoPage";

type TabId = "clusters" | "search" | "graph" | "benchmarks" | "annotations";

const NAV_ITEMS: Array<{ id: TabId; label: string; sub: string; icon: typeof Compass }> = [
  { id: "clusters", label: "Esplora & 3 Cluster", sub: "CV Medioide e mappa", icon: Compass },
  { id: "search", label: "Cerca nei CV & QA", sub: "Semantica vs keyword", icon: Search },
  { id: "graph", label: "Grafo Evidenze", sub: "Citazioni verificabili", icon: Network },
  { id: "benchmarks", label: "Benchmark SOTA & ATS", sub: "18 modelli Colab T4", icon: BarChart3 },
  { id: "annotations", label: "Annotazione & ESCO", sub: "Coda cieca 61 casi", icon: CheckSquare },
];

export default function App() {
  const [tab, setTab] = useState<TabId>("clusters");
  const [health, setHealth] = useState<{ resumes: number; passages: number; human_gold_count: number; cached_models: string[] } | null>(null);

  useEffect(() => {
    void api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Compact fixed left sidebar */}
      <aside className="sticky top-0 flex h-screen w-[240px] shrink-0 flex-col border-r border-slate-200 bg-white px-4 py-5">
        <div className="mb-6 px-1">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-sm font-bold text-white shadow-sm">
              SS
            </div>
            <div>
              <p className="text-sm font-bold leading-tight text-slate-900">Semantic Skill</p>
              <p className="text-[11px] font-medium text-indigo-600">Explorer · CV Italiani</p>
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`group flex w-full items-start gap-2.5 rounded-xl px-3 py-2.5 text-left transition ${
                  active
                    ? "bg-indigo-50 text-indigo-700 ring-1 ring-indigo-100"
                    : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                }`}
              >
                <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${active ? "text-indigo-600" : "text-slate-400 group-hover:text-slate-600"}`} />
                <div className="min-w-0">
                  <div className="truncate text-[13px] font-semibold">{item.label}</div>
                  <div className={`truncate text-[11px] ${active ? "text-indigo-500" : "text-slate-400"}`}>{item.sub}</div>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="mt-4 space-y-3 border-t border-slate-100 pt-4">
          {health && (
            <div className="rounded-xl bg-slate-50 px-3 py-2.5 text-[11px] text-slate-600">
              <div className="flex items-center gap-1.5 font-semibold text-emerald-700">
                <span className="h-2 w-2 rounded-full bg-emerald-500" />
                Cache locale attiva (zero GPU)
              </div>
              <div className="mt-1 flex justify-between tabular-nums">
                <span>{health.resumes} CV</span>
                <span>{health.passages.toLocaleString("it-IT")} passaggi</span>
              </div>
              <div className="mt-0.5 text-slate-500">
                Gold umani: <strong className="text-slate-700">{health.human_gold_count}</strong>
              </div>
            </div>
          )}

          <div className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 text-[11px] leading-snug text-amber-900">
            <div className="mb-1 flex items-center gap-1.5 font-semibold">
              <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-600" />
              Solo ricerca · Non diagnostico
            </div>
            Identifica evidenze testuali nei CV; non misura competenze psicologiche reali e non automatizza assunzioni.
          </div>
        </div>
      </aside>

      {/* Main workspace */}
      <main className="min-w-0 flex-1 px-7 py-6">
        <div className="mx-auto max-w-[1440px]">
          {tab === "clusters" && <ClusterExplorerPage />}
          {tab === "search" && <SearchQaPage />}
          {tab === "graph" && <EvidenceGraphPage />}
          {tab === "benchmarks" && <BenchmarksPage />}
          {tab === "annotations" && <AnnotationEscoPage onGoldUpdated={() => void api.health().then(setHealth)} />}
        </div>
      </main>
    </div>
  );
}
