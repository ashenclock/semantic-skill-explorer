import { useEffect, useState } from "react";
import { BarChart3, CheckSquare, Compass, HelpCircle, Home, Network, Search, X } from "lucide-react";
import { api } from "./api";
import { HomePage } from "./pages/HomePage";
import { ClusterExplorerPage } from "./pages/ClusterExplorerPage";
import { SearchQaPage } from "./pages/SearchQaPage";
import { EvidenceGraphPage } from "./pages/EvidenceGraphPage";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { AnnotationEscoPage } from "./pages/AnnotationEscoPage";

export type RouteId = "home" | "cerca" | "mappa" | "evidenze" | "risultati" | "revisione";

export interface RouteState {
  tab: RouteId;
  cv?: string;
  q?: string;
}

const VALID_ROUTES: Set<RouteId> = new Set(["home", "cerca", "mappa", "evidenze", "risultati", "revisione"]);

function parseHash(): RouteState {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [pathPart, queryPart] = raw.split("?");
  const candidate = (pathPart || "home") as RouteId;
  const tab: RouteId = VALID_ROUTES.has(candidate) ? candidate : "home";
  const params = new URLSearchParams(queryPart || "");
  return {
    tab,
    cv: params.get("cv") || undefined,
    q: params.get("q") || undefined,
  };
}

export function navigateTo(tab: RouteId, params?: { cv?: string; q?: string }) {
  const qs = new URLSearchParams();
  if (params?.cv) qs.set("cv", params.cv);
  if (params?.q) qs.set("q", params.q);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  window.location.hash = `#/${tab === "home" ? "" : tab}${suffix}`;
}

const PRIMARY_NAV: Array<{ id: RouteId; label: string; icon: typeof Home }> = [
  { id: "home", label: "Home", icon: Home },
  { id: "cerca", label: "Cerca & Carica CV", icon: Search },
  { id: "mappa", label: "3 Cluster & CV", icon: Compass },
  { id: "evidenze", label: "Evidenze", icon: Network },
];

const RESEARCH_NAV: Array<{ id: RouteId; label: string; icon: typeof BarChart3 }> = [
  { id: "risultati", label: "Confronto ATS", icon: BarChart3 },
  { id: "revisione", label: "Revisione", icon: CheckSquare },
];

export default function App() {
  const [route, setRoute] = useState<RouteState>(parseHash);
  const [showGuide, setShowGuide] = useState(false);
  const [health, setHealth] = useState<{ resumes: number; passages: number; human_gold_count: number } | null>(null);

  useEffect(() => {
    const onHash = () => setRoute(parseHash());
    window.addEventListener("hashchange", onHash);
    void api.health().then(setHealth).catch(() => setHealth(null));
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      {/* Spacious Sticky Top Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-[1280px] items-center justify-between gap-4 px-5">
          {/* Brand */}
          <button
            type="button"
            onClick={() => navigateTo("home")}
            className="flex shrink-0 items-center gap-2.5 text-left"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-xs font-bold text-white shadow-xs">
              SE
            </div>
            <div className="hidden sm:block">
              <div className="text-sm font-bold leading-none text-slate-900">Skill Explorer</div>
              <div className="mt-0.5 text-[11px] font-medium text-slate-400">CV Italiani · ESCO</div>
            </div>
          </button>

          {/* Primary user-facing navigation */}
          <nav className="flex items-center gap-1 overflow-x-auto" aria-label="Navigazione principale">
            {PRIMARY_NAV.map((item) => {
              const Icon = item.icon;
              const active = route.tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigateTo(item.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-2 text-[13px] font-semibold transition ${
                    active ? "bg-indigo-50 text-indigo-700" : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className={`h-4 w-4 ${active ? "text-indigo-600" : "text-slate-400"}`} />
                  {item.label}
                </button>
              );
            })}

            <span className="mx-1.5 hidden h-5 w-px bg-slate-200 md:inline-block" aria-hidden="true" />

            {RESEARCH_NAV.map((item) => {
              const Icon = item.icon;
              const active = route.tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigateTo(item.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-2 text-[13px] font-semibold transition ${
                    active ? "bg-slate-900 text-white" : "text-slate-500 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className={`h-3.5 w-3.5 ${active ? "text-indigo-300" : "text-slate-400"}`} />
                  <span className="hidden lg:inline">{item.label}</span>
                  <span className="lg:hidden">{item.label.split(" ")[0]}</span>
                </button>
              );
            })}
          </nav>

          {/* Compact Help Button */}
          <button
            type="button"
            onClick={() => setShowGuide((v) => !v)}
            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50"
            aria-label="Apri guida rapida"
          >
            <HelpCircle className="h-3.5 w-3.5 text-indigo-600" />
            <span className="hidden md:inline">Guida</span>
          </button>
        </div>

        {/* Compact Quick-Help Popover */}
        {showGuide && (
          <div className="border-t border-slate-200 bg-indigo-50/70">
            <div className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-4 px-5 py-3 text-xs text-slate-700">
              <div className="flex flex-wrap gap-x-6 gap-y-1">
                <span><strong>1. Cerca & Carica CV:</strong> trova competenze anche implicite o carica un tuo PDF/TXT.</span>
                <span><strong>2. 3 Cluster & CV:</strong> esplora i 3 gruppi di profili e il CV più rappresentativo.</span>
                <span><strong>3. Evidenze:</strong> controlla la frase esatta dietro ogni collegamento.</span>
                <span><strong>4. Confronto ATS:</strong> vedi quanti candidati trovano i vari sistemi su 65 casi reali.</span>
              </div>
              <button type="button" onClick={() => setShowGuide(false)} className="rounded p-1 text-slate-500 hover:bg-white">
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-[1280px] flex-1 px-5 py-7">
        {route.tab === "home" && <HomePage />}
        {route.tab === "cerca" && <SearchQaPage initialQuery={route.q} />}
        {route.tab === "mappa" && <ClusterExplorerPage initialCv={route.cv} />}
        {route.tab === "evidenze" && <EvidenceGraphPage initialCv={route.cv} />}
        {route.tab === "risultati" && <BenchmarksPage />}
        {route.tab === "revisione" && <AnnotationEscoPage onGoldUpdated={() => void api.health().then(setHealth)} />}
      </main>

      {/* Subtle slim non-diagnostic footer */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1280px] flex-wrap items-center justify-between gap-2 px-5 py-3 text-[11px] text-slate-500">
          <span>
            {health ? `${health.resumes} CV anonimi · ${health.passages.toLocaleString("it-IT")} frasi indicizzate · ` : ""}
            Solo ricerca: identifica evidenze testuali nei CV, non misura competenze psicologiche reali e non automatizza assunzioni.
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium text-emerald-700">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            Cache locale attiva · nessun dato inviato online
          </span>
        </div>
      </footer>
    </div>
  );
}
