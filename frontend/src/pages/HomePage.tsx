import { useState } from "react";
import { ArrowRight, BarChart3, CheckSquare, Compass, Network, Search } from "lucide-react";
import { navigateTo } from "../App";

export function HomePage() {
  const [quickQuery, setQuickQuery] = useState("");

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const q = quickQuery.trim();
    navigateTo("cerca", q ? { q } : undefined);
  };

  return (
    <div className="space-y-8">
      {/* Crisp 5-Second-Rule Hero */}
      <section className="rounded-3xl border border-slate-200 bg-white px-7 py-9 shadow-xs md:px-10">
        <div className="max-w-2xl">
          <div className="inline-flex items-center gap-2 rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700">
            Piattaforma di ricerca · 105 CV italiani · Tassonomia europea ESCO
          </div>
          <h1 className="mt-4 text-3xl font-bold tracking-tight text-slate-900 md:text-4xl">
            Trova soft skill reali nei CV, anche quando non sono scritte alla lettera.
          </h1>
          <p className="mt-3 text-base leading-relaxed text-slate-600">
            I filtri tradizionali cercano parole esatte come “leadership” o “teamwork” e perdono oltre metà dei candidati. Qui puoi cercare per significato, esplorare i 3 gruppi di profili e verificare sempre la frase originale.
          </p>
        </div>

        <form onSubmit={handleSearch} className="mt-6 flex max-w-2xl flex-wrap gap-2.5">
          <div className="relative min-w-[240px] flex-1">
            <Search className="absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              value={quickQuery}
              onChange={(e) => setQuickQuery(e.target.value)}
              placeholder="Es. gestione conflitti, coordinamento team, analisi problemi..."
              className="w-full rounded-xl border border-slate-200 bg-slate-50 py-3 pl-11 pr-4 text-sm text-slate-900 focus:border-indigo-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-100"
            />
          </div>
          <button
            type="submit"
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
          >
            Cerca nei CV
            <ArrowRight className="h-4 w-4" />
          </button>
        </form>

        {/* Exactly 3 Calm KPIs */}
        <div className="mt-8 grid gap-4 border-t border-slate-100 pt-6 sm:grid-cols-3">
          <div>
            <div className="text-2xl font-bold tabular-nums text-indigo-700">55 / 65</div>
            <div className="mt-0.5 text-xs font-medium text-slate-600">
              Coppie (CV, skill) trovate vs <strong>22 / 65</strong> a parole chiave <span className="text-slate-400">· test cieco 25 CV, bozza AI</span>
            </div>
          </div>
          <div>
            <div className="text-2xl font-bold tabular-nums text-slate-900">0.740 <span className="text-xs font-semibold text-slate-400">/ 1</span></div>
            <div className="mt-0.5 text-xs font-medium text-slate-600">
              Qualità classifica frasi (PR-AUC; supera modelli 5× più grandi)
            </div>
          </div>
          <div>
            <div className="text-2xl font-bold tabular-nums text-slate-900">CV 01353</div>
            <div className="mt-0.5 text-xs font-medium text-slate-600">
              Profilo più rappresentativo (tipico) dell'intero corpus italiano
            </div>
          </div>
        </div>
      </section>

      {/* 3 Primary User Entry Cards */}
      <section>
        <h2 className="mb-3 text-sm font-bold uppercase tracking-wide text-slate-500">Da dove vuoi iniziare?</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <button
            type="button"
            onClick={() => navigateTo("cerca")}
            className="group flex flex-col rounded-2xl border border-slate-200 bg-white p-6 text-left shadow-xs transition hover:border-indigo-300 hover:shadow-sm"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
              <Search className="h-5 w-5" />
            </div>
            <h3 className="mt-4 text-base font-bold text-slate-900">1. Cerca o carica un CV</h3>
            <p className="mt-1.5 flex-1 text-sm text-slate-600">
              Fai una ricerca nei 105 CV oppure carica un PDF/TXT per scoprire a quale gruppo appartiene.
            </p>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-indigo-600 group-hover:gap-2 transition-all">
              Apri ricerca <ArrowRight className="h-3.5 w-3.5" />
            </span>
          </button>

          <button
            type="button"
            onClick={() => navigateTo("mappa")}
            className="group flex flex-col rounded-2xl border border-slate-200 bg-white p-6 text-left shadow-xs transition hover:border-emerald-300 hover:shadow-sm"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-50 text-emerald-600">
              <Compass className="h-5 w-5" />
            </div>
            <h3 className="mt-4 text-base font-bold text-slate-900">2. Esplora i 3 gruppi di CV</h3>
            <p className="mt-1.5 flex-1 text-sm text-slate-600">
              Sfoglia i 3 cluster (elenco semplice o mappa 2D) e apri subito il profilo tipico di ogni gruppo.
            </p>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-emerald-700 group-hover:gap-2 transition-all">
              Esplora gruppi <ArrowRight className="h-3.5 w-3.5" />
            </span>
          </button>

          <button
            type="button"
            onClick={() => navigateTo("evidenze")}
            className="group flex flex-col rounded-2xl border border-slate-200 bg-white p-6 text-left shadow-xs transition hover:border-amber-300 hover:shadow-sm"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-50 text-amber-700">
              <Network className="h-5 w-5" />
            </div>
            <h3 className="mt-4 text-base font-bold text-slate-900">3. Verifica le citazioni</h3>
            <p className="mt-1.5 flex-1 text-sm text-slate-600">
              Controlla quale frase esatta del CV giustifica ogni competenza rilevata dal modello.
            </p>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-bold text-amber-700 group-hover:gap-2 transition-all">
              Apri evidenze <ArrowRight className="h-3.5 w-3.5" />
            </span>
          </button>
        </div>
      </section>

      {/* Secondary Research Area Links */}
      <section className="grid gap-4 md:grid-cols-2">
        <button
          type="button"
          onClick={() => navigateTo("risultati")}
          className="flex items-center justify-between gap-4 rounded-2xl border border-slate-200 bg-slate-100/70 px-5 py-4 text-left transition hover:bg-white hover:shadow-xs"
        >
          <div className="flex items-center gap-3.5">
            <BarChart3 className="h-5 w-5 shrink-0 text-slate-700" />
            <div>
              <div className="text-sm font-bold text-slate-900">Confronto con gli ATS e 18 modelli</div>
              <div className="text-xs text-slate-600">Resume-Matcher, Qwen, JobBERT-v3 e il nostro modello su Colab T4</div>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
        </button>

        <button
          type="button"
          onClick={() => navigateTo("revisione")}
          className="flex items-center justify-between gap-4 rounded-2xl border border-slate-200 bg-slate-100/70 px-5 py-4 text-left transition hover:bg-white hover:shadow-xs"
        >
          <div className="flex items-center gap-3.5">
            <CheckSquare className="h-5 w-5 shrink-0 text-slate-700" />
            <div>
              <div className="text-sm font-bold text-slate-900">Revisione umana (61 casi dubbi)</div>
              <div className="text-xs text-slate-600">Valuta alla cieca i casi in disaccordo e modifica le definizioni ESCO</div>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
        </button>
      </section>
    </div>
  );
}
