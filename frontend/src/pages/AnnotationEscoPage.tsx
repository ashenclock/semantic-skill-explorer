import { useEffect, useState } from "react";
import { Download, Eye, EyeOff, FileText, Save } from "lucide-react";
import { api } from "../api";
import type { AnnotationQueueResponse, ResumeDetail, TaxonomySkill } from "../types";

export function AnnotationEscoPage({ onGoldUpdated }: { onGoldUpdated: () => void }) {
  const [subTab, setSubTab] = useState<"queue" | "esco">("queue");
  const [queue, setQueue] = useState<AnnotationQueueResponse | null>(null);
  const [currentKey, setCurrentKey] = useState<string | null>(null);
  const [revealAi, setRevealAi] = useState(false);
  const [annotatorId, setAnnotatorId] = useState(() => localStorage.getItem("sse_reviewer_id") || "");
  const [rationale, setRationale] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const [cvContext, setCvContext] = useState<ResumeDetail | null>(null);
  const [showContext, setShowContext] = useState(false);

  const [skills, setSkills] = useState<TaxonomySkill[]>([]);
  const [editSkillId, setEditSkillId] = useState("leadership");
  const [editDef, setEditDef] = useState("");

  const itemKey = (p: { passage_id: string; skill_id: string }) => `${p.passage_id}__${p.skill_id}`;

  const loadQueue = (selectNextAfter?: string) => {
    void api.annotationQueue().then((res) => {
      setQueue(res);
      if (selectNextAfter) {
        const nextUnlabeled = res.items.find((it) => !it.already_annotated && itemKey(it) !== selectNextAfter);
        setCurrentKey(nextUnlabeled ? itemKey(nextUnlabeled) : res.items[0] ? itemKey(res.items[0]) : null);
      } else {
        setCurrentKey((prev) => {
          if (prev && res.items.some((it) => itemKey(it) === prev)) return prev;
          const firstOpen = res.items.find((it) => !it.already_annotated) ?? res.items[0];
          return firstOpen ? itemKey(firstOpen) : null;
        });
      }
    });
  };

  useEffect(() => {
    loadQueue();
    void api.taxonomy().then((res) => {
      setSkills(res.skills);
      const lead = res.skills[0];
      if (lead) {
        setEditSkillId(lead.skill_id);
        setEditDef(lead.custom_psychological_definition_it);
      }
    });
  }, []);

  const currentIdx = queue && currentKey ? Math.max(0, queue.items.findIndex((it) => itemKey(it) === currentKey)) : 0;
  const currentItem = queue?.items[currentIdx] ?? null;

  useEffect(() => {
    setShowContext(false);
    setCvContext(null);
  }, [currentKey]);

  const toggleContext = () => {
    if (!currentItem) return;
    if (showContext) {
      setShowContext(false);
      return;
    }
    setShowContext(true);
    void api.resumeDetail(currentItem.resume_id, "best_small_sota").then(setCvContext).catch(() => setCvContext(null));
  };

  const saveLabel = async (label: number, explicitness: "explicit" | "implicit" | "none") => {
    if (!currentItem) return;
    const rev = annotatorId.trim() || "revisore_umano";
    localStorage.setItem("sse_reviewer_id", rev);
    setToast(null);
    const keyJustSaved = itemKey(currentItem);
    const res = await api.submitAnnotation({
      passage_id: currentItem.passage_id,
      resume_id: currentItem.resume_id,
      skill_id: currentItem.skill_id,
      label,
      evidence_explicitness: explicitness,
      annotator_id: rev,
      rationale,
    });
    setRationale("");
    setRevealAi(false);
    setToast(`Salvata verifica umana #${res.human_gold_count} (CV ${currentItem.resume_id}).`);
    loadQueue(keyJustSaved);
    onGoldUpdated();
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (subTab !== "queue" || e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === "1") void saveLabel(0, "none");
      if (e.key === "2") void saveLabel(1, "implicit");
      if (e.key === "3") void saveLabel(1, "explicit");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const saveTaxonomy = async () => {
    await api.updateTaxonomy(editSkillId, { custom_psychological_definition_it: editDef });
    setToast(`Definizione '${editSkillId}' aggiornata su disco.`);
    const res = await api.taxonomy();
    setSkills(res.skills);
  };

  const doneCount = queue ? queue.total_queue - queue.remaining_count : 0;
  const pct = queue && queue.total_queue > 0 ? Math.round((doneCount / queue.total_queue) * 100) : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Revisione umana (casi dubbi)</h1>
          <p className="mt-1 text-sm text-slate-600">
            Valuta alla cieca i <strong>{queue?.total_queue ?? 61}</strong> passaggi su cui i revisori AI non erano d'accordo.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1">
            <button
              type="button"
              onClick={() => setSubTab("queue")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${subTab === "queue" ? "bg-indigo-600 text-white" : "text-slate-600"}`}
            >
              Casi da verificare ({queue?.remaining_count ?? 61})
            </button>
            <button
              type="button"
              onClick={() => setSubTab("esco")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${subTab === "esco" ? "bg-indigo-600 text-white" : "text-slate-600"}`}
            >
              Modifica definizioni (avanzato)
            </button>
          </div>
          <a
            href="/api/annotations/export"
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" /> Scarica CSV
          </a>
        </div>
      </div>

      {toast && <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">{toast}</div>}

      {subTab === "queue" && currentItem && (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Left: Judgment Card */}
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2 text-xs">
                <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-bold text-indigo-700">{currentItem.skill_label}</span>
                <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-semibold text-slate-600">
                  CV {currentItem.resume_id} · {currentItem.section}
                </span>
                <span className="text-slate-400">
                  Caso {currentIdx + 1} / {queue?.items.length}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={toggleContext}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
                >
                  <FileText className="h-3.5 w-3.5" />
                  {showContext ? "Nascondi CV" : "Mostra CV completo"}
                </button>
                <button
                  type="button"
                  onClick={() => setRevealAi((v) => !v)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
                >
                  {revealAi ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                  {revealAi ? "Nascondi bozza AI" : "Vedi bozza AI"}
                </button>
              </div>
            </div>

            <div className="mt-4 text-xs font-semibold text-slate-500">
              Questa frase dimostra la competenza <strong className="text-slate-900">{currentItem.skill_label}</strong>?
            </div>
            <blockquote className="my-3 rounded-xl border-l-4 border-indigo-500 bg-slate-50 p-4 text-base leading-relaxed text-slate-900">
              {currentItem.text}
            </blockquote>

            {showContext && cvContext && (
              <div className="mb-4 max-h-56 space-y-2 overflow-y-auto rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-700">
                {cvContext.passages.map((p) => (
                  <div key={p.passage_id} className={p.passage_id === currentItem.passage_id ? "rounded bg-indigo-100/70 p-1.5 font-semibold text-slate-900" : ""}>
                    <strong className="text-slate-500">[{p.section}]</strong> {p.text}
                  </div>
                ))}
              </div>
            )}

            {revealAi && (
              <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                <strong>Bozza automatica AI (solo riferimento, può sbagliare):</strong> voti positivi{" "}
                {currentItem.blind_panel_reveal.panel_pos_votes}/3 · {currentItem.blind_panel_reveal.panel_rationales}
              </div>
            )}

            <div className="grid gap-3 md:grid-cols-2">
              <input
                value={annotatorId}
                onChange={(e) => setAnnotatorId(e.target.value)}
                placeholder="Tuo nome (es. Mario Rossi)"
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900"
              />
              <input
                value={rationale}
                onChange={(e) => setRationale(e.target.value)}
                placeholder="Nota breve (opzionale)"
                className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900"
              />
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => void saveLabel(0, "none")}
                className="rounded-xl bg-slate-800 px-4 py-2.5 text-xs font-semibold text-white hover:bg-slate-900"
              >
                [1] No, nessuna prova
              </button>
              <button
                type="button"
                onClick={() => void saveLabel(1, "implicit")}
                className="rounded-xl bg-emerald-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-emerald-700"
              >
                [2] Sì, suggerita dai fatti
              </button>
              <button
                type="button"
                onClick={() => void saveLabel(1, "explicit")}
                className="rounded-xl bg-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                [3] Sì, scritta chiaramente
              </button>
            </div>
          </div>

          {/* Right: Progress & Quick Legend */}
          <div className="space-y-4 lg:col-span-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
              <div className="flex items-center justify-between text-xs font-bold text-slate-700">
                <span>Progresso revisione</span>
                <span className="tabular-nums text-indigo-700">{doneCount} / {queue?.total_queue ?? 61}</span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div className="h-full rounded-full bg-indigo-600 transition-all" style={{ width: `${pct}%` }} />
              </div>
              <div className="mt-3 flex gap-2">
                <button
                  type="button"
                  disabled={!queue || currentIdx <= 0}
                  onClick={() => queue && setCurrentKey(itemKey(queue.items[currentIdx - 1]))}
                  className="flex-1 rounded-xl border border-slate-200 py-1.5 text-xs font-semibold text-slate-600 disabled:opacity-40"
                >
                  ← Precedente
                </button>
                <button
                  type="button"
                  disabled={!queue || currentIdx + 1 >= queue.items.length}
                  onClick={() => queue && setCurrentKey(itemKey(queue.items[currentIdx + 1]))}
                  className="flex-1 rounded-xl border border-slate-200 py-1.5 text-xs font-semibold text-slate-600 disabled:opacity-40"
                >
                  Successivo →
                </button>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5 text-xs leading-relaxed text-slate-600 shadow-xs">
              <div className="mb-2 font-bold text-slate-900">Come scegliere in 5 secondi</div>
              <ul className="space-y-2">
                <li><strong className="text-slate-900">No:</strong> negazione, solo titolo generico o azione svolta da un collega.</li>
                <li><strong className="text-emerald-700">Suggerita dai fatti:</strong> non compare la parola esatta, ma descrive un comportamento concreto (es. “ho riorganizzato i turni riducendo i ritardi”).</li>
                <li><strong className="text-indigo-700">Scritta chiaramente:</strong> nomina esplicitamente la competenza con un contesto reale.</li>
              </ul>
              <p className="mt-3 border-t border-slate-100 pt-2.5 text-[11px] text-slate-400">
                Tasti rapidi: <strong>1</strong> No · <strong>2</strong> Suggerita · <strong>3</strong> Chiara. Salvato localmente in CSV.
              </p>
            </div>
          </div>
        </div>
      )}

      {subTab === "esco" && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap gap-2">
            {skills.map((s) => (
              <button
                key={s.skill_id}
                type="button"
                onClick={() => {
                  setEditSkillId(s.skill_id);
                  setEditDef(s.custom_psychological_definition_it);
                }}
                className={`rounded-full px-3.5 py-1.5 text-xs font-semibold ${
                  editSkillId === s.skill_id ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-700"
                }`}
              >
                {s.preferred_label_it}
              </button>
            ))}
          </div>
          {(() => {
            const sk = skills.find((s) => s.skill_id === editSkillId);
            if (!sk) return null;
            return (
              <div className="mt-4 space-y-3">
                <label className="block text-xs font-bold text-slate-700">
                  Definizione operativa della competenza
                  <textarea
                    rows={4}
                    value={editDef}
                    onChange={(e) => setEditDef(e.target.value)}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 p-3 text-sm font-normal text-slate-900"
                  />
                </label>
                <div className="text-xs text-slate-600">
                  <strong>Sinonimi attivi:</strong> {sk.synonyms_it.join(", ")}
                </div>
                <details className="text-[11px] text-slate-400">
                  <summary className="cursor-pointer font-semibold">Riferimento standard UE (ESCO)</summary>
                  <code className="mt-1 block">{sk.esco_uri}</code>
                </details>
                <button
                  type="button"
                  onClick={() => void saveTaxonomy()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
                >
                  <Save className="h-3.5 w-3.5" /> Salva definizione
                </button>
              </div>
            );
          })()}
        </div>
      )}
    </div>
  );
}
