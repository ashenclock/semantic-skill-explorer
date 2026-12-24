import { useEffect, useState } from "react";
import { Download, Eye, EyeOff, Save } from "lucide-react";
import { api } from "../api";
import type { AnnotationQueueResponse, TaxonomySkill } from "../types";

export function AnnotationEscoPage({ onGoldUpdated }: { onGoldUpdated: () => void }) {
  const [subTab, setSubTab] = useState<"queue" | "esco">("queue");
  const [queue, setQueue] = useState<AnnotationQueueResponse | null>(null);
  const [idx, setIdx] = useState(0);
  const [revealAi, setRevealAi] = useState(false);
  const [annotatorId, setAnnotatorId] = useState("chiara_human");
  const [rationale, setRationale] = useState("");
  const [toast, setToast] = useState<string | null>(null);

  const [skills, setSkills] = useState<TaxonomySkill[]>([]);
  const [editSkillId, setEditSkillId] = useState("leadership");
  const [editDef, setEditDef] = useState("");

  const loadQueue = () => void api.annotationQueue().then(setQueue);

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

  const currentItem = queue?.items[idx] ?? null;

  const saveLabel = async (label: number, explicitness: "explicit" | "implicit" | "none") => {
    if (!currentItem) return;
    setToast(null);
    const res = await api.submitAnnotation({
      passage_id: currentItem.passage_id,
      resume_id: currentItem.resume_id,
      skill_id: currentItem.skill_id,
      label,
      evidence_explicitness: explicitness,
      annotator_id: annotatorId.trim() || "human_researcher",
      rationale,
    });
    setRationale("");
    setRevealAi(false);
    setToast(`Salvata annotazione gold #${res.human_gold_count} (${currentItem.passage_id}).`);
    loadQueue();
    onGoldUpdated();
    if (queue && idx + 1 < queue.items.length) setIdx(idx + 1);
  };

  const saveTaxonomy = async () => {
    await api.updateTaxonomy(editSkillId, { custom_psychological_definition_it: editDef });
    setToast(`Definizione ESCO '${editSkillId}' aggiornata su disco.`);
    const res = await api.taxonomy();
    setSkills(res.skills);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-xs">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Annotazione Cieca &amp; Tassonomia ESCO</h1>
          <p className="mt-1 text-sm text-slate-600">
            Coda prioritaria dei <strong>61 casi di disaccordo</strong> per creare il gold standard umano (voti AI nascosti di default).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-xl bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setSubTab("queue")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${subTab === "queue" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
            >
              Coda Cieca ({queue?.remaining_count ?? 61})
            </button>
            <button
              type="button"
              onClick={() => setSubTab("esco")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${subTab === "esco" ? "bg-white text-indigo-700 shadow-xs" : "text-slate-600"}`}
            >
              Editor ESCO v1.2.0
            </button>
          </div>
          <a
            href="/api/annotations/export"
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
          >
            <Download className="h-3.5 w-3.5" /> CSV Gold
          </a>
        </div>
      </div>

      {toast && <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-semibold text-emerald-800">{toast}</div>}

      {subTab === "queue" && currentItem && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2 text-xs">
              <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-bold text-indigo-700">{currentItem.skill_label}</span>
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-semibold text-slate-600">
                CV {currentItem.resume_id} · {currentItem.section}
              </span>
              <span className="text-slate-400">
                Caso {idx + 1} / {queue?.items.length}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setRevealAi((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600 hover:bg-slate-50"
            >
              {revealAi ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              {revealAi ? "Nascondi voti AI" : "Rivela voti pannello AI"}
            </button>
          </div>

          <blockquote className="my-5 rounded-xl border-l-4 border-indigo-500 bg-slate-50 p-4 text-sm leading-relaxed text-slate-900">
            {currentItem.text}
          </blockquote>

          {revealAi && (
            <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
              <strong>Pannello AI (silver_weak — NON è gold umano):</strong> voti positivi {currentItem.blind_panel_reveal.panel_pos_votes}/3 ·{" "}
              {currentItem.blind_panel_reveal.panel_rationales}
            </div>
          )}

          <div className="grid gap-3 md:grid-cols-2">
            <input
              value={annotatorId}
              onChange={(e) => setAnnotatorId(e.target.value)}
              placeholder="ID annotatore umano"
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900"
            />
            <input
              value={rationale}
              onChange={(e) => setRationale(e.target.value)}
              placeholder="Motivazione breve (opzionale)"
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-900"
            />
          </div>

          <div className="mt-4 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => void saveLabel(1, "implicit")}
              className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
            >
              Positivo (Implicito)
            </button>
            <button
              type="button"
              onClick={() => void saveLabel(1, "explicit")}
              className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
            >
              Positivo (Esplicito)
            </button>
            <button
              type="button"
              onClick={() => void saveLabel(0, "none")}
              className="rounded-xl bg-slate-800 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-900"
            >
              Negativo (Nessuna evidenza)
            </button>
            <div className="ml-auto flex gap-1.5">
              <button
                type="button"
                disabled={idx === 0}
                onClick={() => {
                  setIdx((i) => Math.max(0, i - 1));
                  setRevealAi(false);
                }}
                className="rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-600 disabled:opacity-40"
              >
                Precedente
              </button>
              <button
                type="button"
                disabled={!queue || idx + 1 >= queue.items.length}
                onClick={() => {
                  setIdx((i) => i + 1);
                  setRevealAi(false);
                }}
                className="rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-600 disabled:opacity-40"
              >
                Successivo
              </button>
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
                <div className="text-xs text-slate-500">URI ESCO v1.2.0: <code>{sk.esco_uri}</code></div>
                <label className="block text-xs font-bold text-slate-700">
                  Definizione psicologica operativa
                  <textarea
                    rows={4}
                    value={editDef}
                    onChange={(e) => setEditDef(e.target.value)}
                    className="mt-1.5 w-full rounded-xl border border-slate-200 bg-slate-50 p-3 text-sm font-normal text-slate-900"
                  />
                </label>
                <div className="text-xs text-slate-600">
                  <strong>Sinonimi:</strong> {sk.synonyms_it.join(", ")}
                </div>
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
