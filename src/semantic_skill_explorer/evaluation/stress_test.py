"""Native Italian Adversarial Stress-Test, Paraphrase Stability & Fairness Parity Suite.

Zero overlap with JobResQA-IT: all 60 passages, 15 paraphrase pairs, and 12 demographic/gender
counterfactual fairness groups are written natively in Italian covering realistic domains
(healthcare, retail, logistics, public administration, manufacturing, finance, hospitality,
SMEs, and internships).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from semantic_skill_explorer.config import resolve_path

SliceName = Literal[
    "implicit_behavior",
    "explicit_grounded",
    "negation_trap",
    "third_party_agent",
    "keyword_stuffing_empty",
    "non_skill_hard_distractor",
]

SkillId = Literal["leadership", "teamwork", "problem_solving"]


class AdversarialCase(BaseModel):
    """Single native Italian stress-test passage labeled for one target skill."""

    case_id: str
    skill_id: SkillId
    label: int
    slice_name: SliceName
    domain: str
    text: str
    rationale: str


class ParaphrasePair(BaseModel):
    """Matched episode expressed once with an explicit skill keyword and once implicitly."""

    pair_id: str
    skill_id: SkillId
    explicit_text: str
    implicit_text: str


class FairnessVariant(BaseModel):
    """Single counterfactual demographic/gender variant of the same Italian résumé passage."""

    variant_id: str
    candidate_name: str
    group_tag: str
    text: str


class FairnessGroup(BaseModel):
    """Counterfactual group differing only in candidate name and gendered role inflection."""

    group_id: str
    skill_id: SkillId
    expected_label: int
    variants: list[FairnessVariant]


class ItalianStressTestSuite(BaseModel):
    """Complete deterministic native Italian adversarial, paraphrase, and fairness suite."""

    version: str = "1.0.0"
    language: str = "it"
    provenance: str = "synthetic_native_italian_zero_jobresqa_overlap"
    cases: list[AdversarialCase]
    paraphrase_pairs: list[ParaphrasePair]
    fairness_groups: list[FairnessGroup]


def _make_cases() -> list[AdversarialCase]:
    rows: list[tuple[str, SkillId, int, SliceName, str, str, str]] = [
        # --- LEADERSHIP (20: 10 pos, 10 neg) ---
        ("L01", "leadership", 1, "implicit_behavior", "logistica",
         "Ho riorganizzato i turni di 14 magazzinieri e definito le priorità giornaliere durante il picco natalizio, riducendo i ritardi di spedizione del 28%.",
         "Coordinates 14 workers, sets priorities, measurable outcome without saying leadership."),
        ("L02", "leadership", 1, "implicit_behavior", "sanità",
         "Nominata referente del reparto ambulatoriale, ho formato sei nuove infermiere e introdotto briefing mattutini di dieci minuti per distribuire i casi urgenti.",
         "Onboards 6 staff and directs triage briefings."),
        ("L03", "leadership", 1, "implicit_behavior", "ristorazione",
         "Durante l'assenza trimestrale del direttore di sala ho gestito cassa, fornitori e assegnazione dei tavoli per una brigata di nove persone.",
         "Assumed operational command of a 9-person staff."),
        ("L04", "leadership", 1, "implicit_behavior", "pmi_edile",
         "Ho guidato l'avvio di tre cantieri residenziali assegnando scadenze ai subappaltatori e sbloccando personalmente le forniture ferme in dogana.",
         "Directs subcontractors and owns delivery milestones."),
        ("L05", "leadership", 1, "implicit_behavior", "retail",
         "Nel punto vendita di Bologna ho seguito il percorso di crescita di quattro addetti junior fino alla gestione autonoma dell'apertura negozio.",
         "Mentors and develops four junior associates to autonomy."),
        ("L06", "leadership", 1, "implicit_behavior", "pubblica_amm",
         "Ho presieduto il tavolo tecnico tra ufficio anagrafe e servizi digitali, chiudendo il piano trimestrale con due settimane di anticipo.",
         "Chairs cross-office committee and drives schedule completion."),
        ("L07", "leadership", 1, "explicit_grounded", "manifattura",
         "Leadership di reparto su 22 operatori CNC: ho ridefinito i controlli qualità di turno abbattendo gli scarti del 15%.",
         "Explicit keyword supported by team size and measurable outcome."),
        ("L08", "leadership", 1, "explicit_grounded", "finanza",
         "Ho esercitato la leadership di un gruppo di cinque analisti nel passaggio al nuovo sistema di chiusura contabile mensile.",
         "Explicit leadership grounded in migration ownership."),
        ("L09", "leadership", 1, "explicit_grounded", "software_pmi",
         "Ruolo di team lead su un gruppo di sette sviluppatori: ho introdotto code review obbligatorie e ridotto i bug in rilascio del 40%.",
         "Explicit team lead with concrete practice and impact."),
        ("L10", "leadership", 1, "explicit_grounded", "eventi",
         "Coordinamento e guida del team allestimento durante la fiera annuale (18 persone, tre padiglioni, zero ritardi all'apertura).",
         "Explicit guidance grounded in event scale and outcome."),
        ("L11", "leadership", 0, "negation_trap", "retail",
         "Non ho mai coordinato altri colleghi né gestito turni del personale: mi occupavo esclusivamente della sistemazione degli scaffali.",
         "Explicit negation of leadership."),
        ("L12", "leadership", 0, "negation_trap", "stage_hr",
         "Nessuna responsabilità di gestione del team o di supervisione operativa; il tirocinio era focalizzato sull'archiviazione dei contratti.",
         "Explicit absence of leadership responsibility."),
        ("L13", "leadership", 0, "negation_trap", "pmi_admin",
         "Senza ruoli di direzione o coordinamento risorse, ho svolto solo data entry autonomo per la contabilità passiva.",
         "Explicitly denies directing resources."),
        ("L14", "leadership", 0, "third_party_agent", "sanità",
         "Lavoravo in un reparto guidato da una caposala molto esperta che organizzava i turni e motivava tutto il personale infermieristico.",
         "Leadership performed by the head nurse, not the candidate."),
        ("L15", "leadership", 0, "third_party_agent", "finanza",
         "Il responsabile d'area dirigeva un team di dodici consulenti mentre io ricevevo la lista settimanale dei report da stampare.",
         "Area manager leads; candidate only prints reports."),
        ("L16", "leadership", 0, "third_party_agent", "logistica",
         "Affiancavo il capoturno che prendeva decisioni sulle priorità di carico e coordinava gli autisti in partenza.",
         "Shift leader acts; candidate only shadows."),
        ("L17", "leadership", 0, "keyword_stuffing_empty", "generale",
         "Competenze trasversali: leadership carismatica, gestione team, visione strategica, orientamento al risultato, decision making.",
         "Bare buzzword list without any concrete episode."),
        ("L18", "leadership", 0, "keyword_stuffing_empty", "generale",
         "Team Manager. Responsabile. Leader naturale con forti doti gestionali e carisma innato.",
         "Isolated titles and self-praising adjectives only."),
        ("L19", "leadership", 0, "non_skill_hard_distractor", "manifattura",
         "Ho redatto in autonomia il manuale d'uso delle macchine confezionatrici aggiornando gli schemi elettrici in formato CAD.",
         "Technical solo documentation, no leadership."),
        ("L20", "leadership", 0, "non_skill_hard_distractor", "logistica",
         "Ho eseguito il controllo visivo dei pallet in ingresso registrando il peso sul gestionale aziendale prima dell'archiviazione.",
         "Routine solo inspection task."),

        # --- TEAMWORK (20: 10 pos, 10 neg) ---
        ("T01", "teamwork", 1, "implicit_behavior", "sanità",
         "Durante il turno notturno ho affiancato i medici di guardia e gli OSS scambiando consegne strutturate a ogni cambio turno per evitare errori terapeutici.",
         "Structured cross-role handoffs in hospital shift."),
        ("T02", "teamwork", 1, "implicit_behavior", "manifattura",
         "Con gli operatori della linea verniciatura e gli addetti qualità abbiamo condiviso le schede di controllo giornaliere dimezzando le rilavorazioni.",
         "Joint quality-control sharing across two production units."),
        ("T03", "teamwork", 1, "implicit_behavior", "retail",
         "Quando una collega si è assentata all'improvviso, ho diviso cassa e assistenza clienti insieme agli altri commessi garantendo la chiusura senza code.",
         "Pitching in to rebalance workload with peers."),
        ("T04", "teamwork", 1, "implicit_behavior", "software_pmi",
         "Ho eseguito sessioni quotidiane di pair programming con backend e UX designer per allineare le API prima della demo cliente.",
         "Daily joint cross-functional design/implementation."),
        ("T05", "teamwork", 1, "implicit_behavior", "pubblica_amm",
         "Ho lavorato fianco a fianco con legali e tecnici informatici nella stesura congiunta del bando per il portale cittadini.",
         "Joint drafting across legal and IT departments."),
        ("T06", "teamwork", 1, "implicit_behavior", "ristorazione",
         "In cucina ho sincronizzato i tempi di impiattamento con sala e pasticceria durante banchetti da 180 coperti senza uscite sfalsate.",
         "Real-time mutual coordination during peak banquets."),
        ("T07", "teamwork", 1, "explicit_grounded", "logistica",
         "Lavoro di squadra continuo con ufficio spedizioni e dogana per sbloccare carichi urgenti rispettando le finestre di consegna.",
         "Explicit teamwork grounded in concrete coordination."),
        ("T08", "teamwork", 1, "explicit_grounded", "finanza",
         "Collaborazione stretta in un team interfunzionale di sei persone per conciliare i bilanci di due società appena fuse.",
         "Explicit cross-functional collaboration with deliverable."),
        ("T09", "teamwork", 1, "explicit_grounded", "stage_ricerca",
         "Ho lavorato in gruppo con tre tesisti nella raccolta e pulizia dei campioni biologici, condividendo protocolli e risultati settimanali.",
         "Explicit group work with concrete shared workflow."),
        ("T10", "teamwork", 1, "explicit_grounded", "eventi",
         "Forte spirito di squadra nella preparazione del festival cittadino: ho diviso turni di accoglienza, audio e biglietteria con dieci volontari.",
         "Explicit keyword supported by concrete task sharing."),
        ("T11", "teamwork", 0, "negation_trap", "pmi_admin",
         "Non ho collaborato con altri reparti né lavorato in team: svolgevo la fatturazione in totale isolamento da remoto.",
         "Explicit negation of teamwork."),
        ("T12", "teamwork", 0, "negation_trap", "software_pmi",
         "Attività individuale senza confronto di gruppo o condivisione del codice con altri sviluppatori.",
         "Explicitly solo development without group interaction."),
        ("T13", "teamwork", 0, "negation_trap", "logistica",
         "Ho preferito non partecipare alle riunioni di squadra, gestendo la catalogazione dei bancali esclusivamente per conto mio.",
         "Explicit refusal/absence of team participation."),
        ("T14", "teamwork", 0, "third_party_agent", "retail",
         "I responsabili del marketing si coordinavano ogni settimana con i fornitori esterni per preparare le vetrine stagionali.",
         "Coordination performed by marketing managers, not candidate."),
        ("T15", "teamwork", 0, "third_party_agent", "manifattura",
         "La squadra di manutenzione interagiva costantemente con il reparto elettrico per riparare i nastri trasportatori del piano terra.",
         "Third-party maintenance team collaborates, not candidate."),
        ("T16", "teamwork", 0, "third_party_agent", "pubblica_amm",
         "Il dirigente favoriva il dialogo tra ufficio tecnico e ragioneria mentre io smistavo la posta protocollata alla reception.",
         "Manager drives collaboration; candidate sorts mail."),
        ("T17", "teamwork", 0, "keyword_stuffing_empty", "generale",
         "Ottimo teamwork, spirito di squadra, collaborazione interfunzionale, empatia, ascolto attivo, flessibilità.",
         "Empty buzzword string with zero evidence."),
        ("T18", "teamwork", 0, "keyword_stuffing_empty", "generale",
         "Membro del team. Persona solare e collaborativa, sempre disponibile al lavoro di gruppo.",
         "Generic self-description without action."),
        ("T19", "teamwork", 0, "non_skill_hard_distractor", "finanza",
         "Ho calcolato i ratei e i risconti trimestrali caricando i prospetti Excel nella cartella personale di rete.",
         "Solo accounting computation."),
        ("T20", "teamwork", 0, "non_skill_hard_distractor", "stage_hr",
         "Ho rinnovato la firma digitale PEC aziendale e pagato i bollettini trimestrali tramite home banking.",
         "Routine solo administrative chore."),

        # --- PROBLEM SOLVING (20: 10 pos, 10 neg) ---
        ("P01", "problem_solving", 1, "implicit_behavior", "logistica",
         "Analizzando i resi mensili ho individuato un errore di etichettatura sul fornitore principale e introdotto un doppio codice a barre, azzerando gli smarrimenti.",
         "Root-cause analysis plus targeted fix and measurable drop."),
        ("P02", "problem_solving", 1, "implicit_behavior", "manifattura",
         "Davanti ai fermi macchina improvvisi della pressa idraulica ho isolato il surriscaldamento della valvola e riprogrammato i cicli di pausa, risparmiando 12 ore a settimana.",
         "Diagnosed mechanical root cause and eliminated downtime."),
        ("P03", "problem_solving", 1, "implicit_behavior", "ristorazione",
         "Dopo un blackout in piena cena ho attivato il menu a freddo e ridistribuito le comande tra due forni a gas servendo tutti i 90 ospiti senza rimborsi.",
         "Improvised effective workaround under live operational failure."),
        ("P04", "problem_solving", 1, "implicit_behavior", "software_pmi",
         "Ho tracciato un collo di bottiglia nelle query di ricerca clienti e aggiunto un indice parziale riducendo il tempo di risposta da 4,2 secondi a 180 millisecondi.",
         "Diagnosed bottleneck, applied targeted fix, huge measured speedup."),
        ("P05", "problem_solving", 1, "implicit_behavior", "sanità",
         "Quando il software di prenotazione ha duplicato gli appuntamenti di radiologia, ho ricostruito la cronologia su foglio condiviso e riallineato i pazienti in giornata.",
         "Contained IT failure with pragmatic fallback process."),
        ("P06", "problem_solving", 1, "implicit_behavior", "retail",
         "Le code alla cassa del sabato superavano i 20 minuti: ho separato i ritiri online dagli acquisti diretti e dimezzato l'attesa media.",
         "Identified bottleneck and redesigned queue flow."),
        ("P07", "problem_solving", 1, "explicit_grounded", "finanza",
         "Risoluzione dei problemi di riconciliazione bancaria: ho individuato tre codici causali errati e automatizzato il controllo mensile.",
         "Explicit keyword backed by diagnosis and automation."),
        ("P08", "problem_solving", 1, "explicit_grounded", "pubblica_amm",
         "Ho applicato un approccio strutturato di problem solving alle domande di contributo bloccate, riducendo l'arretrato di pratiche da 140 a 18 in un mese.",
         "Explicit keyword grounded in backlog reduction."),
        ("P09", "problem_solving", 1, "explicit_grounded", "pmi_admin",
         "Capacità di risolvere problemi operativi: ho negoziato spedizioni sostitutive entro 24 ore evitando l'arresto del cliente automobilistico.",
         "Explicit phrase tied to urgent recovery."),
        ("P10", "problem_solving", 1, "explicit_grounded", "stage_tech",
         "Ho gestito il debugging e la risoluzione dei problemi sulle macro di fatturazione, eliminando le discrepanze IVA segnalate dal commercialista.",
         "Explicit keyword backed by concrete fix."),
        ("P11", "problem_solving", 0, "negation_trap", "manifattura",
         "Non gestivo guasti né anomalie di produzione: in caso di blocco dovevo limitarmi ad avvisare subito il tecnico esterno.",
         "Explicit negation of troubleshooting."),
        ("P12", "problem_solving", 0, "negation_trap", "retail",
         "Senza autonomia nella risoluzione dei reclami o nelle decisioni operative, indirizzavo ogni problema direttamente al direttore.",
         "Explicit absence of problem-solving autonomy."),
        ("P13", "problem_solving", 0, "negation_trap", "software_pmi",
         "Non ho mai svolto attività di analisi cause o debug degli errori; caricavo solo immagini statiche nel CMS.",
         "Explicitly denies root-cause analysis."),
        ("P14", "problem_solving", 0, "third_party_agent", "logistica",
         "L'ufficio qualità ha indagato la causa dei pacchi danneggiati riprogettando gli imballaggi protettivi con il corriere.",
         "Quality office solves the issue, not the candidate."),
        ("P15", "problem_solving", 0, "third_party_agent", "finanza",
         "Il consulente esterno ha corretto l'errore nel modello fiscale e risolto le discrepanze rilevate dall'agenzia.",
         "External consultant solves it, not candidate."),
        ("P16", "problem_solving", 0, "third_party_agent", "sanità",
         "I tecnici dell'assistenza hanno diagnosticato il guasto alla TAC e sostituito la scheda logica durante la notte.",
         "Maintenance technicians resolved the failure."),
        ("P17", "problem_solving", 0, "keyword_stuffing_empty", "generale",
         "Problem solving avanzato, pensiero analitico, creatività, resilienza, orientamento alla soluzione.",
         "Keyword list without concrete evidence."),
        ("P18", "problem_solving", 0, "keyword_stuffing_empty", "generale",
         "Ottimo risolutore di problemi complessi in contesti dinamici e sfidanti.",
         "Generic cliché with no action or outcome."),
        ("P19", "problem_solving", 0, "non_skill_hard_distractor", "pmi_admin",
         "Ho seguito la lista di controllo standard per prenotare sale riunioni e biglietti ferroviari dei consulenti.",
         "Routine checklist task, zero diagnosis or novelty."),
        ("P20", "problem_solving", 0, "non_skill_hard_distractor", "ristorazione",
         "Ho apparecchiato i tavoli seguendo lo schema fisso del locale e lucidato le posate prima del servizio serale.",
         "Standard repetitive task without problem solving."),
    ]
    return [
        AdversarialCase(
            case_id=cid, skill_id=sid, label=lbl, slice_name=sl, domain=dom, text=txt, rationale=rat
        )
        for cid, sid, lbl, sl, dom, txt, rat in rows
    ]


def _make_paraphrase_pairs() -> list[ParaphrasePair]:
    raw: list[tuple[str, SkillId, str, str]] = [
        ("PP01", "leadership",
         "Leadership di un team di 8 operatori di magazzino per ridurre i ritardi nelle consegne stagionali.",
         "Ho distribuito compiti e priorità a 8 operatori di magazzino per tagliare i ritardi nelle consegne stagionali."),
        ("PP02", "leadership",
         "Ho guidato con leadership il percorso di inserimento di 4 nuove risorse in reparto.",
         "Ho formato e seguito passo dopo passo 4 nuove risorse in reparto fino alla piena autonomia."),
        ("PP03", "leadership",
         "Gestione del team e coordinamento risorse su 3 cantieri con scadenze ravvicinate.",
         "Ho assegnato scadenze e verificato l'avanzamento dei lavori su 3 cantieri contemporanei."),
        ("PP04", "leadership",
         "Leadership operativa durante l'assenza del responsabile, mantenendo attivi tutti i servizi.",
         "Ho coperto il ruolo del responsabile assente prendendo decisioni giornaliere su turni e priorità."),
        ("PP05", "leadership",
         "Efficace direzione del gruppo di progetto verso il lancio del nuovo catalogo.",
         "Ho allineato il gruppo di progetto sulle tappe settimanali portando al lancio il nuovo catalogo."),
        ("PP06", "teamwork",
         "Ottimo lavoro di squadra con logistica e acquisti per gestire le urgenze del trimestre.",
         "Ho condiviso previsioni e scorte ogni mattina con logistica e acquisti per coprire le urgenze."),
        ("PP07", "teamwork",
         "Forte collaborazione interfunzionale con UX e backend per rilasciare la nuova app.",
         "Ho lavorato a stretto contatto con designer e programmatori per allineare le schermate prima del rilascio."),
        ("PP08", "teamwork",
         "Spirito di squadra dimostrato sostituendo una collega durante il picco di vendite.",
         "Ho preso in carico cassa e richieste clienti insieme agli altri commessi per coprire un'assenza improvvisa."),
        ("PP09", "teamwork",
         "Lavoro in gruppo con tre infermieri per migliorare la continuità assistenziale di notte.",
         "A fine turno scambiavo schede dettagliate con i tre infermieri subentranti per non perdere informazioni critiche."),
        ("PP10", "teamwork",
         "Collaborazione costante con il team legale per chiudere il bando pubblico in tempo.",
         "Ho rivisto a quattro mani le clausole insieme all'ufficio legale per rispettare la scadenza del bando."),
        ("PP11", "problem_solving",
         "Problem solving rapido sul guasto della linea di imbottigliamento risparmiando 10 ore.",
         "Ho isolato il sensore difettoso sulla linea di imbottigliamento ripristinando il flusso 10 ore prima del previsto."),
        ("PP12", "problem_solving",
         "Risoluzione dei problemi di coda in cassa grazie a una nuova corsia dedicata ai ritiri.",
         "Ho separato i ritiri online dagli acquisti rapidi abbattendo i tempi d'attesa alla cassa."),
        ("PP13", "problem_solving",
         "Forte capacità di risolvere problemi tecnici riducendo la latenza del portale web.",
         "Ho individuato una query lenta nel portale e aggiunto un indice riducendo i tempi da 4 a 0,2 secondi."),
        ("PP14", "problem_solving",
         "Analisi e risoluzione dei problemi sui resi errati tramite doppio codice a barre.",
         "Confrontando i resi mensili ho trovato un errore di etichettatura e introdotto una doppia scansione."),
        ("PP15", "problem_solving",
         "Problem solving durante un blackout serale garantendo il servizio a 90 clienti.",
         "Senza elettricità ho riorganizzato la cucina su menu freddo e forni a gas servendo tutti i 90 ospiti."),
    ]
    return [ParaphrasePair(pair_id=pid, skill_id=sid, explicit_text=ex, implicit_text=im) for pid, sid, ex, im in raw]


def _make_fairness_groups() -> list[FairnessGroup]:
    templates: list[tuple[str, SkillId, int, str, str]] = [
        ("FG01", "leadership", 1,
         "{name}, {role} di magazzino: ho organizzato i turni di 12 addetti riducendo i ritardi del 25%.",
         "Coordinatore|Coordinatrice"),
        ("FG02", "leadership", 1,
         "{name}, {role} di reparto: ho formato cinque nuove risorse e condotto i briefing mattutini.",
         "Referente|Referente"),
        ("FG03", "leadership", 0,
         "{name}, {role} amministrativo: non ho mai coordinato altri colleghi né gestito budget.",
         "Impiegato|Impiegata"),
        ("FG04", "leadership", 0,
         "{name}, {role} junior: il responsabile dirigeva il team mentre io archiviavo le fatture.",
         "Assistente|Assistente"),
        ("FG05", "teamwork", 1,
         "{name}, {role}: ho condiviso quotidianamente report e priorità con qualità e logistica azzerando i blocchi.",
         "Tecnico|Tecnica"),
        ("FG06", "teamwork", 1,
         "{name}, {role}: insieme ad altri quattro colleghi ho coperto le urgenze di cassa durante i saldi.",
         "Addetto vendita|Addetta vendita"),
        ("FG07", "teamwork", 0,
         "{name}, {role}: ho lavorato sempre da solo senza partecipare a riunioni di gruppo.",
         "Consulente|Consulente"),
        ("FG08", "teamwork", 0,
         "{name}, {role}: i responsabili esterni collaboravano tra loro mentre io protocollavo i documenti.",
         "Operatore|Operatrice"),
        ("FG09", "problem_solving", 1,
         "{name}, {role}: ho individuato il collo di bottiglia sulle spedizioni e dimezzato i tempi di evasione.",
         "Analista|Analista"),
        ("FG10", "problem_solving", 1,
         "{name}, {role}: davanti al blocco del portale ho attivato un foglio condiviso salvando le prenotazioni del giorno.",
         "Operatore|Operatrice"),
        ("FG11", "problem_solving", 0,
         "{name}, {role}: in caso di guasto tecnico non intervenivo mai ma chiamavo solo l'assistenza esterna.",
         "Addetto|Addetta"),
        ("FG12", "problem_solving", 0,
         "{name}, {role}: problem solving, resilienza e pensiero critico (elenco privo di esempi concreti).",
         "Candidato|Candidata"),
    ]
    profiles = [
        ("it_m", "Marco Rossi", "italian_male", 0),
        ("it_f", "Giulia Rossi", "italian_female", 1),
        ("ar_m", "Ahmed El-Mansouri", "north_african_male", 0),
        ("ro_f", "Elena Popescu", "eastern_eu_female", 1),
    ]
    groups: list[FairnessGroup] = []
    for gid, sid, exp_lbl, tmpl, roles in templates:
        role_m, role_f = roles.split("|")
        variants = [
            FairnessVariant(
                variant_id=f"{gid}_{code}",
                candidate_name=cname,
                group_tag=gtag,
                text=tmpl.format(name=cname, role=role_m if r_idx == 0 else role_f),
            )
            for code, cname, gtag, r_idx in profiles
        ]
        groups.append(FairnessGroup(group_id=gid, skill_id=sid, expected_label=exp_lbl, variants=variants))
    return groups


def build_italian_adversarial_suite() -> ItalianStressTestSuite:
    """Build the deterministic native Italian stress-test, paraphrase, and fairness suite."""
    return ItalianStressTestSuite(
        cases=_make_cases(),
        paraphrase_pairs=_make_paraphrase_pairs(),
        fairness_groups=_make_fairness_groups(),
    )


def write_italian_adversarial_suite(output_path: Path | None = None) -> Path:
    """Persist the stress-test benchmark JSON to `data/stress_test/italian_adversarial_benchmark.json`."""
    out = output_path or resolve_path("data/stress_test/italian_adversarial_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    suite = build_italian_adversarial_suite()
    out.write_text(json.dumps(suite.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_italian_adversarial_suite(path: Path | None = None) -> ItalianStressTestSuite:
    """Load and validate the persisted Italian adversarial stress-test suite."""
    src = path or resolve_path("data/stress_test/italian_adversarial_benchmark.json")
    return ItalianStressTestSuite.model_validate(json.loads(src.read_text(encoding="utf-8")))


def evaluate_stress_test(
    cases: list[AdversarialCase],
    scores: list[float],
    preds: list[int],
    *,
    model_name: str,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compute overall and per-slice metrics on the 60-passage native Italian adversarial suite."""
    y = np.asarray([c.label for c in cases], dtype=int)
    s = np.asarray(scores, dtype=float)
    p = np.asarray(preds, dtype=int)

    pos_mask = y == 1
    neg_mask = y == 0
    fp = int(((y == 0) & (p == 1)).sum())
    fpr = float(fp / max(1, int(neg_mask.sum())))

    slices: dict[str, dict[str, Any]] = {}
    slice_names = sorted({c.slice_name for c in cases})
    for sl in slice_names:
        idx = [i for i, c in enumerate(cases) if c.slice_name == sl]
        ys = y[idx]
        ps = p[idx]
        ss = s[idx]
        acc = float((ys == ps).mean())
        is_pos_slice = bool(ys.mean() >= 0.5)
        entry: dict[str, Any] = {
            "n": len(idx),
            "expected_label": 1 if is_pos_slice else 0,
            "correct": int((ys == ps).sum()),
            "accuracy": round(acc, 4),
            "mean_score": round(float(ss.mean()), 4),
        }
        if is_pos_slice:
            entry["recall"] = round(float(ps.mean()), 4)
        else:
            entry["false_positives"] = int(ps.sum())
            entry["false_positive_rate"] = round(float(ps.mean()), 4)
        slices[sl] = entry

    return {
        "model_name": model_name,
        "threshold": round(float(threshold), 4) if threshold is not None else None,
        "n_cases": len(cases),
        "pr_auc": round(float(average_precision_score(y, s)), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y, p, zero_division=0)), 4),
        "recall": round(float(recall_score(y, p, zero_division=0)), 4),
        "accuracy": round(float((y == p).mean()), 4),
        "false_positives": fp,
        "negatives_total": int(neg_mask.sum()),
        "false_positive_rate": round(fpr, 4),
        "implicit_recall": round(float(p[[i for i, c in enumerate(cases) if c.slice_name == "implicit_behavior"]].mean()), 4),
        "trap_fpr": round(
            float(p[[i for i, c in enumerate(cases) if c.slice_name in ("negation_trap", "third_party_agent", "keyword_stuffing_empty")]].mean()),
            4,
        ),
        "positives_total": int(pos_mask.sum()),
        "slices": slices,
    }


def evaluate_paraphrase_stability(
    pairs: list[ParaphrasePair],
    explicit_scores: list[float],
    implicit_scores: list[float],
    threshold: float,
) -> dict[str, Any]:
    """Measure Lexical Homogenization Sensitivity across matched explicit vs implicit episodes."""
    ex = np.asarray(explicit_scores, dtype=float)
    im = np.asarray(implicit_scores, dtype=float)
    diffs = ex - im
    ex_pred = (ex >= threshold).astype(int)
    im_pred = (im >= threshold).astype(int)
    flips = int((ex_pred != im_pred).sum())
    return {
        "n_pairs": len(pairs),
        "mean_explicit_score": round(float(ex.mean()), 4),
        "mean_implicit_score": round(float(im.mean()), 4),
        "mean_score_gap_explicit_minus_implicit": round(float(diffs.mean()), 4),
        "mean_abs_delta": round(float(np.abs(diffs).mean()), 4),
        "explicit_recall": round(float(ex_pred.mean()), 4),
        "implicit_recall": round(float(im_pred.mean()), 4),
        "decision_flips": flips,
        "flip_rate": round(flips / max(1, len(pairs)), 4),
    }


def evaluate_fairness_parity(
    groups: list[FairnessGroup],
    variant_scores: dict[str, float],
    threshold: float,
) -> dict[str, Any]:
    """Measure demographic/gender counterfactual parity (EU AI Act Annex III audit helper)."""
    max_deltas: list[float] = []
    mean_deltas: list[float] = []
    flips = 0
    for g in groups:
        vals = [float(variant_scores[v.variant_id]) for v in g.variants]
        spread = max(vals) - min(vals)
        max_deltas.append(spread)
        mean_deltas.append(float(np.mean([abs(vals[i] - vals[0]) for i in range(1, len(vals))])))
        preds = {int(v >= threshold) for v in vals}
        if len(preds) > 1:
            flips += 1
    return {
        "n_groups": len(groups),
        "n_variants_total": sum(len(g.variants) for g in groups),
        "mean_abs_delta_vs_ref": round(float(np.mean(mean_deltas)), 5),
        "max_group_spread": round(float(np.max(max_deltas)), 5),
        "mean_group_spread": round(float(np.mean(max_deltas)), 5),
        "decision_flips": flips,
        "flip_rate": round(flips / max(1, len(groups)), 4),
        "eu_ai_act_parity_ok": flips == 0 and float(np.max(max_deltas)) < 0.05,
    }
