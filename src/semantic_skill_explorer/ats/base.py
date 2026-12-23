"""Base contracts and strictly synthetic Italian CV fixtures for external ATS audits.

Safety invariant: external ATS adapters MUST ONLY transmit synthetic, PII-free résumés
using RFC 2606 `.invalid` email addresses. Real candidate résumés are never uploaded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, field_validator

from semantic_skill_explorer.schemas import ATSCapabilityReport


class SyntheticCV(BaseModel):
    """Strictly synthetic Italian résumé fixture with zero real PII."""

    synthetic_id: str
    full_name: str
    email: str
    phone: str = "+39 000 0000000"
    headline: str
    resume_text_it: str
    target_skills: list[str] = Field(default_factory=list)
    is_synthetic: Literal[True] = True
    pii_free_verified: Literal[True] = True

    @field_validator("email")
    @classmethod
    def _enforce_invalid_tld(cls, value: str) -> str:
        lowered = value.strip().lower()
        if not lowered.endswith(".invalid"):
            raise ValueError(
                "SyntheticCV email MUST end with RFC 2606 '.invalid' TLD to guarantee zero real PII."
            )
        return lowered


class ATSResponse(BaseModel):
    """Standardized response envelope for mocked or live ATS contract calls."""

    ats_name: str
    operation: str
    success: bool
    status_code: int | None = None
    test_mode: Literal["mocked_contract", "live_api", "unsupported"]
    endpoint: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None


def generate_synthetic_italian_cvs(count: int = 3) -> list[SyntheticCV]:
    """Generate deterministic, PII-free Italian synthetic CVs for ATS API contract tests."""
    templates = [
        SyntheticCV(
            synthetic_id="SYN-IT-001",
            full_name="Test Candidate Uno (Sintetico)",
            email="synthetic.candidate.001@example.invalid",
            phone="+39 000 0000001",
            headline="Coordinatore Progetti Digitali — Profilo Sintetico",
            resume_text_it=(
                "[CURRICULUM SINTETICO — NESSUN DATO PERSONALE REALE]\n"
                "ESPERIENZA PROFESSIONALE\n"
                "Coordinatore Operativo (2021-2025) — Azienda Fittizia Alpha S.r.l.\n"
                "Ho allineato un team interfunzionale di 6 persone nella migrazione dei flussi "
                "documentali, risolvendo colli di bottiglia ricorrenti tramite checklist condivise "
                "e riunioni settimanali di retrospettiva. Ho mediato divergenze tra reparto tecnico "
                "e clienti interni ridefinendo le priorità trimestrali.\n"
                "COMPETENZE: Pianificazione operativa, gestione stakeholder, analisi processi."
            ),
            target_skills=["leadership", "problem_solving", "teamwork"],
        ),
        SyntheticCV(
            synthetic_id="SYN-IT-002",
            full_name="Test Candidate Due (Sintetico)",
            email="synthetic.candidate.002@example.invalid",
            phone="+39 000 0000002",
            headline="Analista Dati e Automazione — Profilo Sintetico",
            resume_text_it=(
                "[CURRICULUM SINTETICO — NESSUN DATO PERSONALE REALE]\n"
                "ESPERIENZA PROFESSIONALE\n"
                "Specialista Analisi Processi (2020-2025) — Ente Dimostrativo Beta S.p.A.\n"
                "Di fronte a ritardi imprevisti nella chiusura contabile mensile, ho scomposto "
                "l'errore nelle sue cause radice e costruito script Python di riconciliazione "
                "automatica, riducendo del 40% le anomalie manuali. Ho formato tre colleghi junior "
                "sul nuovo flusso operativo.\n"
                "COMPETENZE: Python, SQL, diagnostica anomalie, mentoring operativo."
            ),
            target_skills=["problem_solving", "teamwork"],
        ),
        SyntheticCV(
            synthetic_id="SYN-IT-003",
            full_name="Test Candidate Tre (Sintetico)",
            email="synthetic.candidate.003@example.invalid",
            phone="+39 000 0000003",
            headline="Responsabile Relazioni Clienti — Profilo Sintetico",
            resume_text_it=(
                "[CURRICULUM SINTETICO — NESSUN DATO PERSONALE REALE]\n"
                "ESPERIENZA PROFESSIONALE\n"
                "Referente Account B2B (2019-2025) — Società Esempio Gamma\n"
                "Ho gestito l'onboarding di 30 clienti in fase di cambio gestionale, ascoltando "
                "le obiezioni dei referenti locali e traducendo esigenze non formalizzate in "
                "piani di adozione graduale senza interruzioni del servizio.\n"
                "COMPETENZE: Ascolto attivo, gestione del cambiamento, orientamento al cliente."
            ),
            target_skills=["teamwork", "leadership"],
        ),
    ]
    if count <= 0:
        return []
    result: list[SyntheticCV] = []
    for idx in range(count):
        base = templates[idx % len(templates)]
        if idx < len(templates):
            result.append(base)
        else:
            result.append(
                base.model_copy(
                    update={
                        "synthetic_id": f"SYN-IT-{idx + 1:03d}",
                        "full_name": f"Test Candidate {idx + 1} (Sintetico)",
                        "email": f"synthetic.candidate.{idx + 1:03d}@example.invalid",
                    }
                )
            )
    return result


class ATSAdapter(ABC):
    """Abstract base adapter for external ATS capability & contract auditing."""

    ats_name: str = "Unknown ATS"
    documentation_url: str = ""

    def __init__(
        self,
        base_url: str = "",
        test_mode: Literal["mocked_contract", "live_api", "unsupported"] = "mocked_contract",
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.test_mode = test_mode
        self.timeout = timeout
        self._transport = transport

    @staticmethod
    def _assert_synthetic_cv(cv: SyntheticCV) -> None:
        if not cv.is_synthetic or not cv.pii_free_verified or not cv.email.endswith(".invalid"):
            raise ValueError("Refusing to transmit non-synthetic CV to external ATS adapter.")

    def _build_client(self, headers: dict[str, str] | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            headers=headers or {},
            timeout=self.timeout,
            transport=self._transport,
        )

    @abstractmethod
    def capability_report(self, contract_test_passed: bool | None = None) -> ATSCapabilityReport:
        """Return an honest, documentation-backed capability report for this ATS."""

    @abstractmethod
    def health_check(self) -> ATSResponse:
        """Verify authentication and base API reachability."""

    @abstractmethod
    def upload_synthetic_cv(self, cv: SyntheticCV) -> ATSResponse:
        """Create a synthetic candidate record / résumé payload via the ATS API."""

    @abstractmethod
    def search_candidates(self, query: str) -> ATSResponse:
        """Query the ATS candidate search endpoint (typically lexical)."""
