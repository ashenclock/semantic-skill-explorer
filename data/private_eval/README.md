# Cartella Locale CV Reali (Strettamente Privata — Gitignored)

Questa cartella è **ignorata da Git** (`.gitignore`) per proteggere la privacy dei candidati reali secondo il **GDPR**.

## Checklist prima di inserire un CV reale
1. Ottieni consenso esplicito dalla persona interessata.
2. Rimuovi **nome, cognome, email, telefono, indirizzo, codice fiscale, foto** e nomi aziendali identificativi.
3. Salva i file anonimizzati (`.pdf` o `.txt`) direttamente qui dentro.
4. Esegui lo script locale offline (zero invio a server esterni, zero inferenza LLM):

```bash
.venv/bin/python scripts/evaluate_private_cvs.py
```

Lo script segnala automaticamente eventuali tracce residue di PII (email, telefono, codice fiscale) e produce un report locale su `data/private_eval/private_eval_report.json` senza caricare alcun dato online.
