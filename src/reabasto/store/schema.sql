-- Operational state for Reabasto AI (SQLite). Applied idempotently on every start.
-- Dates are ISO strings (YYYY-MM-DD); timestamps are ISO-8601 UTC strings.
-- JSON columns hold Pydantic dumps of the contracts in reabasto.domain.

CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER PRIMARY KEY,
    applied_at  TEXT NOT NULL
);

-- One row per received file, accepted or rejected. sha256 makes /ingest idempotent.
CREATE TABLE IF NOT EXISTS loads (
    id           INTEGER PRIMARY KEY,
    sha256       TEXT NOT NULL UNIQUE,
    filename     TEXT NOT NULL,
    fecha        TEXT,
    received_at  TEXT NOT NULL,
    user         TEXT NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('accepted', 'rejected')),
    score        REAL NOT NULL,
    rows         INTEGER NOT NULL,
    reasons      TEXT NOT NULL DEFAULT '[]',
    report       TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_loads_fecha ON loads (fecha, status);

-- On-hand snapshot (LABST) carried by accepted loads.
CREATE TABLE IF NOT EXISTS stock (
    id         INTEGER PRIMARY KEY,
    load_id    INTEGER NOT NULL REFERENCES loads (id),
    fecha      TEXT NOT NULL,
    store_nbr  INTEGER NOT NULL,
    item_nbr   INTEGER NOT NULL,
    labst      REAL NOT NULL,
    uom        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stock_series ON stock (store_nbr, item_nbr, fecha);

-- One proposal per (fecha, tienda, sku). payload is a domain.Proposal.
CREATE TABLE IF NOT EXISTS proposals (
    id              INTEGER PRIMARY KEY,
    fecha           TEXT NOT NULL,
    tienda          INTEGER NOT NULL,
    sku             INTEGER NOT NULL,
    payload         TEXT NOT NULL,
    cantidad        REAL NOT NULL CHECK (cantidad >= 0),
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'adjusted', 'rejected')),
    modelo_version  TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    UNIQUE (fecha, tienda, sku)
);
CREATE INDEX IF NOT EXISTS idx_proposals_status ON proposals (fecha, status);

-- Final explanation of a proposal (domain.Explicacion) and how it was obtained.
CREATE TABLE IF NOT EXISTS explanations (
    proposal_id        INTEGER PRIMARY KEY REFERENCES proposals (id) ON DELETE CASCADE,
    payload            TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('ok', 'retried', 'fallback')),
    nivel_riesgo       TEXT NOT NULL,
    requiere_revision  INTEGER NOT NULL,
    created_at         TEXT NOT NULL
);

-- One row per attempt against the model (domain.LLMCallRecord).
CREATE TABLE IF NOT EXISTS llm_calls (
    id                INTEGER PRIMARY KEY,
    proposal_id       INTEGER NOT NULL REFERENCES proposals (id) ON DELETE CASCADE,
    created_at        TEXT NOT NULL,
    attempt           INTEGER NOT NULL,
    model             TEXT NOT NULL,
    prompt_version    TEXT NOT NULL,
    latency_s         REAL NOT NULL DEFAULT 0,
    tokens_in         INTEGER NOT NULL DEFAULT 0,
    tokens_out        INTEGER NOT NULL DEFAULT 0,
    input             TEXT NOT NULL,
    raw               TEXT NOT NULL DEFAULT '',
    error             TEXT,
    guardrail_ok      INTEGER,
    guardrail_issues  TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_proposal ON llm_calls (proposal_id);

-- Human decision on a proposal; at most one per proposal.
CREATE TABLE IF NOT EXISTS decisions (
    id              INTEGER PRIMARY KEY,
    proposal_id     INTEGER NOT NULL UNIQUE REFERENCES proposals (id),
    action          TEXT NOT NULL CHECK (action IN ('approve', 'adjust', 'reject')),
    cantidad_final  REAL NOT NULL CHECK (cantidad_final >= 0),
    comentario      TEXT NOT NULL DEFAULT '',
    user            TEXT NOT NULL,
    decided_at      TEXT NOT NULL
);

-- Append-only audit trail of every state change.
CREATE TABLE IF NOT EXISTS audit_log (
    id         INTEGER PRIMARY KEY,
    at         TEXT NOT NULL,
    user       TEXT NOT NULL,
    action     TEXT NOT NULL,
    entity     TEXT NOT NULL,
    entity_id  TEXT,
    detail     TEXT NOT NULL DEFAULT '{}'
);

CREATE TRIGGER IF NOT EXISTS audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is not allowed');
END;

CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is not allowed');
END;
