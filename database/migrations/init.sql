CREATE TABLE IF NOT EXISTS research_sessions (
    session_id UUID PRIMARY KEY,
    query TEXT NOT NULL,
    status VARCHAR(20) DEFAULT 'running',
    agents_used TEXT[],
    retrieval_tiers INTEGER[],
    summary TEXT,
    key_findings TEXT[],
    created_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS citations (
    citation_id UUID PRIMARY KEY,
    session_id UUID REFERENCES research_sessions(session_id),
    doc_id TEXT,
    claim TEXT NOT NULL,
    source_url TEXT,
    trust_score FLOAT CHECK (trust_score BETWEEN 0 AND 1),
    is_hallucinated BOOLEAN DEFAULT FALSE,
    auditor_note TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id UUID REFERENCES research_sessions(session_id),
    total_claims INTEGER,
    verified_claims INTEGER,
    hallucinated_claims INTEGER,
    hallucination_rate FLOAT,
    overall_trust_score FLOAT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id UUID PRIMARY KEY,
    title TEXT DEFAULT 'New conversation',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS messages (
    message_id UUID PRIMARY KEY,
    conversation_id UUID REFERENCES conversations(conversation_id),
    role VARCHAR(16) NOT NULL,
    content TEXT NOT NULL,
    intent VARCHAR(32),
    session_id UUID,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_citations_session ON citations(session_id);
CREATE INDEX IF NOT EXISTS idx_audit_session ON audit_logs(session_id);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
