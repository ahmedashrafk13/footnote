-- Permissions live in the database, not in application code. Every read path (keyword,
-- vector, document view) runs as footnote_app, which cannot bypass the policies below, so
-- a forgotten WHERE clause returns nothing instead of returning somebody else's document.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS groups (
    id   int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS users (
    id        text PRIMARY KEY,
    name      text NOT NULL,
    is_editor boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS memberships (
    user_id  text NOT NULL REFERENCES users ON DELETE CASCADE,
    group_id int  NOT NULL REFERENCES groups ON DELETE CASCADE,
    PRIMARY KEY (user_id, group_id)
);

CREATE TABLE IF NOT EXISTS documents (
    id           text PRIMARY KEY,
    title        text NOT NULL,
    url          text NOT NULL DEFAULT '',
    acl          int[] NOT NULL,
    content_hash text NOT NULL,
    version      int NOT NULL DEFAULT 1,
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    ordinal     int NOT NULL,
    heading     text NOT NULL,
    body        text NOT NULL,
    body_hash   text NOT NULL,
    n_terms     int NOT NULL,
    acl         int[] NOT NULL,
    embedding   vector(384) NOT NULL,
    UNIQUE (document_id, ordinal) DEFERRABLE INITIALLY DEFERRED
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

-- Inverted index for BM25. Postgres full-text ranking has no document-frequency term, so
-- it cannot tell a rare word from a common one; evals/ measures what that costs.
CREATE TABLE IF NOT EXISTS postings (
    lexeme   text   NOT NULL,
    chunk_id bigint NOT NULL REFERENCES chunks ON DELETE CASCADE,
    tf       int    NOT NULL,
    PRIMARY KEY (lexeme, chunk_id)
);
CREATE INDEX IF NOT EXISTS postings_chunk ON postings (chunk_id);

-- The chunk copy of the ACL lets the vector scan filter without a join. This trigger is
-- the only writer of that copy, and it runs inside the statement that changes the
-- document, so there is no moment at which the two disagree.
CREATE OR REPLACE FUNCTION propagate_acl() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE chunks SET acl = NEW.acl WHERE document_id = NEW.id AND acl IS DISTINCT FROM NEW.acl;
    RETURN NULL;
END $$;
CREATE OR REPLACE TRIGGER documents_acl AFTER UPDATE OF acl ON documents
    FOR EACH ROW EXECUTE FUNCTION propagate_acl();

CREATE OR REPLACE FUNCTION inherit_acl() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    SELECT acl INTO STRICT NEW.acl FROM documents WHERE id = NEW.document_id;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER chunks_acl BEFORE INSERT ON chunks
    FOR EACH ROW EXECUTE FUNCTION inherit_acl();

-- SECURITY DEFINER so the app role can learn the caller's own groups without being able
-- to read the membership table.
CREATE OR REPLACE FUNCTION caller_groups() RETURNS int[]
    LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public, pg_temp AS $$
    SELECT coalesce(array_agg(group_id), '{}') FROM memberships
    WHERE user_id = current_setting('footnote.user_id', true)
$$;

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE chunks    ENABLE ROW LEVEL SECURITY;
ALTER TABLE postings  ENABLE ROW LEVEL SECURITY;

-- The scalar subquery makes Postgres evaluate caller_groups() once per query, not per row.
DROP POLICY IF EXISTS read_documents ON documents;
CREATE POLICY read_documents ON documents FOR SELECT USING (acl && (SELECT caller_groups()));
DROP POLICY IF EXISTS read_chunks ON chunks;
CREATE POLICY read_chunks ON chunks FOR SELECT USING (acl && (SELECT caller_groups()));
DROP POLICY IF EXISTS read_postings ON postings;
-- IN, not EXISTS: the planner cannot estimate how many rows an ACL lets through and guesses
-- very few. With EXISTS it then checks postings one index lookup at a time; IN is hashed
-- once per query, which made keyword search about four times faster.
CREATE POLICY read_postings ON postings FOR SELECT
    USING (chunk_id IN (SELECT id FROM chunks));

DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'footnote_app') THEN
        CREATE ROLE footnote_app NOLOGIN NOBYPASSRLS;
    END IF;
END $$;
GRANT USAGE ON SCHEMA public TO footnote_app;
GRANT SELECT ON documents, chunks, postings TO footnote_app;
REVOKE ALL ON FUNCTION caller_groups() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION caller_groups() TO footnote_app;
