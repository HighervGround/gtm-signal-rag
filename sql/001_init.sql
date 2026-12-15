create extension if not exists vector;

create table if not exists documents (
    id          bigserial primary key,
    town        text not null,
    state       text,
    meeting_date date not null,
    source_url  text,
    filename    text not null,
    created_at  timestamptz not null default now(),
    unique (town, meeting_date, filename)
);

-- 384 dims = local FastEmbed BAAI/bge-small-en-v1.5
create table if not exists chunks (
    id          bigserial primary key,
    document_id bigint not null references documents(id) on delete cascade,
    chunk_index int not null,
    page        int,
    content     text not null,
    signal_tags text[] not null default '{}',
    embedding   vector(384),
    unique (document_id, chunk_index)
);

create index if not exists chunks_embedding_idx
    on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_tags_idx on chunks using gin (signal_tags);
