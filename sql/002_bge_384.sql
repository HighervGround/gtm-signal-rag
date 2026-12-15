-- Migrate chunks.embedding from vector(1536) to vector(384) (FastEmbed bge-small).
-- Only runs when chunks is empty; otherwise aborts.
do $$
begin
    if exists (select 1 from chunks) then
        raise exception 'chunks is not empty; re-embed instead of altering the column';
    end if;
    drop index if exists chunks_embedding_idx;
    alter table chunks alter column embedding type vector(384);
    create index chunks_embedding_idx
        on chunks using hnsw (embedding vector_cosine_ops);
end $$;
