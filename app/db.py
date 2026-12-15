import psycopg

from app.config import settings


def connect() -> psycopg.Connection:
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg.connect(settings.database_url, connect_timeout=5)


def check_db() -> dict:
    with connect() as conn:
        row = conn.execute(
            "select extversion from pg_extension where extname = 'vector'"
        ).fetchone()
    return {"pgvector": row[0] if row else None}
