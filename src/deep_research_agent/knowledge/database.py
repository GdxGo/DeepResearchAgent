"""SQLAlchemy engines shared by local tools and async callers."""

from sqlalchemy import URL, create_engine
from sqlalchemy.ext.asyncio import create_async_engine

from deep_research_agent.config import Settings


def database_url(settings: Settings) -> URL:
    password = settings.kb_password.get_secret_value()
    if not password:
        raise ValueError("Set DRA_KB_PASSWORD in .env before starting the knowledge database.")
    return URL.create(
        "postgresql+psycopg",
        username=settings.kb_user,
        password=password,
        host=settings.kb_host,
        port=settings.kb_port,
        database=settings.kb_database,
    )


def engine(settings: Settings):
    return create_engine(
        database_url(settings),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )


def async_engine(settings: Settings):
    return create_async_engine(
        database_url(settings),
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )
