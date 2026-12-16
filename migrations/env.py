"""No credentials in alembic.ini. Use an injected connection for isolated tests."""

from alembic import context

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.tables import Base


def migrate(connection):
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


provided = context.config.attributes.get("connection")
if provided is not None:
    migrate(provided)
else:
    with engine(Settings()).connect() as connection:
        migrate(connection)
