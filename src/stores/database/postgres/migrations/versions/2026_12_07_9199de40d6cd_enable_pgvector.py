"""enable pgvector

Revision ID: 9199de40d6cd
Revises: cb50cf7ca5f2
Create Date: 2026-12-07 14:52:12.852761

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "9199de40d6cd"
down_revision: Union[str, Sequence[str], None] = "cb50cf7ca5f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP EXTENSION IF EXISTS vector")
