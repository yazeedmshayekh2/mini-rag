"""create vectors schema

Revision ID: a5c9d8c12ff9
Revises: 9199de40d6cd
Create Date: 2026-12-08 08:36:41.021335

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "a5c9d8c12ff9"
down_revision: Union[str, Sequence[str], None] = "9199de40d6cd"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE SCHEMA IF NOT EXISTS vectors")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP SCHEMA IF EXISTS vectors CASCADE")
