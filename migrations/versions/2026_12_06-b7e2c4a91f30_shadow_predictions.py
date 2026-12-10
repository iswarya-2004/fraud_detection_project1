"""shadow predictions

Revision ID: b7e2c4a91f30
Revises: 5d75d1301b09
Create Date: 2026-12-06 21:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b7e2c4a91f30"
down_revision: str | Sequence[str] | None = "5d75d1301b09"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_KINDS = "kind IN ('drift', 'performance')"
NEW_KINDS = "kind IN ('drift', 'performance', 'shadow')"


def upgrade() -> None:
    """Phase 10. "Expand" only: three NULLABLE columns and a WIDER check constraint.

    The Phase 9 API image never writes the new columns and never writes kind='shadow',
    so it keeps working against this schema (safe code rollback). Nullable columns
    without a default are metadata-only in PostgreSQL (no rewrite of `predictions`).
    """
    op.add_column("predictions", sa.Column("shadow_model_version", sa.Text(), nullable=True))
    op.add_column("predictions", sa.Column("shadow_score", sa.Float(), nullable=True))
    op.add_column("predictions", sa.Column("shadow_decision", sa.Text(), nullable=True))
    # batch mode: SQLite cannot alter a constraint in place, so Alembic copies the table
    # there; PostgreSQL gets a plain DROP/ADD CONSTRAINT (the table has a few rows a week).
    with op.batch_alter_table("monitoring_reports") as batch:
        batch.drop_constraint("ck_monitoring_reports_kind", type_="check")
        batch.create_check_constraint("ck_monitoring_reports_kind", NEW_KINDS)


def downgrade() -> None:
    # The narrower constraint would reject existing shadow reports: remove them first.
    op.execute("DELETE FROM monitoring_reports WHERE kind = 'shadow'")
    with op.batch_alter_table("monitoring_reports") as batch:
        batch.drop_constraint("ck_monitoring_reports_kind", type_="check")
        batch.create_check_constraint("ck_monitoring_reports_kind", OLD_KINDS)
    op.drop_column("predictions", "shadow_decision")
    op.drop_column("predictions", "shadow_score")
    op.drop_column("predictions", "shadow_model_version")
