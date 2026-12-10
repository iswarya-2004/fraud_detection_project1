"""monitoring reports and prediction features

Revision ID: 5d75d1301b09
Revises: 673015e553e7
Create Date: 2026-12-06 17:43:50.175795

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "5d75d1301b09"
down_revision: str | Sequence[str] | None = "673015e553e7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    """Phase 9. "Expand" only: a new table and a NULLABLE column.

    The previous API image never reads either, so rolling back the code after this
    migration is safe (docs/deployment.md, expand/contract). Adding a nullable column
    without a default is a metadata-only change in PostgreSQL: no table rewrite, no long
    lock on `predictions`.
    """
    op.create_table(
        "monitoring_reports",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("window_start", sa.DateTime(), nullable=False),
        sa.Column("window_end", sa.DateTime(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("summary", JSON_TYPE, nullable=False),
        sa.CheckConstraint("kind IN ('drift', 'performance')", name="ck_monitoring_reports_kind"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_monitoring_reports_kind_created", "monitoring_reports", ["kind", "created_at"]
    )
    op.add_column("predictions", sa.Column("features", JSON_TYPE, nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "features")
    op.drop_index("ix_monitoring_reports_kind_created", table_name="monitoring_reports")
    op.drop_table("monitoring_reports")
