"""covering index for velocity query

Revision ID: 673015e553e7
Revises: 9995cdcb8fc2
Create Date: 2026-12-01 19:46:18.143238

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "673015e553e7"
down_revision: str | Sequence[str] | None = "9995cdcb8fc2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Replace the (card, time) index with one that also carries `amount`.

    The velocity query's summary part (count/sum/max per card) then reads only the
    index ("Index Only Scan") instead of ~4,000 scattered table pages for a busy card.
    """
    op.create_index(
        "ix_transactions_card_time_amount",
        "transactions",
        ["cc_num_hash", "trans_time"],
        postgresql_include=["amount"],
    )
    op.drop_index("ix_transactions_card_time", table_name="transactions")


def downgrade() -> None:
    """Restore the original index."""
    op.create_index("ix_transactions_card_time", "transactions", ["cc_num_hash", "trans_time"])
    op.drop_index("ix_transactions_card_time_amount", table_name="transactions")
