"""Создать таблицы или обновить базу из первых версий сервиса."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    schema = sa.inspect(op.get_bind())
    if not schema.has_table("users"):
        op.create_table(
            "users",
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("username", sa.String, nullable=False, unique=True),
            sa.Column("password_hash", sa.String, nullable=False),
        )

    model = sa.Column("model", sa.String, nullable=False, server_default="tfidf")
    if schema.has_table("predictions"):
        # До появления Laya все сохранённые прогнозы делались через TF-IDF.
        if "model" not in {col["name"] for col in schema.get_columns("predictions")}:
            op.add_column("predictions", model)
    else:
        op.create_table(
            "predictions",
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id"), nullable=False),
            sa.Column("ticker", sa.String, nullable=False),
            model,
            sa.Column("headlines", sa.JSON, nullable=False),
            sa.Column("probability_up", sa.Float, nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
        )
        op.create_index("ix_predictions_user_id", "predictions", ["user_id"])


def downgrade() -> None:
    op.drop_table("predictions")
    op.drop_table("users")
