"""Allow approved model registrations to carry bounded inference settings."""

from alembic import op
import sqlalchemy as sa

revision = "0003_model_inference"
down_revision = "0002_regression_suites"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("registered_models", sa.Column("inference", sa.JSON(), nullable=False, server_default="{}"))


def downgrade():
    op.drop_column("registered_models", "inference")
