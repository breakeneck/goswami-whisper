"""Add format_stats JSON column to contents table

Revision ID: b7c8d9e0f1a2
Revises: a1b2c3d4e5f6
Create Date: 2026-08-07

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision = 'b7c8d9e0f1a2'
down_revision = 'a1b2c3d4e5f6'
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    inspector = inspect(conn)

    # Check if column already exists
    columns = [col['name'] for col in inspector.get_columns('contents')]
    if 'format_stats' not in columns:
        op.add_column('contents', sa.Column('format_stats', sa.JSON(), nullable=True))


def downgrade():
    op.drop_column('contents', 'format_stats')
