"""Add provider_accounts table

Revision ID: a1b2c3d4e5f6
Revises:
Create Date: 2026-06-05

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision = 'a1b2c3d4e5f6'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    inspector = inspect(conn)

    # Create provider_accounts table if not exists
    if not inspector.has_table('provider_accounts'):
        op.create_table('provider_accounts',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('name', sa.String(length=200), nullable=False),
            sa.Column('provider', sa.String(length=50), nullable=False),
            sa.Column('api_key', sa.Text(), nullable=False),
            sa.Column('project_id', sa.String(length=200), nullable=True),
            sa.Column('input_price_per_1m', sa.Float(), nullable=True),
            sa.Column('output_price_per_1m', sa.Float(), nullable=True),
            sa.Column('total_cost', sa.Float(), nullable=True),
            sa.Column('total_input_tokens', sa.BigInteger(), nullable=True),
            sa.Column('total_output_tokens', sa.BigInteger(), nullable=True),
            sa.Column('enabled', sa.Boolean(), nullable=True),
            sa.Column('created_at', sa.DateTime(), nullable=True),
            sa.Column('updated_at', sa.DateTime(), nullable=True),
            sa.PrimaryKeyConstraint('id')
        )


def downgrade():
    op.drop_table('provider_accounts')
