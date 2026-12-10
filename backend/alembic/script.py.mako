"""Alembic script template.

Customizes the header of generated migration files.
"""

${message}

${imports}

def upgrade() -> None:
    ${upgrades if upgrades else "pass"}


def downgrade() -> None:
    ${downgrades if downgrades else "pass"}
