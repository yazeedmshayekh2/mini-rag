from enum import Enum


class DatabaseBackend(str, Enum):
    MONGO = "mongo"
    # POSTGRES = "POSTGRES"   ← Phase B adds one line here
