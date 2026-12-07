from enum import Enum


class DatabaseBackend(str, Enum):
    MONGO = "MONGO"
    POSTGRES = "POSTGRES"
