
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


# Proje ana dizinindeki .env dosyasını yükle
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# Veritabanı bağlantı ayarları
DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
}


def get_connection():
    """PostgreSQL veritabanına bağlantı oluşturur."""

    eksik_ayarlar = [
        key for key, value in DB_CONFIG.items()
        if not value
    ]

    if eksik_ayarlar:
        raise ValueError(
            f"Eksik veritabanı ayarları: {eksik_ayarlar}"
        )

    return psycopg.connect(**DB_CONFIG)