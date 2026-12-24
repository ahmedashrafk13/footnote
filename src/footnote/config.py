from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FOOTNOTE_", env_file=".env", extra="ignore")

    # Empty means "start the pip-installed Postgres in .localdb".
    database_url: str = ""
    # "extractive" needs no key: it answers with the best-matching sentences.
    model: str = "extractive"
    model_base_url: str = ""
    model_api_key: str = ""
    reasoning_effort: str = ""

    jwt_secret: str = ""
    # Lets the demo UI switch between seeded users. Never enable this on a real deployment.
    demo_logins: bool = False

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
