"""Settings of the ops sidecar (environment variables with prefix ``OPS_``)."""

from __future__ import annotations

import socket
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class OpsSettings(BaseSettings):
    # hide_input_in_errors: a validation error must never print a SAS URL into the logs.
    model_config = SettingsConfigDict(env_prefix="OPS_", extra="ignore", hide_input_in_errors=True)

    db_path: Path = Path("/app/data/audit_events.db")
    state_dir: Path = Path("/app/ops-state")
    # Off-box stores: SAS URLs of the audit (audit/ + anchors/) and backup containers, or for local runs one
    # file:// root holding audit/ and backups/ subdirectories.
    audit_store_url: str | None = None
    backup_store_url: str | None = None
    store_dir: str | None = None
    # Redis snapshot (ACL user "backup": BGSAVE/INFO/PING only) and where the redis-data volume is mounted.
    redis_url: str | None = None
    redis_dump_dir: Path = Path("/redisdata")
    # E-mail alerts. The password is read from a Docker secret file, never from the environment.
    alert_to: str | None = None
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password_file: Path = Path("/run/secrets/ops_smtp_password")
    console_url: str | None = None
    production: bool = False
    instance: str = socket.gethostname()
    # Schedules (seconds).
    ship_every: float = 30.0
    anchor_every: float = 300.0
    alert_every: float = 60.0
    backup_every: float = 86400.0
    backup_retry: float = 900.0
    shutdown_backup_if_older: float = 3600.0

    @model_validator(mode="after")
    def _stores(self) -> "OpsSettings":
        if not self.store_dir and not (self.audit_store_url and self.backup_store_url):
            raise ValueError("configure the off-box store: OPS_AUDIT_STORE_URL and OPS_BACKUP_STORE_URL "
                             "(or OPS_STORE_DIR=file:///path for a local run)")
        return self

    def store_urls(self) -> tuple[str, str]:
        if self.store_dir:
            root = self.store_dir.rstrip("/")
            return f"{root}/audit", f"{root}/backups"
        return str(self.audit_store_url), str(self.backup_store_url)
