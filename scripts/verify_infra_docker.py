"""TASK-01: Verify Docker Compose services (PostgreSQL 16 ACID, Qdrant, Redis, Kafka KRaft Persistence).

Supports On-Demand Docker Policy:
- Checks `docker compose config --quiet`.
- Checks whether the Docker daemon is reachable (`docker info`). If Docker Desktop is off,
  records `BLOCKED_DOCKER_DAEMON_OFF` into `reports/tables/infra_verification.json` without failing static validation.
- When Docker daemon is active, runs live checks on PostgreSQL 16 (4 ACID tables + ROLLBACK test),
  Qdrant (/collections 200 OK), Redis (PING + SET/GET/DEL + `record_session_event_idempotent`),
  and Kafka KRaft persistence (`produce -> force-recreate kafka -> consume`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.request
import uuid

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.streaming.s1_stream_processor import record_session_event_idempotent
from src.streaming.event_simulator import build_fashion_event, serialize_event_json
from src.utils.config import get_model_config, get_paths_config

REQUIRED_POSTGRES_TABLES = ("app_users", "app_cart_items", "app_orders", "app_order_items")


def _run_cmd(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def check_compose_config() -> dict[str, Any]:
    """Validate `docker-compose.yml` syntax via `docker compose config --quiet`."""
    t0 = time.perf_counter()
    proc = _run_cmd(["docker", "compose", "config", "--quiet"], timeout=30)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "latency_ms": ms,
    }


def check_docker_daemon() -> dict[str, Any]:
    """Check whether Docker daemon is reachable."""
    t0 = time.perf_counter()
    proc = _run_cmd(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=15)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode == 0:
        return {
            "running": True,
            "server_version": proc.stdout.strip(),
            "latency_ms": ms,
        }
    return {
        "running": False,
        "error": (proc.stderr or proc.stdout).strip(),
        "latency_ms": ms,
    }


def verify_postgres_acid() -> dict[str, Any]:
    """Verify PostgreSQL 16 has all 4 ACID tables and passes an atomic ROLLBACK check."""
    import psycopg

    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = int(os.environ.get("POSTGRES_PORT", "5432"))
    db = os.environ.get("POSTGRES_DB", "fashion_app")
    user = os.environ.get("POSTGRES_USER", "fashion_user")
    password = os.environ.get("POSTGRES_PASSWORD", "fashion_pass")

    t0 = time.perf_counter()
    deadline = time.time() + 60.0
    last_err = ""
    while time.time() < deadline:
        try:
            with psycopg.connect(
                host=host, port=port, dbname=db, user=user, password=password, connect_timeout=5
            ) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'public';"
                    )
                    existing = {row[0] for row in cur.fetchall()}
                    missing = [t for t in REQUIRED_POSTGRES_TABLES if t not in existing]
                    if missing:
                        raise RuntimeError(f"Missing PostgreSQL tables: {missing}")

                    test_uid = str(uuid.uuid4())
                    test_uname = f"infra_probe_{test_uid[:8]}"
                    test_cid = f"demo_infra_{test_uid[:12]}"

                    # ACID ROLLBACK check (psycopg v3 manages transaction state via conn.rollback())
                    conn.rollback()
                    cur.execute(
                        "INSERT INTO app_users (user_id, username, password_hash, customer_id, age, age_bucket) "
                        "VALUES (%s, %s, %s, %s, %s, %s);",
                        (test_uid, test_uname, "probe_hash", test_cid, 25, "23-30"),
                    )
                    cur.execute("SELECT COUNT(*) FROM app_users WHERE user_id = %s;", (test_uid,))
                    inside_cnt = int(cur.fetchone()[0])
                    conn.rollback()

                    cur.execute("SELECT COUNT(*) FROM app_users WHERE user_id = %s;", (test_uid,))
                    after_cnt = int(cur.fetchone()[0])
                    if inside_cnt != 1 or after_cnt != 0:
                        raise RuntimeError(
                            f"ACID rollback check failed: inside={inside_cnt}, after={after_cnt}"
                        )
                    return {
                        "status": "PASS",
                        "tables_verified": list(REQUIRED_POSTGRES_TABLES),
                        "acid_rollback_verified": True,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0)

    return {"status": "FAIL", "error": last_err, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def verify_qdrant() -> dict[str, Any]:
    """Verify Qdrant REST API `/collections` returns 200 OK."""
    host = os.environ.get("QDRANT_HOST", "localhost")
    port = int(os.environ.get("QDRANT_PORT", "6333"))
    t0 = time.perf_counter()
    deadline = time.time() + 45.0
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/", timeout=5) as resp_root:
                root_data = json.loads(resp_root.read().decode("utf-8"))
            with urllib.request.urlopen(f"http://{host}:{port}/collections", timeout=5) as resp_col:
                if resp_col.status != 200:
                    raise RuntimeError(f"Unexpected status {resp_col.status}")
                col_data = json.loads(resp_col.read().decode("utf-8"))
            return {
                "status": "PASS",
                "version": root_data.get("version"),
                "collections": col_data.get("result", {}).get("collections", []),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0)
    return {"status": "FAIL", "error": last_err, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def verify_redis() -> dict[str, Any]:
    """Verify Redis PING, SET/GET/DEL, and idempotent session event deduplication."""
    import redis

    host = os.environ.get("REDIS_HOST", "localhost")
    port = int(os.environ.get("REDIS_PORT", "6379"))
    db = int(os.environ.get("REDIS_DB", "0"))
    t0 = time.perf_counter()
    client = redis.Redis(host=host, port=port, db=db, decode_responses=True, socket_timeout=5)
    try:
        if not client.ping():
            raise RuntimeError("Redis PING returned False")
        probe_key = f"infra:probe:{uuid.uuid4()}"
        client.set(probe_key, "ok", ex=60)
        val = client.get(probe_key)
        client.delete(probe_key)
        if val != "ok":
            raise RuntimeError(f"Redis SET/GET mismatch: {val!r}")

        ev_id = str(uuid.uuid4())
        cust_id = "demo_infra_redis"
        first = record_session_event_idempotent(client, ev_id, cust_id, "0108775015")
        second = record_session_event_idempotent(client, ev_id, cust_id, "0108775015")
        recent_items = client.lrange(f"user:{cust_id}:recent", 0, -1)
        client.delete(f"event:seen:{ev_id}", f"user:{cust_id}:recent")

        if not (first is True and second is False and recent_items == ["0108775015"]):
            raise RuntimeError(
                f"Idempotency check failed: first={first}, second={second}, items={recent_items}"
            )
        return {
            "status": "PASS",
            "ping": True,
            "idempotent_session_verified": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {"status": "FAIL", "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def verify_kafka_persistence() -> dict[str, Any]:
    """Produce a FashionEvent, recreate Kafka container, and verify message persistence (Finding A07)."""
    from kafka import KafkaConsumer, KafkaProducer

    bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    topic = "infra-persistence-check"
    t0 = time.perf_counter()

    ev = build_fashion_event(
        customer_id="demo_infra_kafka",
        article_id="0108775015",
        event_type="click",
        source="ui",
    )
    payload = serialize_event_json(ev)

    # 1. Wait for broker & produce
    deadline = time.time() + 60.0
    produced = False
    last_err = ""
    while time.time() < deadline and not produced:
        try:
            producer = KafkaProducer(
                bootstrap_servers=bootstrap,
                key_serializer=lambda k: k.encode("utf-8"),
                request_timeout_ms=10000,
            )
            fut = producer.send(topic, key=ev.customer_id, value=payload)
            fut.get(timeout=15)
            producer.flush()
            producer.close()
            produced = True
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0)

    if not produced:
        return {"status": "FAIL", "stage": "produce", "error": last_err}

    # 2. Force-recreate Kafka container to verify volume persistence
    recreate_proc = _run_cmd(["docker", "compose", "up", "-d", "--force-recreate", "kafka"], timeout=120)
    if recreate_proc.returncode != 0:
        return {
            "status": "FAIL",
            "stage": "recreate",
            "error": recreate_proc.stderr.strip(),
        }

    # 3. Consume from earliest and find exact event_id
    deadline = time.time() + 60.0
    found = False
    while time.time() < deadline and not found:
        try:
            consumer = KafkaConsumer(
                topic,
                bootstrap_servers=bootstrap,
                auto_offset_reset="earliest",
                enable_auto_commit=False,
                group_id=f"infra-verify-{uuid.uuid4()}",
                consumer_timeout_ms=5000,
            )
            for msg in consumer:
                data = json.loads(msg.value.decode("utf-8"))
                if data.get("event_id") == ev.event_id:
                    found = True
                    break
            consumer.close()
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0)

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not found:
        return {
            "status": "FAIL",
            "stage": "consume_after_recreate",
            "event_id": ev.event_id,
            "error": last_err or "Produced event_id was not recovered after Kafka recreate.",
            "latency_ms": ms,
        }

    return {
        "status": "PASS",
        "topic": topic,
        "event_id_persisted": ev.event_id,
        "recreate_verified": True,
        "latency_ms": ms,
    }


def run_infra_verification(
    stop_after: bool = True,
    strict_daemon: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Run static + live Docker verification and write `reports/tables/infra_verification.json`."""
    seed = int(get_model_config().get("seed", 42))
    paths = get_paths_config()
    out_path = Path(output_override) if output_override else Path(paths["reports"]["tables_dir"]) / "infra_verification.json"

    compose_res = check_compose_config()
    daemon_res = check_docker_daemon()

    report: dict[str, Any] = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "docker_compose_config": compose_res,
        "docker_daemon": daemon_res,
        "services": {},
        "overall_status": "PENDING",
    }

    if compose_res["status"] != "PASS":
        report["overall_status"] = "FAIL_COMPOSE_CONFIG"
    elif not daemon_res["running"]:
        report["overall_status"] = "BLOCKED_DOCKER_DAEMON_OFF"
    else:
        up_proc = _run_cmd(["docker", "compose", "up", "-d"], timeout=180)
        if up_proc.returncode != 0:
            report["overall_status"] = "FAIL_COMPOSE_UP"
            report["compose_up_error"] = up_proc.stderr.strip()
        else:
            report["services"]["postgres"] = verify_postgres_acid()
            report["services"]["qdrant"] = verify_qdrant()
            report["services"]["redis"] = verify_redis()
            report["services"]["kafka"] = verify_kafka_persistence()

            all_ok = all(s.get("status") == "PASS" for s in report["services"].values())
            report["overall_status"] = "PASS" if all_ok else "FAIL_SERVICE_CHECK"

            if stop_after:
                stop_proc = _run_cmd(["docker", "compose", "stop"], timeout=60)
                report["docker_stopped_after_verify"] = stop_proc.returncode == 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"[TASK-01] Infra verification finished: overall_status={report['overall_status']} -> {out_path}")
    if strict_daemon and report["overall_status"] != "PASS":
        raise SystemExit(1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Docker Compose infrastructure & persistence.")
    parser.add_argument("--no-stop", action="store_true", help="Keep Docker containers running after verification.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if Docker daemon is off or any check fails.")
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    args = parser.parse_args()
    run_infra_verification(
        stop_after=not args.no_stop,
        strict_daemon=args.strict,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
