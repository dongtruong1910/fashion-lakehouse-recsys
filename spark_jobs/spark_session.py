"""SparkSession factory configured for Delta Lake 3.2, AQE, Kafka Streaming, and PostgreSQL JDBC."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
from typing import Any

from src.utils.config import get_spark_config

DEFAULT_POSTGRES_JDBC_PACKAGE = "org.postgresql:postgresql:42.7.4"


def _configure_environment() -> None:
    """Ensure JAVA_HOME, HADOOP_HOME, SPARK_HOME, and PYSPARK_PYTHON are properly configured."""
    repo_root = Path(__file__).resolve().parent.parent

    # 1. Configure SPARK_HOME explicitly to avoid find-spark-home.cmd space-in-path issues on Windows
    try:
        import pyspark

        if "SPARK_HOME" not in os.environ:
            os.environ["SPARK_HOME"] = str(Path(pyspark.__file__).parent)
    except Exception:
        pass

    # 2. Configure PYSPARK_PYTHON to use the current virtualenv Python
    if "PYSPARK_PYTHON" not in os.environ:
        os.environ["PYSPARK_PYTHON"] = sys.executable
    if "PYSPARK_DRIVER_PYTHON" not in os.environ:
        os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    # 3. Configure HADOOP_HOME if winutils directory exists
    hadoop_dir = repo_root / "hadoop"
    if hadoop_dir.exists() and "HADOOP_HOME" not in os.environ:
        os.environ["HADOOP_HOME"] = str(hadoop_dir)
        hadoop_bin = str(hadoop_dir / "bin")
        if hadoop_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = hadoop_bin + os.pathsep + os.environ.get("PATH", "")

    # 4. Configure JAVA_HOME if not set or invalid (supports Windows, Linux, macOS)
    java_home = os.environ.get("JAVA_HOME")
    which_java = shutil.which("java")
    which_java_home = Path(which_java).resolve().parent.parent if which_java else None

    java_candidates = [
        Path(java_home) if java_home else None,
        which_java_home,
        Path(r"C:\DevTools\Java\jdk-17"),
        Path(r"C:\Program Files\Eclipse Adoptium\jdk-17"),
        Path(r"C:\Program Files\Java\jdk-17"),
        Path(r"D:\G\Learning Tools\JDK and Eclipse IDE\JDK"),
        Path(r"C:\Program Files\Java\jdk-11"),
        Path(r"C:\Program Files\Eclipse Adoptium\jdk-11"),
    ]
    for candidate in java_candidates:
        if candidate and candidate.exists():
            java_exe = candidate / "bin" / ("java.exe" if sys.platform == "win32" else "java")
            if java_exe.exists():
                os.environ["JAVA_HOME"] = str(candidate)
                java_bin = str(candidate / "bin")
                if java_bin not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = java_bin + os.pathsep + os.environ.get("PATH", "")
                break


def resolve_spark_session_options(
    app_name: str | None = None,
    include_kafka: bool = False,
    include_jdbc: bool = False,
    driver_memory: str | None = None,
    extra_conf: dict[str, str] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve effective SparkSession builder options without starting a JVM (unit-testable)."""
    spark_cfg = cfg if cfg is not None else get_spark_config()

    env_driver_mem = os.environ.get("SPARK_DRIVER_MEMORY", "").strip()
    effective_driver_mem = (
        driver_memory.strip()
        if isinstance(driver_memory, str) and driver_memory.strip()
        else (env_driver_mem if env_driver_mem else str(spark_cfg["driver_memory"]))
    )
    effective_executor_mem = (
        effective_driver_mem
        if (driver_memory or env_driver_mem)
        else str(spark_cfg["executor_memory"])
    )

    packages = list(spark_cfg.get("jars_packages", []))
    if not include_kafka:
        packages = [p for p in packages if "kafka" not in p]
    if include_jdbc:
        jdbc_pkg = str(spark_cfg.get("jdbc_package", DEFAULT_POSTGRES_JDBC_PACKAGE)).strip()
        if jdbc_pkg and jdbc_pkg not in packages:
            packages.append(jdbc_pkg)
    if os.environ.get("SPARK_USE_PREBUNDLED_JARS", "").strip() == "1":
        packages = []

    merged_conf: dict[str, str] = {
        str(k): str(v) for k, v in spark_cfg.get("spark_conf", {}).items()
    }
    if extra_conf:
        for k, v in extra_conf.items():
            merged_conf[str(k)] = str(v)

    return {
        "app_name": app_name or str(spark_cfg["app_name"]),
        "master": str(spark_cfg["master"]),
        "driver_memory": effective_driver_mem,
        "executor_memory": effective_executor_mem,
        "max_result_size": str(spark_cfg["max_result_size"]),
        "packages": packages,
        "spark_conf": merged_conf,
    }


def build_spark_session(
    app_name: str | None = None,
    include_kafka: bool = False,
    include_jdbc: bool = False,
    driver_memory: str | None = None,
    extra_conf: dict[str, str] | None = None,
) -> Any:
    """Create a configured SparkSession with Delta Lake extensions and memory limits.

    Backwards-compatible with existing `build_spark_session(app_name, include_kafka)` callers.
    """
    _configure_environment()
    from pyspark.sql import SparkSession

    opts = resolve_spark_session_options(
        app_name=app_name,
        include_kafka=include_kafka,
        include_jdbc=include_jdbc,
        driver_memory=driver_memory,
        extra_conf=extra_conf,
    )

    builder = (
        SparkSession.builder.appName(opts["app_name"])
        .master(opts["master"])
        .config("spark.driver.memory", opts["driver_memory"])
        .config("spark.executor.memory", opts["executor_memory"])
        .config("spark.driver.maxResultSize", opts["max_result_size"])
    )

    if opts["packages"]:
        builder = builder.config("spark.jars.packages", ",".join(opts["packages"]))

    for k, v in opts["spark_conf"].items():
        builder = builder.config(k, v)

    return builder.getOrCreate()
