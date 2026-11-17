"""SparkSession factory configured for Delta Lake 3.2, Adaptive Query Execution (AQE), and 16GB WSL2 RAM."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from src.utils.config import get_spark_config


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

    # 4. Configure JAVA_HOME if not set or invalid
    java_home = os.environ.get("JAVA_HOME")
    java_candidates = [
        Path(java_home) if java_home else None,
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


def build_spark_session(app_name: str | None = None, include_kafka: bool = False) -> Any:
    """Create a configured SparkSession with Delta Lake extensions and memory limits."""
    _configure_environment()
    from pyspark.sql import SparkSession

    cfg = get_spark_config()
    builder = (
        SparkSession.builder.appName(app_name or cfg["app_name"])
        .master(cfg["master"])
        .config("spark.driver.memory", cfg["driver_memory"])
        .config("spark.executor.memory", cfg["executor_memory"])
        .config("spark.driver.maxResultSize", cfg["max_result_size"])
    )

    packages = list(cfg.get("jars_packages", []))
    if not include_kafka:
        packages = [p for p in packages if "kafka" not in p]
    if packages:
        builder = builder.config("spark.jars.packages", ",".join(packages))

    for k, v in cfg.get("spark_conf", {}).items():
        builder = builder.config(k, v)

    return builder.getOrCreate()
