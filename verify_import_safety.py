
"""
DriveSense V1
Historical Import Safety Tests

Tests:
    1. Conflicting filename rejection
    2. Transaction rollback after database writes
    3. Database integrity after failed imports

All destructive testing uses temporary database copies.
"""

import copy
import hashlib
import shutil
import sqlite3
import tempfile

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import database
import import_recordings as importer

from historical_storage import (
    get_historical_statistics,
    verify_historical_integrity,
)


BASE_DIR = Path(__file__).resolve().parent
IMPORT_DIRECTORY = BASE_DIR / "sd_imports"


def require(condition, message):
    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def backup_database(source, destination):
    with closing(sqlite3.connect(source)) as original:
        with closing(sqlite3.connect(destination)) as backup:
            original.backup(backup)


def database_snapshot():
    """
    Capture logical database contents.

    Unlike hashing the SQLite file directly, this compares
    database contents rather than internal file layout.
    """

    with closing(database.connect_database()) as connection:
        connection.execute("BEGIN")

        dump = "\n".join(connection.iterdump())

        return hashlib.sha256(
            dump.encode("utf-8")
        ).hexdigest()


def check_integrity():
    result = verify_historical_integrity()

    require(
        result["integrity"] == ["ok"],
        "SQLite integrity check passed",
    )

    require(
        not result["foreign_key_errors"],
        "No foreign key violations",
    )


def test_filename_conflict(directory, results):

    print("\n" + "=" * 60)
    print("TEST 1: CONFLICTING FILENAME")
    print("=" * 60)

    before = database_snapshot()

    candidate = copy.deepcopy(
        next(
            result
            for result in results
            if result["prefix"] in ("SIM", "EMU")
            and result["records"]
        )
    )

    original_hash = candidate["sha256"]

    candidate["sha256"] = hashlib.sha256(
        (original_hash + "-modified").encode("utf-8")
    ).hexdigest()

    rejected = False

    try:
        importer.import_recordings(
            directory,
            [candidate],
        )

    except (ValueError, RuntimeError, sqlite3.Error) as error:
        rejected = True
        print(f"Expected rejection: {error}")

    require(
        rejected,
        "Conflicting filename was rejected",
    )

    require(
        database_snapshot() == before,
        "Database unchanged after filename conflict",
    )

    check_integrity()


def test_transaction_rollback(directory, results):

    print("\n" + "=" * 60)
    print("TEST 2: TRANSACTION ROLLBACK")
    print("=" * 60)

    before = database_snapshot()
    statistics_before = get_historical_statistics()

    candidate = copy.deepcopy(
        next(
            result
            for result in results
            if result["prefix"] == "EMU"
            and result["records"]
        )
    )

    # Create a unique test recording identity.
    # Only the in-memory import candidate is modified.

    candidate["filename"] = "EMU_99999.csv"
    candidate["file_id"] = 99999

    candidate["sha256"] = hashlib.sha256(
        b"drivesense-rollback-test-recording"
    ).hexdigest()

    for record in candidate["records"]:
        record["firmware_session_id"] = 99999

    injection = {
        "executed": False,
        "writes_observed": False,
    }

    original_insert = importer.insert_telemetry

    def failing_insert(*args, **kwargs):

        # Allow the real importer to write telemetry
        # before deliberately raising an exception.

        result = original_insert(*args, **kwargs)

        injection["executed"] = True

        connection = (
            args[0] if args
            else kwargs.get("connection")
        )

        if connection is not None:
            injection["writes_observed"] = (
                connection.in_transaction
                and connection.total_changes > 0
            )

        raise RuntimeError(
            "Intentional rollback test failure"
        )

    rejected = False

    with patch.object(
        importer,
        "insert_telemetry",
        side_effect=failing_insert,
    ):

        try:
            importer.import_recordings(
                directory,
                [candidate],
            )

        except RuntimeError as error:

            if "Intentional rollback test failure" not in str(error):
                raise

            rejected = True

            print(f"Expected failure: {error}")

    require(
        injection["executed"],
        "Failure injected after telemetry insertion",
    )

    require(
        injection["writes_observed"],
        "Database writes observed inside transaction",
    )

    require(
        rejected,
        "Injected import failure propagated",
    )

    require(
        database_snapshot() == before,
        "Complete database rollback verified",
    )

    require(
        get_historical_statistics() == statistics_before,
        "All historical record counts unchanged",
    )

    with closing(database.connect_database()) as connection:

        count = connection.execute(
            """
            SELECT COUNT(*)
            FROM historical_import_files
            WHERE filename = ?
            """,
            ("EMU_99999.csv",),
        ).fetchone()[0]

    require(
        count == 0,
        "Failed recording registration was rolled back",
    )

    check_integrity()


def main():

    print("=" * 60)
    print("DRIVESENSE V1 - HISTORICAL IMPORT SAFETY")
    print("=" * 60)

    production_db = Path(database.DB_PATH).resolve()

    if not production_db.is_file():
        raise FileNotFoundError(production_db)

    if not IMPORT_DIRECTORY.is_dir():
        raise FileNotFoundError(IMPORT_DIRECTORY)

    print(f"Production database: {production_db}")
    print("Creating isolated test environment...")

    with tempfile.TemporaryDirectory(
        prefix="drivesense_safety_"
    ) as temporary:

        root = Path(temporary)

        test_db = root / "test_drivesense.db"
        test_imports = root / "sd_imports"

        backup_database(production_db, test_db)

        shutil.copytree(
            IMPORT_DIRECTORY,
            test_imports,
        )

        require(
            test_db.resolve() != production_db,
            "Test database is separate from production",
        )

        # Redirect database connections in this process.
        # The running FastAPI server is unaffected.

        with patch.object(database, "DB_PATH", test_db):

            results = importer.load_recordings(
                test_imports
            )

            require(
                bool(results),
                "Temporary recordings loaded",
            )

            initial_snapshot = database_snapshot()

            test_filename_conflict(
                test_imports,
                results,
            )

            test_transaction_rollback(
                test_imports,
                results,
            )

            require(
                database_snapshot() == initial_snapshot,
                "Final database matches initial snapshot",
            )

        print("\nTemporary test environment cleaned up.")

    print("\n" + "=" * 60)
    print("ALL IMPORT SAFETY TESTS PASSED")
    print("Production database writes: NONE")
    print("Original recording modifications: NONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
