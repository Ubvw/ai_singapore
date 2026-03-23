from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils_db import write_mini_db


@pytest.fixture
def mini_db(tmp_path: Path) -> Path:
    write_mini_db(tmp_path, dim=8)
    return tmp_path


@pytest.fixture
def mini_db_and_query(tmp_path: Path) -> tuple[Path, np.ndarray]:
    q = write_mini_db(tmp_path, dim=8)
    return tmp_path, q
