import json
from pathlib import Path

import pytest


@pytest.fixture
def bruker_fixture_path(tmp_path: Path) -> Path:
    capture = tmp_path / "bruker"
    capture.mkdir()
    (capture / "_FCube1.xml").write_text(
        """<pulseprogram path="demo.ppg" timeunit="0.001">
  <linemapping>
    <map ln="1" file="demo.ppg" line="7"/>
    <map ln="2" file="demo.ppg" line="8"/>
    <map ln="3" file="demo.ppg" line="9"/>
  </linemapping>
  <ev t="0" ln="1" nco="1" am="0" pw="10" sf="1"/>
  <ev t="4" ln="2" nco="1" am="25" pw="12" sf="1"/>
  <ev t="8" ln="3" nco="1" am="0" pw="10" sf="1"/>
</pulseprogram>
""",
        encoding="utf-8",
    )
    (capture / "_FCube2.xml").write_text(
        """<pulseprogram path="demo.ppg" timeunit="0.001">
  <ev t="4" ln="2" nco="1" tr="3"/>
  <ev t="8" ln="3" nco="1" wr="1"/>
</pulseprogram>
""",
        encoding="utf-8",
    )
    (capture / "_GCube.xml").write_text(
        """<pulseprogram timeunit="0.001">
  <ev t="0" g1="0" g2="0" g3="0" g4="0" g5="0"/>
  <ev t="4" g1="10" g2="-20" g3="30" g4="1" g5="5"/>
  <ev t="8" g1="0" g2="0" g3="0" g4="0" g5="0"/>
</pulseprogram>
""",
        encoding="utf-8",
    )
    return capture


@pytest.fixture
def nmrscopeb_fixture_path(tmp_path: Path) -> Path:
    data = {"time": [0, 4, 8], "gx": [0, 1, 0], "gy": [0, -2, 0], "gz": [0, 3, 0]}
    (tmp_path / "pulse_seq.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path
