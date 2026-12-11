import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
import pegasus_table


def test_table_puts_the_policy_first_and_names_every_method(tmp_path):
    for m, burned in (("dijkstra", 46.0), ("policy", 40.0), ("boids", 70.0)):
        (tmp_path / f"pegasus_{m}.json").write_text(json.dumps({"method": m, "seed": 0, "burned": burned}))
    rows = pegasus_table.write(str(tmp_path))
    assert [r["method"] for r in rows] == ["policy", "dijkstra", "boids"]
    text = (tmp_path / "pegasus_comparison.md").read_text()
    assert "Learned MAPPO policy" in text and "Reynolds boids" in text and "| 46 |" in text
    assert (tmp_path / "pegasus_comparison.csv").read_text().count("\n") == 4
