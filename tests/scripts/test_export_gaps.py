# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "export_gaps.py"
SPEC = importlib.util.spec_from_file_location("export_gaps", SCRIPT)
export_gaps = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = export_gaps
SPEC.loader.exec_module(export_gaps)

NAMES = ["sceFooOpen", "sceFooClose", "sceFooOpen2", "sceBarGetValue", "sceBarSetValue", "sceBazRun"]


def nid(name: str) -> str:
    return export_gaps.compute_nid(name)


def attribute(name: str, identifier: str | None = None, library: str = "libSceFoo") -> str:
    given = f'Nid = "{identifier}", ' if identifier else ""
    return (f'[SysAbiExport({given}ExportName = "{name}",\n    Target = Generation.Gen5, LibraryName = "{library}")]\n'
            f"public static int F(CpuContext ctx) => 0;\n")


class ExportGapsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "src").mkdir()
        self.names = self.root / "names.txt"
        self.names.write_text("\n".join(NAMES) + "\n", encoding="utf-8")

    def run_script(self, source: str, *arguments: str) -> list[list[str]]:
        (self.root / "src" / "Exports.cs").write_text(source, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--names", str(self.names), "--src", str(self.root / "src"), *arguments],
            capture_output=True, text=True, check=True)
        return [line.split("\t") for line in result.stdout.splitlines()[1:]]

    def test_the_other_half_of_a_pair_is_a_gap_until_it_is_exported(self):
        rows = self.run_script(attribute("sceFooOpen", nid("sceFooOpen")))
        self.assertEqual({("partner", "sceFooClose"), ("partner", "sceFooOpen2")}, {(row[0], row[2]) for row in rows})
        self.assertEqual("libSceFoo", rows[0][1])

        # The source generator hashes the name when the attribute has no id.
        rows = self.run_script(attribute("sceFooOpen") + attribute("sceFooClose") + attribute("sceFooOpen2"))
        self.assertEqual([], rows)

    def test_an_id_that_is_not_the_hash_of_the_name_is_a_mismatch(self):
        rows = self.run_script(attribute("sceBazRun", "AAAAAAAAAAA"))
        self.assertEqual([["mismatch", "sceBazRun", "AAAAAAAAAAA"]], [[row[0], row[2], row[3]] for row in rows])

    def test_imports_leave_out_exported_functions_and_the_modules_a_program_ships(self):
        def table(program: str, module: str, *imports: tuple[str, str]) -> str:
            path = self.root / f"{program}.{module}.tsv"
            lines = [f"0x0\t-\tabs64\t{nid(name)}\t{name}\t{library}\t{library}" for name, library in imports]
            path.write_text("#slot\tplt\treloc\tnid\tname\tlibrary\tmodule\n" + "\n".join(lines), encoding="utf-8")
            return str(path)

        tables = [
            table("game", "eboot", ("sceBazRun", "libSceBaz"), ("sceFooOpen", "libSceFoo"), ("sceBarGetValue", "libBar")),
            table("game", "LIBBAR"),
        ]
        rows = self.run_script(attribute("sceFooOpen"), "--imports", *tables)
        self.assertEqual([["import", "libSceBaz", "sceBazRun"]], [row[:3] for row in rows if row[0] == "import"])

    def test_calls_come_from_single_lines_and_from_the_totals_at_the_end(self):
        log = self.root / "game.log"
        log.write_text(
            f"[LOADER][WARN] Import#7 unresolved occurrence=3: nid={nid('sceBazRun')} name=sceBazRun ret=0x0\n"
            "[LOADER][WARN] Unresolved imports called in this run: 2. "
            f"sceBazRun ({nid('sceBazRun')}) x4210; ? (AAAAAAAAAAA) x1\n", encoding="utf-8")
        rows = self.run_script(attribute("sceFooOpen"), "--logs", str(log))
        self.assertEqual(
            {("sceBazRun", nid("sceBazRun"), "calls>=4210"), ("?", "AAAAAAAAAAA", "calls>=1")},
            {(row[2], row[3], row[5]) for row in rows if row[0] == "log"})

    def test_a_prefix_lists_every_catalogued_function_we_lack(self):
        rows = self.run_script(attribute("sceBarGetValue"), "--prefix", "sceBar")
        self.assertEqual([["partner", "sceBarSetValue"]], [[row[0], row[2]] for row in rows])


if __name__ == "__main__":
    unittest.main()
