# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

import contextlib
import importlib.util
import io
import pathlib
import struct
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/synth-guests/ps5-image.py"
SPEC = importlib.util.spec_from_file_location("ps5_image", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

USLEEP, CREATE, AGC_DRAW = "1jfXLRVzisc", "6UgtwV+0zb4", "Yw0jKSqop+E"
DYN_AT, STR_AT, SYM_AT, HASH_AT = 0x200, 0x400, 0x500, 0x600


def linked_image(import_names, placeholders, extra_slots=0):
    """A minimal image laid out the way lld links a guest: one PT_LOAD over the file, PT_DYNAMIC, .dynstr, .dynsym and
    a SysV .hash, with the placeholder entries prelink asks the linker for."""
    strings = bytearray(b"\0")
    offsets = {}

    def string(text):
        if text not in offsets:
            offsets[text] = len(strings)
            strings.extend(text.encode() + b"\0")
        return offsets[text]

    symbols = [bytes(24)]
    for name in import_names:
        symbols.append(struct.pack("<IBBHQQ", string(name), 0x12, 0, 0, 0, 0))
    entries = [(tag, string(name)) for tag, name in placeholders]
    entries += [(MODULE.DT_STRTAB, STR_AT), (MODULE.DT_STRSZ, 0), (MODULE.DT_SYMTAB, SYM_AT), (0x0B, 24),
                (MODULE.DT_RELA, 0x700), (0x08, 0), (0x09, 24), (MODULE.DT_JMPREL, 0x700),
                (MODULE.DT_PLTRELSZ, 24 * len(import_names)), (MODULE.DT_PLTREL, MODULE.DT_RELA),
                (MODULE.DT_HASH, HASH_AT)]
    entries[len(placeholders) + 1] = (MODULE.DT_STRSZ, len(strings))
    slots = len(entries) + 1 + extra_slots

    data = bytearray(0x800)
    data[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into("<HHIQQQIHHHHHH", data, 0x10, 3, 62, 1, 0, 0x40, 0, 0, 0x40, 0x38, 2, 64, 0, 0)
    struct.pack_into("<IIQQQQQQ", data, 0x40, MODULE.PT_LOAD, 5, 0, 0, 0, len(data), len(data), 0x1000)
    struct.pack_into("<IIQQQQQQ", data, 0x78, MODULE.PT_DYNAMIC, 6, DYN_AT, DYN_AT, DYN_AT, slots * 16, slots * 16, 8)
    for i, (tag, value) in enumerate(entries):
        struct.pack_into("<qQ", data, DYN_AT + i * 16, tag, value)
    data[STR_AT:STR_AT + len(strings)] = strings
    data[SYM_AT:SYM_AT + 24 * len(symbols)] = b"".join(symbols)
    struct.pack_into("<II", data, HASH_AT, 1, len(symbols))
    return data


def placeholders_for(nids, soname):
    library_ids, module_ids, names = MODULE.plan(set(nids))
    tags = [(MODULE.DT_SONAME, soname)]
    tags += [(MODULE.DT_AUXILIARY, name) for name in [*module_ids, *library_ids, soname]]
    return [names[n] for n in nids], tags


def finish(data):
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "guest.bin"
        path.write_bytes(data)
        with contextlib.redirect_stdout(io.StringIO()):
            MODULE.finish(type("Args", (), {"image": str(path)}))
        return path.read_bytes()


def dynamic(data):
    entries = []
    for i in range(0, 0x200, 16):
        tag, value = struct.unpack_from("<qQ", data, DYN_AT + i)
        entries.append((tag, value))
    return entries


class Ps5ImageTests(unittest.TestCase):
    def test_ids_use_the_nid_alphabet(self):
        for value in (0, 1, 25, 63, 64, 4095):
            self.assertEqual(MODULE.decode_id(MODULE.encode_id(value)), value)
        self.assertEqual(MODULE.encode_id(1), "B")
        self.assertEqual(MODULE.encode_id(64), "BA")

    def test_plan_numbers_libraries_and_modules_from_one_in_name_order(self):
        library_ids, module_ids, names = MODULE.plan({USLEEP, AGC_DRAW})
        self.assertEqual(library_ids, {"libKernel": 1, "libSceAgc": 2})
        self.assertEqual(module_ids, {"libSceAgc": 1, "libkernel": 2})
        self.assertEqual(names[USLEEP], USLEEP + "#B#C")
        self.assertEqual(names[AGC_DRAW], AGC_DRAW + "#C#B")

    def test_plan_refuses_an_import_with_no_library(self):
        with self.assertRaises(SystemExit) as raised:
            MODULE.plan({USLEEP, "__udivti3xx"})
        self.assertIn("__udivti3xx", str(raised.exception))

    def test_finish_writes_a_ps5_executable_with_module_and_library_entries(self):
        names, tags = placeholders_for([USLEEP, CREATE, AGC_DRAW], "agcbuild")
        out = finish(linked_image(names, tags))

        self.assertEqual(out[7], 9)
        self.assertEqual(out[8], 2)
        self.assertEqual(struct.unpack_from("<H", out, 0x10)[0], 0xFE10)
        entries = dynamic(out)
        tags_out = [t for t, _ in entries]
        self.assertNotIn(MODULE.DT_SONAME, tags_out)
        self.assertNotIn(MODULE.DT_AUXILIARY, tags_out)

        def name(value):
            start = STR_AT + (value & 0xFFFFFFFF)
            return out[start:out.index(b"\0", start)].decode()

        by_tag = {}
        for tag, value in entries:
            if tag in (MODULE.DT_SCE_MODULE_INFO, MODULE.DT_SCE_NEEDED_MODULE, MODULE.DT_SCE_IMPORT_LIB):
                by_tag.setdefault(tag, []).append((value >> 48, name(value)))
            elif tag == MODULE.DT_SCE_SYMTABSZ:
                by_tag.setdefault(tag, []).append((0, value))
        self.assertEqual(by_tag[MODULE.DT_SCE_MODULE_INFO], [(0, "agcbuild")])
        self.assertEqual(by_tag[MODULE.DT_SCE_NEEDED_MODULE], [(1, "libSceAgc"), (2, "libkernel")])
        self.assertEqual(by_tag[MODULE.DT_SCE_IMPORT_LIB], [(1, "libKernel"), (2, "libSceAgc")])
        self.assertEqual(by_tag[MODULE.DT_SCE_SYMTABSZ], [(0, 4 * 24)])
        # Every slot after the entries is DT_NULL, and the standard tags the loader requires survive.
        self.assertEqual(tags_out[len(tags_out) - 1], MODULE.DT_NULL)
        for tag in (MODULE.DT_STRTAB, MODULE.DT_SYMTAB, MODULE.DT_RELA, MODULE.DT_JMPREL, MODULE.DT_PLTREL):
            self.assertIn(tag, tags_out)

    def test_finish_refuses_a_bare_nid_import(self):
        _, tags = placeholders_for([USLEEP], "baseline")
        with self.assertRaises(SystemExit) as raised:
            finish(linked_image([USLEEP], tags))
        self.assertIn("NID#library#module", str(raised.exception))

    def test_finish_refuses_ids_that_do_not_match_the_library(self):
        names, tags = placeholders_for([USLEEP], "baseline")
        with self.assertRaises(SystemExit) as raised:
            finish(linked_image([USLEEP + "#C#B"], tags))
        self.assertIn("expected libKernel/libkernel", str(raised.exception))

    def test_finish_refuses_an_image_without_enough_placeholders(self):
        names, tags = placeholders_for([USLEEP], "baseline")
        with self.assertRaises(SystemExit) as raised:
            finish(linked_image(names, tags[:-1]))
        self.assertIn("do not fit", str(raised.exception))

    def test_finish_refuses_to_run_twice(self):
        names, tags = placeholders_for([USLEEP], "baseline")
        once = finish(linked_image(names, tags))
        with self.assertRaises(SystemExit) as raised:
            finish(once)
        self.assertIn("finished twice", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
