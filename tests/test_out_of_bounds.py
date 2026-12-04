"""The opt-in out-of-bounds check (docs/out-of-bounds.md).

scale: thread i of the grid computes y[i] = a * x[i]. `scale_bug` lacks the `if (i < n)` guard, so with
n = 100 and 128 threads, threads 100..127 read x and write y past their 400 bytes. `scale_fixed` has it.
smem: thread t stores to byte 4t of a 128-byte shared array; with 64 threads, threads 32..63 store past it.
SMEM_DYN is the same kernel on an extern (dynamic) shared array, sized only by the launch.
gather: thread t computes y[t] = x[idx[t]], a data-dependent address the check does not decide.
ONE: thread 0 of one warp runs one access form (the others branch to the exit), with x 60 bytes.

The result-category test needs no native executable; the runs are skipped when it is not built.
"""
import json
import tempfile
import unittest
from pathlib import Path

from sentryward.api import verify
from sentryward.frontend.ptx_native import native_executable
from sentryward.results import normalize, publish

SCALE = """.version 8.0
.target sm_100a
.address_size 64

.visible .entry scale_bug(
	.param .u64 scale_bug_param_0,
	.param .u64 scale_bug_param_1,
	.param .f32 scale_bug_param_2,
	.param .u32 scale_bug_param_3
)
{
	.reg .b32 	%r<5>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [scale_bug_param_0];
	ld.param.u64 	%rd2, [scale_bug_param_1];
	ld.param.f32 	%f1, [scale_bug_param_2];
	cvta.to.global.u64 	%rd3, %rd2;
	cvta.to.global.u64 	%rd4, %rd1;
	mov.u32 	%r1, %ctaid.x;
	mov.u32 	%r2, %ntid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.s32 	%r4, %r1, %r2, %r3;
	mul.wide.s32 	%rd5, %r4, 4;
	add.s64 	%rd6, %rd4, %rd5;
	ld.global.f32 	%f2, [%rd6];
	mul.f32 	%f3, %f1, %f2;
	add.s64 	%rd7, %rd3, %rd5;
	st.global.f32 	[%rd7], %f3;
	ret;
}

.visible .entry scale_fixed(
	.param .u64 scale_fixed_param_0,
	.param .u64 scale_fixed_param_1,
	.param .f32 scale_fixed_param_2,
	.param .u32 scale_fixed_param_3
)
{
	.reg .pred 	%p<2>;
	.reg .b32 	%r<6>;
	.reg .f32 	%f<4>;
	.reg .b64 	%rd<8>;

	ld.param.u64 	%rd1, [scale_fixed_param_0];
	ld.param.u64 	%rd2, [scale_fixed_param_1];
	ld.param.f32 	%f1, [scale_fixed_param_2];
	ld.param.u32 	%r2, [scale_fixed_param_3];
	mov.u32 	%r3, %ctaid.x;
	mov.u32 	%r4, %ntid.x;
	mov.u32 	%r5, %tid.x;
	mad.lo.s32 	%r1, %r3, %r4, %r5;
	setp.ge.s32 	%p1, %r1, %r2;
	@%p1 bra 	$L__BB1_2;
	cvta.to.global.u64 	%rd3, %rd1;
	cvta.to.global.u64 	%rd4, %rd2;
	mul.wide.s32 	%rd5, %r1, 4;
	add.s64 	%rd6, %rd3, %rd5;
	ld.global.f32 	%f2, [%rd6];
	mul.f32 	%f3, %f1, %f2;
	add.s64 	%rd7, %rd4, %rd5;
	st.global.f32 	[%rd7], %f3;
$L__BB1_2:
	ret;
}
"""
SCALE_LOAD_LINE = 27

SMEM = """.version 8.0
.target sm_100a
.address_size 64

.shared .align 4 .b8 buf[128];

.visible .entry smem(
	.param .u64 smem_param_0
)
{
	.reg .b32 	%r<5>;

	mov.u32 	%r1, %tid.x;
	shl.b32 	%r2, %r1, 2;
	mov.u32 	%r3, buf;
	add.s32 	%r4, %r3, %r2;
	st.shared.u32 	[%r4], %r1;
	ret;
}
"""

SMEM_DYN = SMEM.replace(".shared .align 4 .b8 buf[128];", ".extern .shared .align 4 .b8 buf[];")

GATHER = """.version 8.0
.target sm_100a
.address_size 64

.visible .entry gather(
	.param .u64 gather_param_0,
	.param .u64 gather_param_1,
	.param .u64 gather_param_2
)
{
	.reg .b32 	%r<3>;
	.reg .f32 	%f<2>;
	.reg .b64 	%rd<12>;

	ld.param.u64 	%rd1, [gather_param_0];
	ld.param.u64 	%rd2, [gather_param_1];
	ld.param.u64 	%rd3, [gather_param_2];
	cvta.to.global.u64 	%rd4, %rd1;
	cvta.to.global.u64 	%rd5, %rd2;
	cvta.to.global.u64 	%rd6, %rd3;
	mov.u32 	%r1, %tid.x;
	mul.wide.u32 	%rd7, %r1, 4;
	add.s64 	%rd8, %rd6, %rd7;
	ld.global.u32 	%r2, [%rd8];
	mul.wide.u32 	%rd9, %r2, 4;
	add.s64 	%rd10, %rd4, %rd9;
	ld.global.f32 	%f1, [%rd10];
	add.s64 	%rd11, %rd5, %rd7;
	st.global.f32 	[%rd11], %f1;
	ret;
}
"""

ONE = """.version 8.8
.target sm_100a
.address_size 64
{shared}
.visible .entry one(
\t.param .u64 one_param_0
)
{{
\t.reg .pred \t%p<2>;
\t.reg .b32 \t%r<4>;
\t.reg .b64 \t%rd<4>;

\tld.param.u64 \t%rd1, [one_param_0];
\tcvta.to.global.u64 \t%rd2, %rd1;
\tmov.u32 \t%r1, %tid.x;
\tsetp.ne.u32 \t%p1, %r1, 0;
\t@%p1 bra \t$DONE;
{body}
$DONE:
\tret;
}}
"""
BUF = ".shared .align 16 .b8 buf[64];"


def _run(directory, ptx, entry, block, objects, grid=1, extent=None, arguments=(), dynamic_shared_bytes=None):
    directory = Path(directory)
    (directory / "kernel.ptx").write_text(ptx)
    declarations = [{"parameter": i, "type": "pointer", "object": name} for i, name in enumerate(objects)]
    if extent is not None:
        for declaration in declarations:
            declaration["extent_bytes"] = extent
    launch = {"grid_dim": [grid, 1, 1], "block_dim": [block, 1, 1]}
    if dynamic_shared_bytes is not None:
        launch["dynamic_shared_bytes"] = dynamic_shared_bytes
    (directory / "input.json").write_text(json.dumps({
        "schema": "spverify.kernel-input/v1", "entry": entry, "launch": launch,
        "declarations": declarations, "arguments": list(arguments)}))
    return verify(directory / "kernel.ptx", input=directory / "input.json", timeout_seconds=120)


def _scale(entry, n, grid=1, extent=True):
    arguments = [{"parameter": 2, "type": "f32", "value": 2.0}, {"parameter": 3, "type": "u32", "value": n}]
    with tempfile.TemporaryDirectory() as scratch:
        return _run(scratch, SCALE, entry, 128, "xy", grid, 4 * n if extent else None, arguments)


def _one(body, shared=""):
    with tempfile.TemporaryDirectory() as scratch:
        return _run(scratch, ONE.format(shared=shared, body=body), "one", 32, "x", extent=60)


def _findings(result):
    return [d for d in result.get("diagnostics", []) if d.get("code") in ("pointer_out_of_bounds", "shared_out_of_bounds")]


def _extents(result):
    return result.get("frontend_assumptions", {}).get("allocation_extents")


@unittest.skipUnless(native_executable().is_file(), "native executable not built")
class ExtentInputTests(unittest.TestCase):
    def test_declared_extents_are_reported(self):
        extents = _extents(_scale("scale_fixed", 100))
        self.assertEqual((extents["objects"], extents["shared_window_bytes"]), ({"x": 400, "y": 400}, 0))

    def test_without_extents_nothing_is_checked(self):
        result = _scale("scale_bug", 100, extent=False)
        self.assertEqual(result["result"], "race_free", result)
        self.assertNotIn("allocation_extents", json.dumps(result))

    def test_an_extent_is_positive_and_on_a_pointer(self):
        for declaration, message in (({"parameter": 0, "type": "pointer", "object": "x", "extent_bytes": 0}, "positive"),
                                     ({"parameter": 2, "type": "f32", "extent_bytes": 4}, "only pointer")):
            with tempfile.TemporaryDirectory() as scratch:
                (Path(scratch) / "kernel.ptx").write_text(SCALE)
                (Path(scratch) / "input.json").write_text(json.dumps({
                    "schema": "spverify.kernel-input/v1", "entry": "scale_fixed",
                    "launch": {"grid_dim": [1, 1, 1], "block_dim": [128, 1, 1]}, "declarations": [declaration]}))
                result = verify(Path(scratch) / "kernel.ptx", input=Path(scratch) / "input.json", timeout_seconds=120)
            self.assertEqual(result["result"], "invalid_input", result)
            self.assertIn(message, result["diagnostics"][0]["message"])


class OutOfBoundsResultTest(unittest.TestCase):
    def test_frontend_finding_is_the_result(self):
        report = {"status": "undefined_behavior", "stage": "event_view_construction",
                  "reason": "pointer_out_of_bounds", "verification_performed": False,
                  "memory_analysis_complete": False,
                  "diagnostics": [{"code": "pointer_out_of_bounds",
                                   "message": "access of 4 bytes outside the declared extent (400 bytes)",
                                   "details": {"space": "global", "object": "x", "bytes": 4, "extent_bytes": 400,
                                               "witness": {"offset": 400, "cta": [0, 0, 0],
                                                           "thread": [100, 0, 0]}}}]}
        out = publish(normalize(report, operation="kernel_verification"))
        self.assertEqual(out["result"], "undefined_behavior")
        self.assertEqual(_findings(out)[0]["details"]["witness"]["thread"], [100, 0, 0])


@unittest.skipUnless(native_executable().is_file(), "native executable not built")
class OutOfBoundsRunTests(unittest.TestCase):
    def test_unguarded_scale_reads_and_writes_past_its_objects(self):
        result = _scale("scale_bug", 100)
        self.assertEqual(result["result"], "undefined_behavior", result)
        load = next(d for d in _findings(result) if d["details"]["object"] == "x")["details"]
        self.assertEqual(load["ptx_line"], SCALE_LOAD_LINE)
        self.assertEqual(load["actor_ranges"], [[100, 127]])
        self.assertEqual(load["witness"], {"offset": 400, "cta": [0, 0, 0], "thread": [100, 0, 0],
                                           "warp": 3, "lane": 4, "occurrence": 0})
        self.assertIn("y", [d["details"]["object"] for d in _findings(result)])

    def test_the_witness_names_the_violating_cta(self):
        result = _scale("scale_bug", 300, grid=3)
        self.assertEqual(result["result"], "undefined_behavior", result)
        witness = _findings(result)[0]["details"]["witness"]
        self.assertEqual((witness["cta"], witness["thread"], witness["offset"]), ([2, 0, 0], [44, 0, 0], 1200))

    def test_shared_access_past_the_window(self):
        with tempfile.TemporaryDirectory() as scratch:
            result = _run(scratch, SMEM, "smem", 64, "x", extent=8)
        self.assertEqual(result["result"], "undefined_behavior", result)
        details = _findings(result)[0]["details"]
        self.assertEqual((details["space"], details["object"], details["extent_bytes"]), ("shared", "shared_window", 128))
        self.assertEqual(details["witness"]["thread"], [32, 0, 0])

    def test_an_extern_array_is_checked_only_against_a_stated_size(self):
        for dynamic in (None, 0):
            with tempfile.TemporaryDirectory() as scratch:
                result = _run(scratch, SMEM_DYN, "smem", 64, "x", extent=8, dynamic_shared_bytes=dynamic)
            self.assertEqual(result["result"], "race_free", result)
            self.assertIsNone(_extents(result)["shared_window_bytes"])
        with tempfile.TemporaryDirectory() as scratch:
            result = _run(scratch, SMEM_DYN, "smem", 64, "x", extent=8, dynamic_shared_bytes=128)
        details = _findings(result)[0]["details"]
        self.assertEqual((details["extent_bytes"], details["witness"]["thread"]), (128, [32, 0, 0]))

    def test_a_bulk_store_past_its_object(self):
        result = _one("\tmov.u32 \t%r2, buf;\n"
                      "\tcp.async.bulk.global.shared::cta.bulk_group \t[%rd2+48], [%r2], 16;\n"
                      "\tcp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group \t0;", BUF)
        self.assertEqual(result["result"], "undefined_behavior", result)
        details = _findings(result)[0]["details"]
        self.assertEqual((details["object"], details["bytes"], details["witness"]["offset"]), ("x", 16, 48))

    def test_an_offset_wraps_like_a_64_bit_address(self):
        result = _one("\tadd.u64 \t%rd3, %rd2, 0xFFFFFFFFFFFFFFFC;\n\tld.global.u32 \t%r2, [%rd3];")
        self.assertEqual(_findings(result)[0]["details"]["witness"]["offset"], -4, result)

    def test_a_shared_address_below_the_window(self):
        result = _one("\tmov.u32 \t%r2, buf;\n\tadd.s32 \t%r3, %r2, -4;\n\tst.shared.u32 \t[%r3], %r1;", BUF)
        details = _findings(result)[0]["details"]
        self.assertEqual((details["object"], details["witness"]["offset"]), ("shared_window", -4), result)


@unittest.skipUnless(native_executable().is_file(), "native executable not built")
class SharedObjectTests(unittest.TestCase):
    def test_an_access_across_two_static_arrays(self):
        store = "\tmov.u32 \t%r2, a;\n\tst.shared.u32 \t[%r2+124], %r1;\n\tmov.u32 \t%r3, b;\n\tst.shared.u16 \t[%r3], %r1;"
        result = _one(store, ".shared .align 4 .b8 a[126];\n.shared .align 2 .b8 b[2];")
        self.assertEqual(result["result"], "undefined_behavior", result)
        details = _findings(result)[0]["details"]
        self.assertEqual((details["object"], details["extent_bytes"], details["object_base"], details["witness"]["offset"]),
                         ("a", 126, 0, 124))
        # In the alignment padding before b: in no object.
        result = _one(store, ".shared .align 4 .b8 a[124];\n.shared .align 16 .b8 b[2];")
        self.assertEqual(_findings(result)[0]["details"]["object"], "shared_window", result)

    def test_two_static_arrays_in_bounds(self):
        result = _one("\tmov.u32 \t%r2, a;\n\tst.shared.u32 \t[%r2+124], %r1;\n"
                      "\tmov.u32 \t%r3, b;\n\tst.shared.u32 \t[%r3+124], %r1;",
                      ".shared .align 4 .b8 a[128];\n.shared .align 4 .b8 b[128];")
        self.assertEqual(result["result"], "race_free", result)
        self.assertEqual((_extents(result)["shared_window_bytes"], _extents(result)["unchecked_addresses"]), (256, {}))


@unittest.skipUnless(native_executable().is_file(), "native executable not built")
class UncheckedAddressTests(unittest.TestCase):
    def test_guarded_scale_is_decided_in_bounds(self):
        result = _scale("scale_fixed", 100)
        self.assertEqual(result["result"], "race_free", result)
        self.assertEqual(_extents(result)["unchecked_addresses"], {})

    def test_a_data_dependent_address_is_not_decided(self):
        with tempfile.TemporaryDirectory() as scratch:
            result = _run(scratch, GATHER, "gather", 32, ["x", "y", "idx"], extent=128)
        self.assertEqual(result["result"], "race_free", result)
        self.assertEqual(_extents(result)["unchecked_addresses"], {"x": 32})


if __name__ == "__main__":
    unittest.main()
