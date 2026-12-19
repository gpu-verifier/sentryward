"""Declared pointer extents (docs/input-json.md, "ABI fields and scalar values").

A pointer declaration's extent_bytes bounds every access through the pointer; an exact access outside it is
undefined_behavior with code pointer_out_of_bounds. The end-to-end tests run the native executable and are
skipped when it is not built.
"""
import json
import tempfile
import unittest
from pathlib import Path

from sentryward.api import verify
from sentryward.frontend.ptx_native import native_executable
from sentryward.results import normalize, publish

HEADER = ".version 8.0\n.target sm_80\n.address_size 64\n"

# __global__ void k(float* a, int n) { int i = blockIdx.x*blockDim.x + threadIdx.x; [guard] a[i] = 1.0f; }
STORE = HEADER + """.visible .entry k(.param .u64 a, .param .u32 n)
{
	.reg .b32 %r<6>;
	.reg .pred %p1;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [a];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r1, %ctaid.x;
	mov.u32 %r2, %ntid.x;
	mov.u32 %r3, %tid.x;
	mad.lo.s32 %r4, %r1, %r2, %r3;
	ld.param.u32 %r5, [n];
	setp.{cmp}.s32 %p1, %r4, %r5;
	@%p1 bra DONE;
	mul.wide.s32 %rd2, %r4, 4;
	add.s64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], 0f3F800000;
DONE:
	ret;
}
"""
UNGUARDED = STORE.replace("\t@%p1 bra DONE;\n", "")
GUARDED = STORE.replace("{cmp}", "ge")      # if (i < n)
OFF_BY_ONE = STORE.replace("{cmp}", "gt")   # if (i <= n)
UNGUARDED = UNGUARDED.replace("{cmp}", "ge")

# __global__ void k(const float* a, float* b) { int i = ...; b[i] = a[i]; }
COPY = HEADER + """.visible .entry k(.param .u64 a, .param .u64 b)
{
	.reg .b32 %r<5>;
	.reg .f32 %f1;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd4, [b];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd4, %rd4;
	mov.u32 %r1, %ctaid.x;
	mov.u32 %r2, %ntid.x;
	mov.u32 %r3, %tid.x;
	mad.lo.s32 %r4, %r1, %r2, %r3;
	mul.wide.s32 %rd2, %r4, 4;
	add.s64 %rd3, %rd1, %rd2;
	add.s64 %rd5, %rd4, %rd2;
	ld.global.f32 %f1, [%rd3];
	st.global.f32 [%rd5], %f1;
	ret;
}
"""

# __global__ void k(float** t) { float* a = t[0]; int i = ...; a[i] = 1.0f; }
TABLE = HEADER + """.visible .entry k(.param .u64 t)
{
	.reg .b32 %r<5>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd4, [t];
	cvta.to.global.u64 %rd4, %rd4;
	ld.global.u64 %rd1, [%rd4];
	cvta.to.global.u64 %rd1, %rd1;
	mov.u32 %r1, %ctaid.x;
	mov.u32 %r2, %ntid.x;
	mov.u32 %r3, %tid.x;
	mad.lo.s32 %r4, %r1, %r2, %r3;
	mul.wide.s32 %rd2, %r4, 4;
	add.s64 %rd3, %rd1, %rd2;
	st.global.f32 [%rd3], 0f3F800000;
	ret;
}
"""


def pointer(parameter, name, extent=None):
    declaration = {"parameter": parameter, "type": "pointer", "space": "global", "object": name}
    if extent is not None:
        declaration["extent_bytes"] = extent
    return declaration


def store_input(grid, n, extent):
    return {"launch": {"grid_dim": [grid, 1, 1], "block_dim": [128, 1, 1]},
            "declarations": [pointer(0, "a", extent), {"parameter": 1, "type": "u32", "name": "n"}],
            "arguments": [{"field": "n", "value": n}]}


def native_built():
    try:
        return Path(native_executable()).is_file()
    except Exception:
        return False


@unittest.skipUnless(native_built(), "native executable not built")
class PointerExtentTest(unittest.TestCase):
    def run_kernel(self, ptx, kernel_input):
        with tempfile.TemporaryDirectory() as directory:
            source, config = Path(directory) / "kernel.ptx", Path(directory) / "input.json"
            source.write_text(ptx)
            config.write_text(json.dumps({"schema": "spverify.kernel-input/v1", "entry": "k", **kernel_input}))
            return verify(str(source), input=str(config), timeout_seconds=300)

    def assert_out_of_bounds(self, out, line, threads):
        self.assertEqual(out["result"], "undefined_behavior", out["diagnostics"])
        diagnostic = out["diagnostics"][0]
        self.assertEqual(diagnostic["code"], "pointer_out_of_bounds")
        self.assertEqual(diagnostic["details"]["ptx_line"], line)
        self.assertEqual(diagnostic["details"]["actor_ranges"], threads)

    def test_without_extent_nothing_changes(self):
        out = self.run_kernel(UNGUARDED, store_input(1, 100, None))
        self.assertEqual(out["result"], "race_free")
        self.assertEqual(out["frontend_assumptions"]["pointer_contract"]["extent_bytes"], "unbounded")

    def test_unguarded_store_past_extent(self):
        self.assert_out_of_bounds(self.run_kernel(UNGUARDED, store_input(1, 100, 400)), 19, [[100, 127]])

    def test_extent_covering_every_access(self):
        out = self.run_kernel(UNGUARDED, store_input(1, 100, 512))
        self.assertEqual(out["result"], "race_free")
        contract = out["frontend_assumptions"]["pointer_contract"]
        self.assertEqual(contract["extent_bytes"], "declared")
        self.assertEqual(contract["object_extent_bytes"], {"a": 512})

    def test_guard_keeps_accesses_inside(self):
        self.assertEqual(self.run_kernel(GUARDED, store_input(4, 500, 2000))["result"], "race_free")

    def test_off_by_one_guard_in_the_last_cta(self):
        self.assert_out_of_bounds(self.run_kernel(OFF_BY_ONE, store_input(4, 500, 2000)), 20, [[500, 500]])

    def test_last_thread_of_a_large_grid(self):
        threads = 4096 * 128
        self.assertEqual(self.run_kernel(GUARDED, store_input(4096, threads - 1, 4 * threads - 4))["result"],
                         "race_free")
        self.assert_out_of_bounds(self.run_kernel(UNGUARDED, store_input(4096, threads, 4 * threads - 4)),
                                  19, [[threads - 1, threads - 1]])

    def test_load_past_extent(self):
        copy = {"launch": {"grid_dim": [1, 1, 1], "block_dim": [128, 1, 1]},
                "declarations": [pointer(0, "a", 400), pointer(1, "b", 512)]}
        self.assert_out_of_bounds(self.run_kernel(COPY, copy), 20, [[100, 127]])
        copy["declarations"][0]["extent_bytes"] = 512
        self.assertEqual(self.run_kernel(COPY, copy)["result"], "race_free")

    def test_pointer_table_entry_past_extent(self):
        table = {"launch": {"grid_dim": [1, 1, 1], "block_dim": [128, 1, 1]},
                 "declarations": [{"parameter": 0, "type": "pointer", "space": "global"}],
                 "pointer_arrays": [{"parameter": 0, "entries": [{"object": "a", "extent_bytes": 400}]}]}
        out = self.run_kernel(TABLE, table)
        self.assertEqual(out["result"], "undefined_behavior", out["diagnostics"])
        self.assertEqual(out["diagnostics"][0]["code"], "pointer_out_of_bounds")
        table["pointer_arrays"][0]["entries"][0]["extent_bytes"] = 512
        self.assertEqual(self.run_kernel(TABLE, table)["result"], "race_free")

    def test_extent_is_validated(self):
        for declaration in ({"parameter": 1, "type": "u32", "extent_bytes": 4}, pointer(0, "a", 0)):
            kernel_input = store_input(1, 100, None)
            kernel_input["declarations"] = [d for d in kernel_input["declarations"]
                                            if d["parameter"] != declaration["parameter"]] + [declaration]
            out = self.run_kernel(UNGUARDED, kernel_input)
            self.assertEqual(out["result"], "invalid_input", declaration)
            self.assertIn("extent_bytes", json.dumps(out["diagnostics"]))


class PointerExtentResultTest(unittest.TestCase):
    """The frontend finding is the result; needs no native executable."""

    def test_frontend_finding_is_the_result(self):
        report = {"status": "undefined_behavior", "stage": "event_view_construction",
                  "reason": "pointer_out_of_bounds", "verification_performed": False,
                  "memory_analysis_complete": False,
                  "diagnostics": [{"code": "pointer_out_of_bounds", "message": "access beyond captured extent",
                                   "ptx_line": 20, "actor_ranges": [[100, 100]], "occurrence_count": 1}]}
        out = publish(normalize(report, operation="kernel_verification"))
        self.assertEqual(out["result"], "undefined_behavior")
        self.assertNotEqual(out["checks"]["synchronization"], "passed")
        detail = next(d for d in out["diagnostics"] if d["code"] == "pointer_out_of_bounds")["details"]
        self.assertEqual(detail["actor_ranges"], [[100, 100]])


if __name__ == "__main__":
    unittest.main()
