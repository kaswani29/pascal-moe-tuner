from __future__ import annotations

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pascal_moe_tuner import DoctorCheck, DoctorReport, render_doctor_report, run_doctor
from pascal_moe_tuner.cli import main

GPU = ("nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,memory.free,"
       "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
       "--format=csv,noheader,nounits")
CPU = ("env", "LC_ALL=C", "lscpu")
SERVER = ("ldd", "/bin/llama-server")
CAP = ("sysctl", "iogpu.wired_limit_mb", "hw.memsize")
DISPLAY = ("system_profiler", "SPDisplaysDataType")
SWAP = ("sysctl", "hw.memsize", "vm.swapusage")
MEMINFO = "/proc/meminfo"
SWAPPINESS = "/proc/sys/vm/swappiness"


@dataclass
class Host:
    system: str
    commands: dict[tuple[str, ...], str | Exception]
    files: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    binaries: dict[str, str] = field(default_factory=lambda: {"llama-server": "/bin/llama-server"})
    fallback: int | None = 8

    def execute(self, args: list[str]) -> str:
        result = self.commands[tuple(args)]
        if isinstance(result, Exception):
            raise result
        return result

    def read(self, path: str) -> str:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def run(self, **kwargs: Any) -> DoctorReport:
        return run_doctor(executor=self.execute, env=self.env, read_file=self.read,
                          which=self.binaries.get, os_name=self.system, hostname="fixture",
                          cpu_count=lambda: self.fallback, **kwargs)

    def check(self, name: str, **kwargs: Any) -> DoctorCheck:
        return next(check for check in self.run(**kwargs).checks if check.id == name)


def linux() -> Host:
    return Host("Linux", {
        CPU: "CPU(s): 16\nThread(s) per core: 2",
        SERVER: "libggml.so => /lib/libggml.so (0x0001)",
        GPU: '0, "GeForce, GTX 1070", 6.1, 8192, 7800, 3, 3, 16, 16',
    }, {
        MEMINFO: ("MemTotal: 33554432 kB\nMemAvailable: 16777216 kB\nSwapTotal: 8388608 kB\n"
                  "SwapFree: 8388608 kB\nHugePages_Total: 12\nHugePages_Free: 8\n"
                  "Hugepagesize: 2048 kB\nAnonHugePages: 4096 kB"),
        SWAPPINESS: "10\n",
    })


def darwin() -> Host:
    return Host("Darwin", {
        GPU: FileNotFoundError(),
        ("sysctl", "hw.physicalcpu", "hw.logicalcpu"): "hw.physicalcpu: 10\nhw.logicalcpu: 10",
        ("otool", "-L", "/bin/llama-server"): "/bin/llama-server:\n\t@rpath/libggml.dylib (version 1)",
        DISPLAY: ("Graphics/Displays:\n    Apple M4:\n      Chipset Model: Apple M4\n"
                  "      Total Number of Cores: 10\n      Metal Support: Metal 3"),
        CAP: "iogpu.wired_limit_mb: 0\nhw.memsize: 17179869184",
        SWAP: "hw.memsize: 17179869184\nvm.swapusage: total = 2048.00M  used = 12.50M  free = 2035.50M",
        ("vm_stat",): ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                       "Pages free: 65536.\nPages inactive: 131072.\nPages speculative: 65536."),
    })


class DoctorTests(unittest.TestCase):
    def assert_cli(self, host: Host, code: int, *args: str) -> None:
        out = io.StringIO()
        with patch("pascal_moe_tuner.cli.run_doctor", side_effect=host.run), contextlib.redirect_stdout(out):
            self.assertEqual(main(["doctor", "--json", *args]), code)
        self.assertEqual(json.loads(out.getvalue()), host.run().to_dict())

    def test_four_core_pascal_warnings(self) -> None:
        host = linux()
        host.commands[CPU] = "CPU(s): 8\nCore(s) per socket: 4\nSocket(s): 1"
        host.commands[SERVER] = "libgomp.so.1 => /lib/libgomp.so.1 (0x0001)"
        host.commands[GPU] = "0, GeForce GTX 1070, 6.1, 8192, 7100, 3, 3, 4, 16"
        host.files[SWAPPINESS] = "60"
        host.files[MEMINFO] = host.files[MEMINFO].replace("SwapFree: 8388608", "SwapFree: 6291456")
        report = host.run()
        data = report.to_dict()
        self.assertEqual(set(data), {"schema_version", "status", "host", "checks", "recommendations"})
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["status"], "warn")
        self.assertEqual(data["host"], {"os": "Linux", "hostname": "fixture", "cpu_cores": 4,
                                        "cpu_threads": 8, "ram_total_mib": 32768})
        self.assertEqual([c["id"] for c in data["checks"]],
                         ["openmp_linkage", "openmp_env", "cpu_threads", "gpu", "memory_swap"])
        for check in data["checks"]:
            self.assertEqual(set(check), {"id", "name", "status", "summary", "details", "recommendation"})
            self.assertEqual(check["status"], "warn")
            self.assertIn(check["recommendation"], report.recommendations)
        memory = data["checks"][-1]["details"]
        self.assertEqual(memory["swap_used_mib"], 2048)
        self.assertEqual(memory["HugePages_Total"], 12)
        self.assertEqual(memory["HugePages_Free"], 8)
        self.assertEqual(memory["Hugepagesize"], "2048 kB")
        self.assertEqual(memory["AnonHugePages"], "4096 kB")
        text = render_doctor_report(report)
        for part in ("[WARN]", "Overall: WARN", "1. Rebuild", "GGML_OPENMP=ON", "libgomp", "~34%",
                     "kcompactd0", "-DGGML_OPENMP=OFF", "./scripts/build_llama_pascal.sh",
                     "export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0", "-t <= 3", "-lm none",
                     "--moe-cache-cpu-share >= 0.5", "--moe-cache-cpu-share 0.0", "Gen3 x4", "Gen3 x16",
                     "riser", "CUDA 12.8", "CUDA 13", "--no-mmproj-offload", "High swap",
                     "vm.swappiness=60", "sudo sysctl -w vm.swappiness=10"):
            self.assertIn(part, text)
        self.assert_cli(host, 0)
        self.assert_cli(host, 1, "--strict")

    def test_clean_linux_multi_gpu(self) -> None:
        host = linux()
        host.commands[GPU] = str(host.commands[GPU]) + "\n1, Turing, 7.5, 16384, 15000, 1, 3, 16, 16"
        host.env = {"OMP_WAIT_POLICY": "ACTIVE", "GOMP_SPINCOUNT": "300000"}
        report = host.run()
        self.assertEqual(report.status, "pass")
        self.assertEqual(report.recommendations, [])
        self.assertEqual(report.host["cpu_cores"], 8)
        first, second = host.check("gpu").details["gpus"]
        self.assertEqual(first["name"], "GeForce, GTX 1070")
        self.assertEqual((first["compute_cap"], first["arch"]), ("6.1", "sm_61"))
        self.assertEqual((first["vram_total_mib"], first["vram_free_mib"]), (8192, 7800))
        self.assertEqual((second["arch"], second["pcie_gen_current"], second["pcie_gen_max"]), ("sm_75", 1, 3))
        text = render_doctor_report(report)
        self.assertEqual(text.count("[PASS]"), 5)
        self.assertIn("idle P-states", text)
        self.assertIn("ggml_threadpool", text)
        self.assertNotIn("Recommendations", text)
        self.assert_cli(host, 0, "--strict")

    def test_darwin_default_cap_and_swap(self) -> None:
        host = darwin()
        report = host.run()
        self.assertEqual(report.status, "pass")
        self.assertEqual(report.host["cpu_cores"], 10)
        gpu = host.check("gpu").details
        self.assertEqual((gpu["name"], gpu["gpu_cores"], gpu["metal"]), ("Apple M4", 10, "Metal 3"))
        self.assertEqual(gpu["wired_limit_mb"], 0)
        text = render_doctor_report(report)
        self.assertIn("67-75%", text)
        self.assertNotIn("Metal Metal", text)
        self.assertIn("sudo sysctl iogpu.wired_limit_mb=<MB>", text)
        self.assertEqual(host.check("memory_swap").details,
                         {"ram_total_mib": 16384, "ram_available_mib": 4096,
                          "swap_total_mib": 2048, "swap_used_mib": 12.5, "swap_free_mib": 2035.5})
        for limit, expected in [(8000, "warn"), (8192, "pass"), (14000, "pass"), (15000, "warn")]:
            host.commands[CAP] = f"iogpu.wired_limit_mb: {limit}\nhw.memsize: 17179869184"
            self.assertEqual(host.check("gpu").status, expected)
        for ram, used in [(32, 4), (8, 2)]:
            host.commands[SWAP] = (f"hw.memsize: {ram * 2**30}\n"
                                   f"vm.swapusage: total = 8G used = {used}G free = {8-used}G")
            memory = host.check("memory_swap")
            self.assertEqual(memory.status, "warn")
            self.assertEqual(memory.details["swap_used_mib"], used * 1024)
        host = darwin()
        host.commands[("vm_stat",)] = "page size of 4096 bytes\nPages free: 1024."
        self.assertEqual(host.check("memory_swap").status, "warn")

    def test_darwin_with_nvidia_gpu(self) -> None:
        host = darwin()
        host.commands[GPU] = "0, NVIDIA Pascal, 6.0, 16384, 12800, 2, 3, 8, 16"
        check = host.check("gpu")
        self.assertEqual(check.status, "warn")
        self.assertEqual(check.details["gpus"][0]["arch"], "sm_60")
        self.assertEqual(check.details["wired_limit_mb"], 0)
        text = render_doctor_report(host.run())
        self.assertIn("Gen2 x8", text)
        self.assertIn("sudo sysctl", text)
        self.assertNotIn("--no-mmproj-offload", text)

    def test_darwin_openmp_variants_and_mitigation(self) -> None:
        host = darwin()
        host.binaries["/custom/cli"] = "/custom/cli"
        for library in ("libomp", "libgomp"):
            with self.subTest(library=library):
                host.commands[("otool", "-L", "/custom/cli")] = f"/custom/cli:\n  @rpath/{library}.1.dylib"
                host.env = {}
                linkage, env = host.run(llama_cli_bin="/custom/cli").checks[:2]
                self.assertEqual((linkage.status, env.status), ("warn", "warn"))
                self.assertIn(library, linkage.summary)
                self.assertIn("-DGGML_OPENMP=OFF", linkage.recommendation)
                host.env["OMP_WAIT_POLICY"] = "passive"
                env = host.check("openmp_env", llama_cli_bin="/custom/cli")
                self.assertEqual(env.status, "warn" if library == "libgomp" else "pass")
                host.env["GOMP_SPINCOUNT"] = "0"
                linkage, env = host.run(llama_cli_bin="/custom/cli").checks[:2]
                self.assertEqual((linkage.status, env.status), ("warn", "pass"))
                self.assertIn("-DGGML_OPENMP=OFF", env.summary)

    def test_missing_binary_and_aggressive_environment(self) -> None:
        host = linux()
        host.binaries.clear()
        check = host.check("openmp_linkage")
        self.assertEqual(check.status, "warn")
        self.assertIn("--llama-server-bin PATH", check.recommendation)
        self.assertEqual(host.check("openmp_env").status, "pass")
        for env in ({"OMP_WAIT_POLICY": "active"}, {"GOMP_SPINCOUNT": "10"}):
            host.env = env
            self.assertEqual(host.check("openmp_env").status, "warn")
        host.env = {"OMP_WAIT_POLICY": "PASSIVE", "GOMP_SPINCOUNT": "0"}
        self.assertEqual(host.check("openmp_env").status, "pass")
        host.binaries["llama-server"] = "/bin/llama-server"
        report = host.run(llama_cli_bin="/missing")
        self.assertEqual(report.status, "fail")
        self.assertIn("[FAIL]", render_doctor_report(report))
        self.assertIn("/missing", report.checks[0].summary)

    def test_non_executable_path_fails_without_running_ldd(self) -> None:
        host = linux()
        with tempfile.TemporaryDirectory(dir=".") as root:
            path = Path(root) / "server"
            path.write_text("not executable", encoding="utf-8")
            path.chmod(0o644)
            report = run_doctor(llama_server_bin=str(path), llama_cli_bin=str(path),
                                os_name=host.system, hostname="fixture", env=host.env,
                                executor=host.execute, read_file=host.read, cpu_count=lambda: 8)
        self.assertEqual(report.status, "fail")
        self.assertIn("non-executable", report.checks[0].summary)

    def test_threads(self) -> None:
        host = linux()
        for cores, logical, planned, expected in [(4, 8, 4, "warn"), (4, 8, 5, "warn"), (6, 6, 2, "warn"),
                                                   (8, 16, 8, "pass"), (8, 16, 9, "warn"), (1, 2, 1, "warn")]:
            with self.subTest(cores=cores, planned=planned):
                host.commands[CPU] = f"CPU(s): {logical}\nCore(s) per socket: {cores}"
                cpu = host.check("cpu_threads", threads=planned)
                self.assertEqual(cpu.status, expected)
                self.assertIn(f"-t {planned}", cpu.summary)
                if planned > cores:
                    self.assertIn("oversubscribes", cpu.summary)
                if expected == "warn":
                    safe = f"-t <= {max(1, cores - 1)}" if cores <= 6 else "-t 8"
                    self.assertIn(safe, cpu.recommendation)
        host.commands[CPU] = FileNotFoundError()
        self.assertEqual(host.run().host["cpu_cores"], 8)
        host.fallback = None
        self.assertEqual(host.check("cpu_threads").status, "warn")
        with self.assertRaises(ValueError):
            host.run(threads=0)

    def test_linux_memory_thresholds(self) -> None:
        host = linux()
        for total, used, available, expected in [(0, 0, 4096, "pass"), (0, 0, 4095, "warn"),
                                                 (2048, 512, 4096, "warn"), (8192, 1024, 4096, "warn"),
                                                 (8192, 1023.5, 4096, "pass")]:
            with self.subTest(total=total, used=used, available=available):
                host.files[MEMINFO] = (f"MemTotal: 16777216 kB\nMemFree: {available * 1024} kB\n"
                                       f"SwapTotal: {total * 1024} kB\nSwapFree: {int((total - used) * 1024)} kB")
                self.assertEqual(host.check("memory_swap").status, expected)
        host.files[SWAPPINESS] = "60"
        self.assertEqual(host.check("memory_swap").status, "warn")
        host.files.clear()
        self.assertEqual(host.check("memory_swap").status, "warn")

    def test_optional_probe_failures(self) -> None:
        host = linux()
        for output in ("", "not a dynamic executable", "statically linked", PermissionError(),
                       subprocess.CalledProcessError(1, ["ldd"])):
            host.commands[SERVER] = output
            self.assertEqual(host.check("openmp_linkage").status, "warn")
        for output in ("", "No devices were found", FileNotFoundError()):
            host.commands[GPU] = output
            self.assertEqual(host.check("gpu").status, "warn")
        host.commands[GPU] = "0, Turing, 7.5, 16384, 14000, [N/A], [N/A], 8, 16"
        self.assertEqual(host.check("gpu").status, "warn")
        host = darwin()
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("system_profiler", 15)):
            host.commands[DISPLAY] = error
            self.assertEqual(host.check("gpu").status, "pass")
        host.commands[CAP] = PermissionError()
        self.assertEqual(host.check("gpu").status, "warn")

    def test_recommendations_preserve_order_and_remove_duplicates(self) -> None:
        checks = [DoctorCheck(str(i), "Check", "warn", "Summary", {}, value)
                  for i, value in enumerate(["First", "Second", "First", None])]
        self.assertEqual(DoctorReport({}, checks).recommendations, ["First", "Second"])
