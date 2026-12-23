import shlex
import unittest

from pascal_moe_tuner.hardware import GpuInfo, HardwareProfile, detect_hardware, host_command


class HardwareTests(unittest.TestCase):
    def test_local_and_remote(self):
        for host in (None, "user@example.invalid"):
            with self.subTest(host=host):
                def fake(args):
                    if host:
                        self.assertEqual(args[0], "ssh")
                        self.assertEqual(args[-2], host)
                        args = shlex.split(args[-1])
                    self.assertNotIn("ssh", args)
                    return {
                        "hostname": "rig",
                        "uname": "Linux",
                        "nvidia-smi": ('1, "GPU, Turing", 7.5, 24576, 19000, [N/A]\n'
                                       '0, GTX 1080 Ti, 6.1, 11264, 9999, 250.00'),
                        "env": "Model name: Xeon\nCPU(s): 48\nThread(s) per core: 2",
                        "cat": "MemTotal: 134217728 kB\nMemAvailable: 67108864 kB",
                    }[args[0]]

                hw = detect_hardware(host, fake)
                self.assertEqual(hw.source, f"ssh:{host}" if host else "local")
                self.assertEqual((hw.cpu_model, hw.cpu_cores, hw.cpu_threads), ("Xeon", 24, 48))
                self.assertEqual((hw.ram_total_mib, hw.ram_available_mib), (131072, 65536))
                self.assertEqual(hw.primary_gpu.arch, "sm_61")
                self.assertTrue(hw.is_pascal and hw.requires_mmproj_cpu_offload and hw.is_low_vram)
                self.assertEqual((hw.vram_total_mib, hw.vram_free_mib), (11264, 9999))
                self.assertEqual(hw.primary_gpu.power_limit_w, 250)
                self.assertEqual(hw.gpus[1].arch, "sm_75")
                self.assertFalse(hw.gpus[1].is_pascal)
                self.assertIsNone(hw.gpus[1].power_limit_w)
                self.assertEqual(HardwareProfile.from_dict(hw.to_dict()), hw)
                self.assertEqual(GpuInfo.from_dict(hw.primary_gpu.to_dict()), hw.primary_gpu)

    def test_darwin_no_gpu(self):
        def fake(args):
            if args[0] == "nvidia-smi":
                raise FileNotFoundError
            return {"hostname": "mini", "uname": "Darwin",
                    "sysctl": ("machdep.cpu.brand_string: Apple\nhw.physicalcpu: 8\n"
                               "hw.logicalcpu: 8\nhw.memsize: 8589934592"),
                    "vm_stat": "page size of 16384 bytes\nPages free: 65536."}[args[0]]
        hw = detect_hardware(executor=fake)
        self.assertIsNone(hw.primary_gpu)
        self.assertFalse(hw.is_low_vram)
        self.assertEqual((hw.ram_total_mib, hw.ram_available_mib), (8192, 1024))

    def test_invalid_destination(self):
        with self.assertRaises(ValueError):
            host_command(["hostname"], "-oProxyCommand=bad")
